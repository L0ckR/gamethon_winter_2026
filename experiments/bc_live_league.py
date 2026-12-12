"""Continuously compare available BC policies on shared server-sized simulator maps."""
import argparse
import csv
import fcntl
import multiprocessing as mp
import json
import random
import time
from pathlib import Path

from agents.archetypes import create_agent
from sim.engine import GameEngine
from sim.maze_gen import random_maze_config

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "vis/state"
RESULTS = ROOT / "experiments/bc_live_matches.csv"
VIEW_TURNS = 32
BASE_VARIANTS = [
    ("BC v1", "neural_bc", "ml/checkpoints/bc_transformer_v1.pt", {}),
    ("BC v2 solo", "neural_bc", "ml/checkpoints/bc_v2_256.pt", {}),
    ("exp_026", "route_solo", "experiments/exp_026_route_bc/best.pt", {}),
    ("exp_027", "solo_history_bc", "experiments/exp_027_solo_history/comparison.pt", {}),
    ("exp_028", "solo_history_bc", "experiments/exp_027_solo_history/comparison.pt", {"genetic_moves":True}),
    ("exp_035", "solo_history_bc", "experiments/exp_035_bc_combat/best.pt", {}),
    ("exp_034", "solo_history_bc", "experiments/exp_034_bc_live_loot/best.pt", {"delivery_targets": True}),
    ("exp_029", "solo_history_bc", "experiments/exp_029_server25/best.pt", {}),
]


def latest_bc_variant():
    """Return the newest usable BC checkpoint from the experiment registry."""
    candidates = []
    csv_path = ROOT / "experiments.csv"
    if csv_path.exists():
        with csv_path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                if "bc" not in (row.get("algo_type") or "").lower():
                    continue
                try:
                    params = json.loads(row.get("params_json") or "{}")
                except json.JSONDecodeError:
                    continue
                ckpt = Path(params.get("ckpt", ""))
                if not ckpt.is_absolute():
                    ckpt = ROOT / ckpt
                if ckpt.is_file():
                    candidates.append((ckpt.stat().st_mtime, row["exp_id"], row["algo_type"], ckpt, params))
    if not candidates:
        return None
    _, exp_id, arch, ckpt, params = max(candidates)
    label = f"{exp_id} · latest BC"
    return (label, arch, str(ckpt), {k: v for k, v in params.items() if k != "ckpt"})


def current_training_variant():
    """Use the checkpoint manually selected for the local demo."""
    giga = ROOT / "experiments/exp_050_giga_rl_v3"
    # Use the immutable snapshot for LEFT; the async trainer may rewrite
    # giga_rl_v3_best.pt while the league worker is loading it.
    giga_ckpt = ROOT / "experiments/round_reviews/test-23/candidate.pt"
    if giga_ckpt.is_file():
        return ("exp_054_pack_u280", "giga_v3", str(giga_ckpt), {
            "deterministic": True,
        })
    peek = ROOT / "experiments/exp_048_peek_convoy"
    if peek.is_dir():
        return ("exp_048_peek_convoy", "peek_convoy", str(ROOT / "agents/peek_convoy.py"), {
            "fan_ring_half_rad": 0.08,
            "fan_mid_half_rad": 0.36,
            "enable_corner_peek": True,
            "combat_detour": 11.0,
            "ally_path_penalty": 0.68,
            "intercept_max_dist": 10,
            "center_ambush_r": 95.0,
        })
    fan = ROOT / "experiments/exp_047_fan_convoy"
    if fan.is_dir():
        return ("exp_047_fan_convoy", "fan_convoy", str(ROOT / "agents/fan_convoy.py"), {
            "fan_ring_half_rad": 0.08,
            "fan_mid_half_rad": 0.36,
            "enable_corner_peek": True,
            "combat_detour": 11.0,
        })
    convoy = ROOT / "experiments/exp_046_center_convoy"
    if convoy.is_dir():
        return ("exp_046_center_convoy", "center_convoy", str(ROOT / "agents/center_convoy.py"), {})
    budget = ROOT / "experiments/exp_045_beam_budget"
    if (budget / "meta.json").is_file():
        return (budget.name, "cuda_squad_beam", str(ROOT / "experiments/exp_042_arena_return/current.pt"), {
            "cuda_search_width": 1024, "cuda_search_depth": 6, "beam_roots": 12,
            "beam_guard": 2, "stall_recall": True, "cover_attack": True,
            "avoid_loops": True, "attack_audit": True,
            "fight_model": str(ROOT / "experiments/exp_044_fight_value/model.json"),
        })
    arena = ROOT / "experiments/exp_042_arena_return"
    if (arena / "tactics.json").exists() and (arena / "tactics.pt").is_file():
        return (arena.name, "joint_cmpo_bc", str(arena / "tactics.pt"), {"cover_attack": True, "avoid_loops": True})
    online = ROOT / "experiments/exp_041_online_cmpo/current.pt"
    if online.is_file():
        return (online.parent.name, "joint_cmpo_bc", str(online), {"cover_attack": True, "avoid_loops": True})
    joint = ROOT / "experiments/exp_040_joint_cmpo"
    if (joint / "results.json").exists() and (joint / "best.pt").exists():
        return (joint.name, "joint_cmpo_bc", str(joint / "best.pt"), {})
    root = ROOT / "experiments/exp_038_group_rollouts"
    files = [p for p in root.glob("**/*.pt") if p.is_file()]
    if not files:
        return None
    ckpt = max(files, key=lambda p: p.stat().st_mtime)
    return (f"exp_038 · {ckpt.stem}", "ppo_mobile_solo", str(ckpt), {"coordinate_paths": True})


def publish(name, data):
    path = STATE / name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,separators=(",",":")))
    tmp.replace(path)


def publish_frame(eng, focus_id, agent, cmds, match, seed, variant, stream):
    now = time.monotonic()
    if now - getattr(eng, "_last_vis_at", 0) < .24:
        return
    eng._last_vis_at = now
    obs = eng.get_observation(focus_id)
    mice = obs.get("mice", [])
    by_id = {c["id"]: c for c in cmds[focus_id]["mice"]}
    brains = getattr(agent, "brains", {})
    actions, paths = [], []
    map_data, frame = agent.mem.to_vis_frame(team_name=focus_id)
    ox, oy = map_data["off_x"], map_data["off_y"]
    for m in mice:
        mid = m["id"]
        c = by_id.get(mid, {})
        path = c.get("path", [])
        if path:
            paths.append([[x - ox, y - oy] for x, y in (m["position"], *path)])
        kind = next((k for k in ("target", "heal", "facing", "path") if c.get(k)), "wait")
        brain = brains.get(mid, agent)
        actions.append({"id": mid, "kind": kind, "value": path[-1] if kind == "path" else c.get(kind),
                        "fallback": mid in getattr(brain, "fallback_ids", ())})
    frame["cmd_paths"] = paths
    frame["fov_cells"] = [[x - ox, y - oy] for x, y in obs["cells"]]
    publish(stream + "_live.json", {
        "match": match, "seed": seed, "variant": variant, "focus": focus_id,
        "turn": eng.turn_no, "maxTurns": eng.max_turns, "time": time.time(),
        "score": eng.teams[focus_id].score, "map": map_data, "frame": frame, "actions": actions,
        "trap_events": obs.get("trapEvents", []), "moves": obs.get("moves", []),
    })


def participant_rows(eng, labels, focus_id, focus_role="BC"):
    return [dict(row, policy=labels[row["team_id"]],
                 role=focus_role if row["team_id"] == focus_id else "Соперник")
            for row in eng.get_standings()]


COMBAT_OPPONENTS = ("assassin_pack", "center_camper_ganker", "hydra_pack_breakthrough",
                    "wave_sync_beam", "tank_survivor", "greedy_farmer")


LEAGUE_TEAMS = 150
LEAGUE_OPPONENTS = (*COMBAT_OPPONENTS, "explorer_rusher", "ring_sweeper", "adaptive_hybrid",
                    "hydra_pack_pure", "hydra_breaker", "centralized_squad",
                    "solo_ring_hunter", "solo_beam")


def play(seed, iteration, display=True, radius_scale=1.):
    started = time.monotonic()
    rng = random.Random(seed)
    cfg = random_maze_config(rng,"server_observed")
    cfg.radius = round(cfg.radius * radius_scale)
    cfg.max_turns = 900
    cfg.num_spawns = max(cfg.num_spawns, LEAGUE_TEAMS)
    variants = list(BASE_VARIANTS)
    newest = current_training_variant()
    if newest is not None:
        # LEFT is reserved for the currently training checkpoint.
        variants = [newest]
    variants = [v for v in variants if Path(v[2]).is_file()]
    teams = {}
    labels = {}
    order = list(range(LEAGUE_TEAMS))
    rng.shuffle(order)
    for i,slot in enumerate(order):
        if i < len(variants):
            label,arch,ckpt,params = variants[(i+iteration)%len(variants)]
            params = {**params, "ckpt": str(ROOT / ckpt), "independent": arch != "neural_bc"}
        else:
            arch = LEAGUE_OPPONENTS[(i - len(variants) + iteration) % len(LEAGUE_OPPONENTS)]
            label, params = arch, {}
        tid = f"team{slot:02d}"
        teams[tid] = create_agent(arch, params)
        labels[tid] = label
    bc_ids = [f"team{slot:02d}" for slot in order[:len(variants)]]
    if not bc_ids:
        raise RuntimeError("No BC checkpoints available for the league")
    match = f"bc-{seed}"
    eng = GameEngine(sorted(teams),cfg,seed=seed,round_id=match)
    contact_turns = 0
    observed_turns = 0
    while not eng.finished:
        cmds = {}
        for tid,agent in teams.items():
            obs = eng.get_observation(tid).copy()
            obs.pop("_simMeta",None)
            cmds[tid] = agent.act(obs)
        first = (eng.turn_no // VIEW_TURNS) % len(bc_ids)
        rotation = bc_ids[first:] + bc_ids[:first]
        focus_id = next((tid for tid in rotation if eng.get_observation(tid)["mice"]), rotation[0])
        focused = eng.get_observation(focus_id)
        observed_turns += bool(focused.get("mice"))
        contact_turns += bool(focused.get("enemy"))
        if display:
            publish_frame(eng, focus_id, teams[focus_id], cmds, match, seed, labels[focus_id], "bc")
        eng.step(cmds)
        if display and eng.turn_no <= 100:
            trace = STATE / "bc_opening.jsonl"
            after = eng.get_observation(focus_id)
            with trace.open("w" if eng.turn_no == 1 else "a") as log:
                row = {"match": match, "turn": focused["turnNo"], "policy": labels[focus_id],
                       "positions": {m["id"]: m["position"] for m in focused["mice"]},
                       "commands": cmds[focus_id]["mice"], "moves": after.get("moves", []),
                       "end_positions": {m["id"]: m["position"] for m in after["mice"]}}
                log.write(json.dumps(row,separators=(",",":")) + "\n")
        if display and (eng.turn_no == 1 or eng.turn_no % 8 == 0 or eng.finished):
            rows = participant_rows(eng, labels, focus_id)
            for row in rows:
                if row["team_id"] in bc_ids:
                    row["role"] = "BC"
            publish("bc_participants.json", {"test": match, "turn": eng.turn_no,
                                            "participants": rows, "contact_turns": contact_turns,
                                            "observed_turns": observed_turns, "radius_scale": radius_scale, "time": time.time()})
    with RESULTS.open("a",newline="") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0, 2)
        writer=csv.writer(f)
        if f.tell()==0: writer.writerow(["seed","team","bc","rank","score","kills","losses"])
        for r in eng.get_standings():
            tid=r["team_id"]
            writer.writerow([seed,tid,labels[tid],r["rank"],r["score"],r["kills"],r["losses"]])
    print("finished", match, eng.turn_no, "turns", round(time.monotonic() - started, 1), "seconds", flush=True)


    return contact_turns / max(1, observed_turns)


def worker(start, width, slot):
    calibration = ROOT / "experiments/exp_041_online_cmpo/contacts.json"
    target = json.loads(calibration.read_text())["rate"] if calibration.exists() else None
    radius_scale = 1.
    old = STATE / "bc_participants.json"
    if target and old.exists():
        stats = json.loads(old.read_text())
        if stats.get("observed_turns", 0) >= 100:
            rate = stats["contact_turns"] / stats["observed_turns"]
            radius_scale = max(.4, min(1.6, stats.get("radius_scale", 1.) * (rate/target)**.5))
    for iteration in range(start + slot, 10**9, width):
        rate = play(10200 + iteration, iteration, display=slot == 0, radius_scale=radius_scale)
        if target:
            radius_scale = max(.4, min(1.6, radius_scale * (1 + .5*(rate-target))))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    start=0
    if RESULTS.exists():
        with RESULTS.open() as f:
            start=max((int(r["seed"])-10200+1 for r in csv.DictReader(f)),default=0)
    if (STATE / "bc_live.json").exists():
        try:
            previous = json.loads((STATE / "bc_live.json").read_text())
            start = max(start, int(previous["seed"]) - 10200 + 1)
        except (KeyError, ValueError):
            pass
    ctx = mp.get_context("spawn")
    others = [ctx.Process(target=worker, args=(start, args.workers, slot), daemon=True)
              for slot in range(1, args.workers)]
    for process in others:
        process.start()
    worker(start, args.workers, 0)
