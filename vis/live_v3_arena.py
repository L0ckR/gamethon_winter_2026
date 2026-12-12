"""Live left-panel arena streamer for current v3 models (exp_050_giga_rl_v3 vs exp_049_giga_bc_v3 vs heuristics)."""
from __future__ import annotations

import json
import pathlib
import random
import sys
import tempfile
import time
from typing import Any, Dict, List

import torch

ROOT = pathlib.Path("/home/ivan/projects/gt")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.archetypes import create_agent
from sim.engine import GameEngine
from ml.v3.server_profile import ROUND_TURNS, arena

STATE_DIR = ROOT / "vis" / "state"
STATE_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR = ROOT / "ml" / "checkpoints"
EXP50_METRICS = ROOT / "experiments" / "exp_050_giga_rl_v3" / "bc_metrics.json"
EXP50_METRICS.parent.mkdir(parents=True, exist_ok=True)


def _atomic_write_json(path: pathlib.Path, obj: Any) -> None:
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as stream:
        tmp = pathlib.Path(stream.name)
        try:
            stream.write(json.dumps(obj, separators=(",", ":")))
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(path)


def _mirror_ml_metrics() -> None:
    src = STATE_DIR / "ml_metrics.json"
    if not src.exists():
        return
    try:
        data = json.loads(src.read_text(encoding="utf-8"))
        # Mirror PPO history into bc_history-compatible shape if needed, keeping stage="bc_v3_training" for dashboard pickup
        data["stage"] = "bc_v3_training"
        _atomic_write_json(EXP50_METRICS, data)
    except Exception:
        pass


def _pick_rl_ckpt() -> tuple[pathlib.Path, str]:
    cands = (
        (CKPT_DIR / "giga_rl_v4_latest.pt", "exp_052_giga_rl_v4"),
        (CKPT_DIR / "giga_rl_v4_best.pt", "exp_052_giga_rl_v4"),
        (CKPT_DIR / "giga_bc_v4.pt", "exp_051_giga_bc_v4"),
        (CKPT_DIR / "giga_rl_v3_latest.pt", "exp_050_giga_rl_v3"),
        (CKPT_DIR / "giga_rl_v3_best.pt", "exp_050_giga_rl_v3"),
        (CKPT_DIR / "giga_bc_v3.pt", "exp_049_giga_bc_v3"),
    )
    for cand, base_lbl in cands:
        if cand.exists():
            try:
                ck = torch.load(str(cand), map_location="cpu", weights_only=True)
                upd = ck.get("update")
                lbl = f"{base_lbl} (u{upd})" if upd is not None else base_lbl
                return cand, lbl
            except Exception:
                continue
    raise FileNotFoundError("No giga_v3/v4 checkpoint found in ml/checkpoints")


def _format_actions(cmd: dict) -> List[dict]:
    out: List[dict] = []
    for mc in cmd.get("mice") or []:
        mid = str(mc.get("id", ""))
        if mc.get("target"):
            out.append({"id": mid, "kind": "target", "value": None})
        elif mc.get("heal"):
            out.append({"id": mid, "kind": "heal", "value": int(mc["heal"])})
        elif mc.get("path"):
            out.append({"id": mid, "kind": "path", "value": len(mc["path"])})
        elif mc.get("facing"):
            out.append({"id": mid, "kind": "facing", "value": mc["facing"]})
        else:
            out.append({"id": mid, "kind": "wait", "value": None})
    return out


def run_forever() -> None:
    rng = random.Random()
    last_mirror = 0.0
    match_idx = 0

    opps_pool = [
        ("camper", "center_camper_ganker", {}),
        ("assassin", "assassin_pack", {}),
        ("hydra", "hydra_pack_pure", {}),
        ("solo", "solo_ring_hunter", {}),
        ("rusher", "explorer_rusher", {}),
        ("farmer", "greedy_farmer", {}),
        ("tank", "tank_survivor", {}),
        ("sweeper", "ring_sweeper", {}),
        ("beam", "wave_sync_beam", {}),
        ("hybrid", "adaptive_hybrid", {}),
        ("squad", "centralized_squad", {}),
        ("fan", "fan_convoy", {}),
        ("runner", "center_runner_pure", {}),
    ]

    while True:
        match_idx += 1
        seed = rng.randint(10_000, 999_999)
        match_id = f"v3-{seed}"
        cfg = arena(rng, ROUND_TURNS)
        cfg.num_spawns = max(cfg.num_spawns, 50)

        local_trial = STATE_DIR / "next_local_test.json"
        try:
            active = json.loads(local_trial.read_text())
        except FileNotFoundError:
            active = json.loads((ROOT / "current_active_version/config.json").read_text())
        else:
            local_trial.unlink()
        rl_label = active["exp_id"]
        bc_ckpt = (CKPT_DIR / "giga_bc_v4.pt") if (CKPT_DIR / "giga_bc_v4.pt").exists() else (CKPT_DIR / "giga_bc_v3.pt")
        bc_label = "exp_051_giga_bc_v4" if bc_ckpt.name == "giga_bc_v4.pt" else "exp_049_giga_bc_v3"

        roster: List[tuple[str, str, str, Any]] = [
            ("team0_rl_v3", rl_label, "Наш RL", create_agent(active["archetype"], active["params"])),
            ("team1_bc_v3", bc_label, "BC", create_agent("giga_v3", {"ckpt": str(bc_ckpt), "deterministic": True})),
            ("team2_peek", "exp_048_peek_convoy", "Эвристика", create_agent("peek_convoy")),
            ("team3_convoy", "exp_046_center_convoy", "Эвристика", create_agent("center_convoy", {"enable_combat": True, "enable_recall": True, "carrier_heal_hp": 75, "h_weight": 1.25})),
        ]
        for idx in range(4, 50):
            short, arch, ov = opps_pool[(idx - 4) % len(opps_pool)]
            roster.append((f"team{idx}_{short}", arch, "Соперник", create_agent(arch, ov)))

        team_ids = [r[0] for r in roster]
        policy_by_id = {r[0]: r[1] for r in roster}
        role_by_id = {r[0]: r[2] for r in roster}
        agents = {r[0]: r[3] for r in roster}
        focus_tid = "team0_rl_v3"

        eng = GameEngine(team_ids=team_ids, maze_cfg=cfg, seed=seed, round_id=match_id)
        _atomic_write_json(STATE_DIR / "bc_map.json", {"match": match_id, "map": eng.get_static_map_for_vis()})
        _mirror_ml_metrics()
        last_mirror = time.time()

        for _ in range(cfg.max_turns):
            cmds: Dict[str, dict] = {}
            obs_focus: dict = {}
            for tid in team_ids:
                o = eng.get_observation(tid)
                o.pop("_simMeta", None)
                if tid == focus_tid:
                    obs_focus = o
                cmds[tid] = agents[tid].act(o)

            done = eng.step(cmds)
            now = time.time()

            _atomic_write_json(
                STATE_DIR / "bc_live.json",
                {
                    "match": match_id,
                    "seed": seed,
                    "source": "league",
                    "variant": rl_label,
                    "focus": focus_tid,
                    "map_file": "vis/state/bc_map.json",
                    "turn": eng.turn_no,
                    "maxTurns": cfg.max_turns,
                    "time": now,
                    "score": eng.teams[focus_tid].score,
                    "map": None,
                    "frame": eng.get_full_frame_for_vis(focus_tid),
                    "actions": _format_actions(cmds.get(focus_tid, {})),
                    "trap_events": obs_focus.get("trapEvents") or [],
                    "moves": [],
                },
            )

            if eng.turn_no % 4 == 0 or done:
                standings = eng.get_standings()
                parts = [
                    {
                        "team_id": r["team_id"],
                        "score": r["score"],
                        "kills": r["kills"],
                        "losses": r["losses"],
                        "steps": r["steps"],
                        "expeditions": r["expeditions"],
                        "rank": r["rank"],
                        "policy": policy_by_id.get(r["team_id"], r["team_id"]),
                        "role": role_by_id.get(r["team_id"], "Соперник"),
                    }
                    for r in standings
                ]
                _atomic_write_json(
                    STATE_DIR / "bc_participants.json",
                    {
                        "test": f"{rl_label} · seed {seed}",
                        "turn": eng.turn_no,
                        "participants": parts,
                        "time": now,
                    },
                )

            if now - last_mirror >= 4.0:
                _mirror_ml_metrics()
                last_mirror = now

            if done:
                break
            time.sleep(0.06)


if __name__ == "__main__":
    run_forever()
