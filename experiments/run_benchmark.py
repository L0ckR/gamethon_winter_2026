"""Parallel multi-core benchmark & experiment pipeline (writes experiments.csv, replays & active champion)."""
from __future__ import annotations
from collections import Counter
import csv
import datetime
import json
import os
import pathlib
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

ROOT = pathlib.Path("/home/ivan/projects/gt")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.archetypes import ARCHETYPE_CONFIGS, create_agent
from sim.constants import MAX_HP, base_dash_for_speed
from sim.engine import GameEngine
from sim.maze_gen import MazeConfig, random_maze_config

CSV_PATH = ROOT / "experiments.csv"
CSV_FIELDS = [
    "exp_id", "timestamp", "parent_id", "algo_type", "description", "params_json",
    "sim_mean_score", "sim_p50_score", "sim_winrate", "sim_avg_expeditions",
    "sim_avg_losses", "sim_avg_kills", "sim_turn_ms",
    "live_round", "live_score", "live_rank", "live_losses", "live_kills",
    "in_ppo_pool", "status",
]


def run_single_match(args: Tuple[str, str, Dict[str, Any], List[str], int, int, str, bool], *, reward_audit=False, server_observations=False, stream_variant=None, observe_decision=None, maze_cfg: Optional[MazeConfig] = None) -> dict:
    """Run one full multi-team game in sim/ and optionally capture replay frames."""
    exp_id, focus_arch, focus_params, opponent_archs, seed, max_turns, scale, record_replay = args
    if stream_variant is None and focus_arch in {"neural_bc", "solo_history_bc", "route_solo"}:
        stream_variant = exp_id
    rng = random.Random(seed)
    cfg = maze_cfg if maze_cfg is not None else random_maze_config(rng, scale=scale)
    cfg.max_turns = max_turns
    if server_observations:
        cfg.num_spawns = max(cfg.num_spawns, len(opponent_archs) + 1)

    team_ids = [f"cand_{focus_arch}"] + [f"opp{i}_{a}" for i, a in enumerate(opponent_archs)]
    agents = {team_ids[0]: create_agent(focus_arch, focus_params)}
    for tid, arch in zip(team_ids[1:], opponent_archs):
        agents[tid] = create_agent(arch)

    engine = GameEngine(team_ids=team_ids, maze_cfg=cfg, seed=seed, round_id=f"{exp_id}-s{seed}")
    if stream_variant:
        from experiments.bc_live_league import participant_rows, publish, publish_frame
        stream = f"bc_test_{time.time_ns()}_{os.getpid()}"
        match = f"{stream}-{seed}"
        publish(stream + "_map.json", {"match": match, "map": engine.get_static_map_for_vis()})
    if focus_params.get("attack_audit"):
        agents[team_ids[0]].audit = Counter()
    tracker = None
    if reward_audit:
        from ml.event_reward import EventReward
        tracker = EventReward(engine, team_ids[0])
    frames = []
    if record_replay:
        frames.append(engine.get_full_frame_for_vis(focus_team_id=team_ids[0]))

    cand_ms_total = 0.0
    turn_times = []
    squad_wipes = 0
    cand_turns = 0
    picked_coins = bag_coins = dropped_coins = recalled_coins = 0
    equipment_picked = Counter()
    attacks = winning_attacks = collisions = 0
    wall_hits = trap_hits = evacuated_mice = delivered_coins = 0
    healthy_turns = healthy_stationary = healthy_budget = healthy_steps = 0
    wave_deliveries = []
    recall_turns = []
    was_empty = True
    for _ in range(max_turns):
        cmds = {}
        for tid in team_ids:
            obs = engine.get_observation(tid)
            if server_observations:
                obs = {k:v for k,v in obs.items() if k != "_simMeta"}
                obs["size"] = [engine.maze.width, engine.maze.height]
            if tid == team_ids[0]:
                full_hp = {m["id"]: m["speed"] for m in (obs.get("mice") or []) if m["hp"] == MAX_HP}
                t0 = time.perf_counter()
                cmds[tid] = agents[tid].act(obs)
                elapsed = (time.perf_counter() - t0) * 1000.0
                turn_times.append(elapsed)
                cand_ms_total += elapsed
                alive_before = len(obs.get("mice", []))
                cand_turns += 1
            else:
                cmds[tid] = agents[tid].act(obs)
        if tracker is not None:
            tracker.before_step(engine, engine.get_observation(team_ids[0]))
        if stream_variant:
            publish_frame(engine, team_ids[0], agents[team_ids[0]], cmds, match, seed, stream_variant, stream)
        if observe_decision is not None:
            observe_decision(engine, agents, cmds, team_ids[0])
        done = engine.step(cmds)
        if stream_variant and (engine.turn_no == 1 or engine.turn_no % 8 == 0 or done):
            labels = dict(zip(team_ids, [stream_variant, *opponent_archs]))
            publish(stream + "_participants.json", {
                "test": match, "turn": engine.turn_no, "time": time.time(),
                "participants": participant_rows(engine, labels, team_ids[0]),
            })
        if tracker is not None:
            tracker.after_step(engine, cmds[team_ids[0]])
        team = engine.teams[team_ids[0]]
        if alive_before and was_empty:
            wave_deliveries.append({"spawn": engine.turn_no - 1, "first_delivery": None})
        was_empty = not alive_before
        if team.step_evac_coins and wave_deliveries and wave_deliveries[-1]["first_delivery"] is None:
            wave_deliveries[-1]["first_delivery"] = engine.turn_no
        if team.step_recalls:
            recall_turns.append(engine.turn_no - 1)
        squad_wipes += int(alive_before > 0 and team.step_deaths == alive_before)
        if focus_params.get("attack_audit"):
            audit = agents[team_ids[0]].audit
            for move in team.last_moves:
                if move.get("action") == "dash":
                    stage = "dash_completed" if move.get("completed") else "dash_failed_" + str(move.get("reason"))
                    audit[stage] += 1
        attacks += sum(bool(cmd.get("target")) for cmd in cmds[team_ids[0]]["mice"])
        winning_attacks += sum(m.alive and m.id in team.step_kill_attackers for m in team.mice)
        collisions += sum(m.get("reason") == "collision" for m in team.last_moves)
        wall_hits += sum(m.get("reason") == "wall" for m in team.last_moves)
        healthy_turns += len(full_hp)
        healthy_budget += sum(full_hp.values())
        walked = {m["mouseId"]: m["steps"] for m in team.last_moves}
        for mid, speed in full_hp.items():
            steps = walked.get(mid, 0)
            healthy_stationary += int(steps == 0)
            healthy_steps += min(steps, speed)
        trap_hits += len(team.last_trap_events)
        evacuated_mice += team.step_evac_mice
        delivered_coins += team.step_evac_coins
        picked_coins += team.step_coins_picked
        bag_coins += team.step_coins_from_bags
        dropped_coins += team.step_coins_dropped
        recalled_coins += team.step_coins_recalled
        equipment_picked.update(team.step_equip_picked)
        if record_replay:
            frames.append(engine.get_full_frame_for_vis(focus_team_id=team_ids[0]))
        if done:
            break

    if stream_variant:
        state = ROOT / "vis/state"
        for suffix in ("_live.json", "_map.json", "_participants.json"):
            (state / (stream + suffix)).unlink(missing_ok=True)
    standings = engine.get_standings()
    cand_row = next(r for r in standings if r["team_id"] == team_ids[0])
    result = {
        "seed": seed,
        "base_speed": cfg.base_speed,
        "base_dash_range": base_dash_for_speed(cfg.base_speed),
        "wall_hits": wall_hits,
        "collisions": collisions,
        "attacks": attacks,
        "winning_attacks": winning_attacks,
        "trap_hits": trap_hits,
        "trap_hp_lost": team.trap_hp_lost,
        "cap_absorptions": team.cap_absorptions,
        "cap_blocked_damage": team.cap_blocked_damage,
        "healthy_turns": healthy_turns,
        "healthy_stationary": healthy_stationary,
        "healthy_steps": healthy_steps,
        "healthy_step_budget": healthy_budget,
        "evacuated_mice": evacuated_mice,
        "delivered_coins": delivered_coins,
        "picked_coins": picked_coins,
        "coins_from_bags": bag_coins,
        "dropped_coins": dropped_coins,
        "recalled_coins": recalled_coins,
        "recall_turns": recall_turns,
        "wave_deliveries": wave_deliveries,
        "held_end": sum(m.coins for m in team.mice if m.alive),
        "delivery_rate": delivered_coins / picked_coins if picked_coins else None,
        "equipment_picked": dict(equipment_picked),
        "score": cand_row["score"],
        "rank": cand_row["rank"],
        "won": 1 if cand_row["rank"] == 1 else 0,
        "kills": cand_row["kills"],
        "losses": cand_row["losses"],
        "expeditions": cand_row["expeditions"],
        "squad_wipes": squad_wipes,
        "turn_ms_p95": sorted(turn_times)[max(0, (95 * len(turn_times) + 99) // 100 - 1)] if turn_times else None,
        "turn_ms": cand_ms_total / max(1, cand_turns),
        "standings": standings,
    }
    if focus_params.get("attack_audit"):
        result["attack_funnel"] = dict(agents[team_ids[0]].audit)
    if tracker is not None:
        result["reward_components"] = dict(tracker.totals)
    if record_replay:
        result["replay"] = {
            "exp_id": exp_id,
            "focus_team": team_ids[0],
            "map": engine.get_static_map_for_vis(),
            "frames": frames,
        }
    return result


def evaluate_experiment(
    exp_id: str,
    archetype: str,
    description: str,
    params: Optional[Dict[str, Any]] = None,
    parent_id: str = "",
    opponents: Optional[List[str]] = None,
    seeds: Optional[List[int]] = None,
    max_turns: int = 300,
    scale: str = "small",
    workers: int = 12,
    in_ppo_pool: int = 1,
) -> dict:
    opponents = opponents or ["greedy_farmer", "explorer_rusher", "center_camper_ganker", "tank_survivor", "ring_sweeper"]
    seeds = seeds or [101, 102, 103, 104, 105, 106]
    params = dict(params or ARCHETYPE_CONFIGS.get(archetype, {}))

    jobs = [
        (exp_id, archetype, params, opponents, sd, max_turns, scale, i == 0)
        for i, sd in enumerate(seeds)
    ]

    results = []
    replay_obj = None
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
        futs = [ex.submit(run_single_match, j) for j in jobs]
        for f in as_completed(futs):
            res = f.result()
            if "replay" in res:
                replay_obj = res.pop("replay")
            results.append(res)

    results.sort(key=lambda r: r["seed"])
    scores = sorted(r["score"] for r in results)
    mean_score = sum(scores) / len(scores)
    p50_score = scores[len(scores) // 2]
    winrate = 100.0 * sum(r["won"] for r in results) / len(results)
    avg_exp = sum(r["expeditions"] for r in results) / len(results)
    avg_loss = sum(r["losses"] for r in results) / len(results)
    avg_kills = sum(r["kills"] for r in results) / len(results)
    avg_ms = sum(r["turn_ms"] for r in results) / len(results)

    # Save experiment folder & replay
    exp_dir = ROOT / "experiments" / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "exp_id": exp_id,
        "archetype": archetype,
        "description": description,
        "params": params,
        "metrics": {
            "mean_score": round(mean_score, 1),
            "p50_score": p50_score,
            "winrate": round(winrate, 1),
            "avg_expeditions": round(avg_exp, 2),
            "avg_losses": round(avg_loss, 2),
            "avg_kills": round(avg_kills, 2),
            "turn_ms": round(avg_ms, 2),
        },
        "per_seed": results,
    }
    (exp_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if replay_obj is not None:
        (exp_dir / "replay.json").write_text(json.dumps(replay_obj, separators=(",", ":")), encoding="utf-8")
        # Also publish as sim_replay.json for LEFT panel (fast local sim stream)
        sim_p = ROOT / "vis" / "state" / "sim_replay.json"
        sim_p.parent.mkdir(parents=True, exist_ok=True)
        tmp = sim_p.with_suffix(".tmp")
        tmp.write_text(json.dumps(replay_obj, separators=(",", ":")), encoding="utf-8")
        tmp.replace(sim_p)

    row = {
        "exp_id": exp_id,
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "parent_id": parent_id,
        "algo_type": archetype,
        "description": description,
        "params_json": json.dumps(params, separators=(",", ":")),
        "sim_mean_score": f"{mean_score:.1f}",
        "sim_p50_score": f"{p50_score}",
        "sim_winrate": f"{winrate:.1f}",
        "sim_avg_expeditions": f"{avg_exp:.2f}",
        "sim_avg_losses": f"{avg_loss:.2f}",
        "sim_avg_kills": f"{avg_kills:.2f}",
        "sim_turn_ms": f"{avg_ms:.2f}",
        "live_round": "",
        "live_score": "",
        "live_rank": "",
        "live_losses": "",
        "live_kills": "",
        "in_ppo_pool": str(in_ppo_pool),
        "status": "tested",
    }
    append_csv_row(row)
    print(
        f"[EXP] {exp_id:18s} | {archetype:20s} | score={mean_score:6.1f} (p50={p50_score:4d}) "
        f"| win={winrate:5.1f}% | exp={avg_exp:.1f} | loss={avg_loss:.1f} | kills={avg_kills:.1f} | {avg_ms:.1f}ms/turn",
        flush=True,
    )
    return row


def append_csv_row(row: dict) -> None:
    exists = CSV_PATH.exists() and CSV_PATH.stat().st_size > 10
    with CSV_PATH.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if not exists:
            w.writeheader()
        w.writerow(row)


def run_server_match(task):
    job, variant = task
    return run_single_match(job, server_observations=True, stream_variant=variant)


def evaluate_full_rounds(exp_id, archetype, params, seeds=(20390, 20491)):
    opponents = ["greedy_farmer", "assassin_pack", "centralized_squad", "hydra_pack_breakthrough"] * 6
    jobs = [("event-long", archetype, params, opponents, seed, 900, "server", False) for seed in seeds]
    with ProcessPoolExecutor(max_workers=min(2, len(jobs))) as pool:
        variant = exp_id if archetype in {"solo_history_bc", "neural_bc", "route_solo"} else False
        tasks = [(job, variant) for job in jobs]
        rows = list(pool.map(run_server_match, tasks))
    for row in rows:
        row.pop("standings")
        accounted = sum(row[k] for k in ("delivered_coins", "dropped_coins", "recalled_coins", "held_end"))
        if row["picked_coins"] != accounted:
            raise ValueError(f"Unbalanced cargo for {exp_id} on seed {row['seed']}")
    return rows


def selection_metrics(rows):
    picked = sum(r["picked_coins"] for r in rows)
    delivered = sum(r["delivered_coins"] for r in rows)
    return {
        "mean_rank": sum(r["rank"] for r in rows) / len(rows),
        "mean_score": sum(r["score"] for r in rows) / len(rows),
        "delivered_coins": delivered, "picked_coins": picked,
        "delivery_rate": delivered / picked if picked else None,
    }


def promote_best_to_active() -> dict:
    """Shortlist by simulation, then decide on matched full games with public observations."""
    with CSV_PATH.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    out_p = ROOT / "current_active_version" / "config.json"
    previous = json.loads(out_p.read_text()) if out_p.exists() else {}
    ordered = sorted(rows, key=lambda r: float(r.get("sim_mean_score") or 0), reverse=True)
    by_id = {r["exp_id"]: r for r in rows}
    shortlist = list(dict.fromkeys(r["exp_id"] for r in ordered))[:2]
    incumbent = previous.get("exp_id")
    if incumbent and incumbent not in by_id:
        entry = dict(exp_id=incumbent, algo_type=previous["archetype"], status="active",
                     params_json=json.dumps(previous.get("params", {})),
                     sim_mean_score=previous.get("sim_mean_score", 0),
                     sim_winrate=previous.get("sim_winrate", 0))
        by_id[incumbent] = entry
        rows.append(entry)
    finalists = list(dict.fromkeys([incumbent, *shortlist]))
    scores = {}
    for eid in finalists:
        if eid not in by_id:
            continue
        row = by_id[eid]
        matches = evaluate_full_rounds(eid, row["algo_type"], json.loads(row["params_json"]))
        scores[eid] = selection_metrics(matches)
        out = ROOT / "experiments" / eid
        out.mkdir(exist_ok=True)
        (out / "full_rounds.json").write_text(json.dumps({"matches": matches, "summary": scores[eid]}, indent=2))
    def standing(eid):
        m = scores[eid]
        return (-m["mean_rank"], m["mean_score"], m["delivered_coins"], m["delivery_rate"] or 0)
    best = by_id[max(scores, key=standing)]
    for r in rows:
        r["status"] = "active" if r["exp_id"] == best["exp_id"] else ("archived" if r["status"] == "active" else r["status"])
    with CSV_PATH.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)

    cfg = {
        "exp_id": best["exp_id"],
        "archetype": best["algo_type"],
        "params": json.loads(best["params_json"]),
        "sim_mean_score": float(best["sim_mean_score"]),
        "sim_winrate": float(best["sim_winrate"]),
        "promoted_at": datetime.datetime.now().isoformat(),
        "qualification": scores[best["exp_id"]],
        "round_overrides": previous.get("round_overrides", {}),
    }
    tmp = out_p.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    tmp.replace(out_p)

    # Push champion replay into sim_replay.json so LEFT panel streams the champion
    champ_rep = ROOT / "experiments" / best["exp_id"] / "replay.json"
    if champ_rep.exists():
        sim_p = ROOT / "vis" / "state" / "sim_replay.json"
        sim_p.write_bytes(champ_rep.read_bytes())

    m = cfg["qualification"]
    print(f"[PROMOTE] {best['exp_id']} mean rank={m['mean_rank']:.1f} "
          f"score={m['mean_score']:.1f} coins={m['delivered_coins']}/{m['picked_coins']}", flush=True)
    return cfg


def run_initial_suite():
    """Run all 8 diverse archetypes on identical multi-seed lobby -> populate experiments.csv + PPO pool."""
    seeds = [201, 202, 203, 204, 205, 206]
    suite = [
        ("exp_001_greedy", "greedy_farmer", "Baseline independent greedy coin/equip farmer"),
        ("exp_002_explorer", "explorer_rusher", "Fast map explorer + aggressive early recall"),
        ("exp_003_ring", "ring_sweeper", "Ring sweeper with belt priority (7-coin runs)"),
        ("exp_004_tank", "tank_survivor", "Zero-loss late-game defensive survivor"),
        ("exp_005_camper", "center_camper_ganker", "Center ambush ganker (focus-fire loot bags)"),
        ("exp_006_assassin", "assassin_pack", "High-mobility boots+cheese dash assassin pack"),
        ("exp_007_beam_v1", "wave_sync_beam", "Wide Macro-Action Beam Search + Wave Sync + EV-Recall + MAPF"),
        ("exp_008_adaptive", "adaptive_hybrid", "Phase-adaptive wide Beam Search (early/mid/late dynamic weights)"),
    ]
    for exp_id, arch, desc in suite:
        evaluate_experiment(
            exp_id=exp_id,
            archetype=arch,
            description=desc,
            seeds=seeds,
            max_turns=320,
            scale="small",
            workers=12,
            in_ppo_pool=1,
        )
    promote_best_to_active()


if __name__ == "__main__":
    run_initial_suite()
