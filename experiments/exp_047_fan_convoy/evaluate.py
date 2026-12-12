"""Head-to-head 25-team & 50-team 900-turn server-realistic benchmark for exp_047_fan_convoy vs exp_046_center_convoy."""
from __future__ import annotations

import json
import math
import pathlib
import random
import sys
import time
from typing import Any, Dict, List

import numpy as np

ROOT = pathlib.Path("/home/ivan/projects/gt")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.archetypes import create_agent
from sim.engine import GameEngine
from sim.maze_gen import random_maze_config

OUT_DIR = ROOT / "experiments" / "exp_047_fan_convoy"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_25_pool(exp047_params: Dict[str, Any] | None = None) -> List[tuple[str, Any]]:
    roster: List[tuple[str, Any]] = [
        ("exp_047_fan", create_agent("fan_convoy", exp047_params or {})),
        ("exp_046_convoy", create_agent("center_convoy", {"enable_combat": True, "enable_recall": True, "carrier_heal_hp": 75, "h_weight": 1.25})),
    ]
    for i in range(3):
        roster.append((f"runner_pure_{i}", create_agent("center_runner_pure")))
    for i in range(6):
        roster.append((f"ring_hydra_{i}", create_agent("hydra_pack_pure")))
    for i in range(4):
        roster.append((f"ring_solo_{i}", create_agent("solo_ring_hunter")))
    for i in range(4):
        roster.append((f"squad_{i}", create_agent("centralized_squad")))
    for i in range(3):
        roster.append((f"beam_{i}", create_agent("wave_sync_beam")))
    for i in range(3):
        roster.append((f"assassin_{i}", create_agent("assassin_pack")))
    return roster


def make_50_pool(exp047_params: Dict[str, Any] | None = None) -> List[tuple[str, Any]]:
    roster: List[tuple[str, Any]] = [
        ("exp_047_fan", create_agent("fan_convoy", exp047_params or {})),
        ("exp_046_convoy", create_agent("center_convoy", {"enable_combat": True, "enable_recall": True, "carrier_heal_hp": 75, "h_weight": 1.25})),
    ]
    for i in range(6):
        roster.append((f"runner_pure_{i}", create_agent("center_runner_pure")))
    for i in range(16):
        roster.append((f"ring_hydra_{i}", create_agent("hydra_pack_pure")))
    for i in range(12):
        roster.append((f"ring_solo_{i}", create_agent("solo_ring_hunter")))
    for i in range(6):
        roster.append((f"squad_{i}", create_agent("centralized_squad")))
    for i in range(4):
        roster.append((f"beam_{i}", create_agent("wave_sync_beam")))
    for i in range(4):
        roster.append((f"assassin_{i}", create_agent("assassin_pack")))
    return roster


def run_match(
    seed: int,
    max_turns: int = 900,
    mode: str = "25",
    exp047_params: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    cfg = random_maze_config(rng, scale="server_realistic")
    cfg.max_turns = max_turns
    cfg.squad_size = 5
    if mode == "50":
        # Force 823x823 and >= 70 spawns for crowded 50-team combat stress test
        cfg.radius = 408
        cfg.num_spawns = max(cfg.num_spawns, 70)
        roster = make_50_pool(exp047_params=exp047_params)
    else:
        roster = make_25_pool(exp047_params=exp047_params)

    team_ids = [tid for tid, _ in roster]
    agents = {tid: ag for tid, ag in roster}

    t0 = time.perf_counter()
    eng = GameEngine(team_ids=team_ids, maze_cfg=cfg, seed=seed, round_id=f"s47-{mode}-{seed}")
    init_s = time.perf_counter() - t0

    cx, cy = float(eng.maze.cx), float(eng.maze.cy)
    tracked = ("exp_047_fan", "exp_046_convoy", "runner_pure_0")
    stats: Dict[str, Dict[str, Any]] = {
        tid: {
            "think_ms": [],
            "min_r": 9999.0,
            "first_evac_turn": None,
            "evac_mice": 0,
            "evac_coins": 0,
            "coins_picked": 0,
            "recalls": 0,
            "trap_hits": 0,
            "teleports": 0,
            "ball_hits": 0,
            "dashes": 0,
            "heals": 0,
        }
        for tid in team_ids
    }

    t_sim0 = time.perf_counter()
    for _ in range(max_turns):
        cmds = {}
        for tid in team_ids:
            obs = eng.get_observation(tid)
            obs.pop("_simMeta", None)

            st = stats[tid]
            for m in obs.get("mice") or []:
                r = math.hypot(m["position"][0] - cx, m["position"][1] - cy)
                if r < st["min_r"]:
                    st["min_r"] = r
            for mv in obs.get("moves") or []:
                rsn = mv.get("reason")
                if rsn == "trap":
                    st["trap_hits"] += 1
                elif rsn == "teleport":
                    st["teleports"] += 1
                if mv.get("action") == "dash":
                    st["dashes"] += 1
                elif mv.get("action") == "heal":
                    st["heals"] += 1
            for te in obs.get("trapEvents") or []:
                if te.get("type") == "ball":
                    st["ball_hits"] += 1

            ts = time.perf_counter()
            cmd = agents[tid].act(obs)
            dt_ms = (time.perf_counter() - ts) * 1000.0
            if tid in tracked:
                st["think_ms"].append(dt_ms)
            cmds[tid] = cmd

        done = eng.step(cmds)

        for tid in team_ids:
            tm = eng.teams[tid]
            st = stats[tid]
            if tm.step_evac_mice > 0 and st["first_evac_turn"] is None:
                st["first_evac_turn"] = eng.turn_no
            st["evac_mice"] += tm.step_evac_mice
            st["evac_coins"] += tm.step_evac_coins
            st["coins_picked"] += tm.step_coins_picked
            st["recalls"] += 1 if tm.step_recalls > 0 else 0

        if done:
            break

    sim_s = time.perf_counter() - t_sim0
    standings = eng.get_standings()
    by_id = {r["team_id"]: r for r in standings}

    def _pack(tid: str) -> Dict[str, Any]:
        if tid not in by_id:
            return {}
        r = by_id[tid]
        st = stats[tid]
        tms = st["think_ms"]
        ag = agents[tid]
        explored = ag.mem.explored_count() if hasattr(ag, "mem") else 0
        delivery_ratio = round(st["evac_coins"] / max(1, st["coins_picked"]), 3)
        return {
            "team_id": tid,
            "rank": r["rank"],
            "score": r["score"],
            "kills": r["kills"],
            "losses": r["losses"],
            "expeditions": r["expeditions"],
            "evac_mice": st["evac_mice"],
            "evac_coins": st["evac_coins"],
            "coins_picked": st["coins_picked"],
            "delivery_ratio": delivery_ratio,
            "min_r": round(st["min_r"], 1),
            "first_evac_turn": st["first_evac_turn"],
            "recalls": st["recalls"],
            "trap_hits": st["trap_hits"],
            "teleports": st["teleports"],
            "ball_hits": st["ball_hits"],
            "dashes": st["dashes"],
            "heals": st["heals"],
            "explored_cells": explored,
            "p50_ms": round(float(np.percentile(tms, 50)), 2) if tms else 0.0,
            "p95_ms": round(float(np.percentile(tms, 95)), 2) if tms else 0.0,
        }

    return {
        "seed": seed,
        "mode": mode,
        "num_teams": len(team_ids),
        "map_size": [eng.maze.width, eng.maze.height],
        "num_balls": len(eng.maze.balls),
        "init_s": round(init_s, 2),
        "sim_s": round(sim_s, 2),
        "exp_047": _pack("exp_047_fan"),
        "exp_046": _pack("exp_046_convoy"),
        "top5": [_pack(r["team_id"]) for r in standings[:5]],
    }


def _fmt(p: Dict[str, Any], n_teams: int) -> str:
    return (
        f"rank=#{p['rank']:2d}/{n_teams} score={p['score']:4d} K={p['kills']:2d} L={p['losses']:2d} "
        f"evM={p['evac_mice']:2d} evC={p['evac_coins']:2d}/{p['coins_picked']:2d}({p['delivery_ratio']*100:4.1f}%) "
        f"min_r={p['min_r']:5.1f} 1stEv={p['first_evac_turn']} trap={p['trap_hits']} tele={p['teleports']} "
        f"ball={p['ball_hits']} exp={p['explored_cells']} | p50={p['p50_ms']}ms p95={p['p95_ms']}ms"
    )


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "25"
    seeds = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else [46001]
    all_res = []
    for sd in seeds:
        res = run_match(sd, mode=mode)
        all_res.append(res)
        print(f"\n[{mode}-TEAM SEED {sd}] map={res['map_size']} balls={res['num_balls']} sim={res['sim_s']}s", flush=True)
        print("  exp_047:", _fmt(res["exp_047"], res["num_teams"]), flush=True)
        print("  exp_046:", _fmt(res["exp_046"], res["num_teams"]), flush=True)
        print("  TOP 5:", [(t["team_id"], t["score"], f"ev={t['evac_mice']}/{t['evac_coins']}", f"K={t['kills']}", f"L={t['losses']}") for t in res["top5"]], flush=True)

    out_p = OUT_DIR / f"eval_{mode}_{'_'.join(map(str, seeds))}.json"
    out_p.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
