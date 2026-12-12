"""Head-to-head 25-team 900-turn server-realistic (823x823 / 911x911) benchmark for exp_046_center_convoy."""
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

OUT_DIR = ROOT / "experiments" / "exp_046_center_convoy"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_realistic_pool(exp046_params: Dict[str, Any] | None = None, include_044: bool = True) -> List[tuple[str, Any]]:
    roster: List[tuple[str, Any]] = [
        ("exp_046_convoy", create_agent("center_convoy", exp046_params or {})),
    ]
    if include_044:
        roster.append((
            "exp_044_fight",
            create_agent("cuda_squad_beam", {
                "ckpt": "experiments/exp_042_arena_return/current.pt",
                "cuda_search_width": 32,
                "beam_roots": 12,
                "beam_guard": 2,
                "stall_recall": True,
                "cover_attack": True,
                "avoid_loops": True,
                "fight_model": "experiments/exp_044_fight_value/model.json",
            }),
        ))
    # AntiFixies-like pure center runners
    for i in range(3):
        roster.append((f"runner_pure_{i}", create_agent("center_runner_pure")))
    # Ring killers (Dd / Unicorn / Hydra meta)
    for i in range(6):
        roster.append((f"ring_hydra_{i}", create_agent("hydra_pack_pure")))
    for i in range(4):
        roster.append((f"ring_solo_{i}", create_agent("solo_ring_hunter")))
    # Generalists / fighters
    for i in range(4):
        roster.append((f"squad_{i}", create_agent("centralized_squad")))
    for i in range(3):
        roster.append((f"beam_{i}", create_agent("wave_sync_beam")))
    for i in range(3 if include_044 else 4):
        roster.append((f"assassin_{i}", create_agent("assassin_pack")))
    return roster


def run_match(
    seed: int,
    max_turns: int = 900,
    scale: str = "server_realistic",
    exp046_params: Dict[str, Any] | None = None,
    include_044: bool = True,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    cfg = random_maze_config(rng, scale=scale)
    cfg.max_turns = max_turns
    cfg.squad_size = 5

    roster = make_realistic_pool(exp046_params=exp046_params, include_044=include_044)
    team_ids = [tid for tid, _ in roster]
    agents = {tid: ag for tid, ag in roster}

    t0 = time.perf_counter()
    eng = GameEngine(team_ids=team_ids, maze_cfg=cfg, seed=seed, round_id=f"sreal-{seed}")
    init_s = time.perf_counter() - t0

    cx, cy = float(eng.maze.cx), float(eng.maze.cy)
    tracked = ("exp_046_convoy", "exp_044_fight", "runner_pure_0", "ring_hydra_0")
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
            "spawn_blocks": 0,
        }
        for tid in team_ids
    }

    t_sim0 = time.perf_counter()
    for turn in range(max_turns):
        cmds = {}
        for tid in team_ids:
            obs = eng.get_observation(tid)
            obs.pop("_simMeta", None)  # Strictly public observation!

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
                elif rsn == "spawn":
                    st["spawn_blocks"] += 1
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
            "min_r": round(st["min_r"], 1),
            "first_evac_turn": st["first_evac_turn"],
            "recalls": st["recalls"],
            "trap_hits": st["trap_hits"],
            "teleports": st["teleports"],
            "ball_hits": st["ball_hits"],
            "dashes": st["dashes"],
            "heals": st["heals"],
            "spawn_blocks": st["spawn_blocks"],
            "p50_ms": round(float(np.percentile(tms, 50)), 2) if tms else 0.0,
            "p95_ms": round(float(np.percentile(tms, 95)), 2) if tms else 0.0,
            "max_ms": round(float(max(tms)), 2) if tms else 0.0,
        }

    top5 = [_pack(r["team_id"]) for r in standings[:5]]
    out = {
        "seed": seed,
        "scale": scale,
        "map_size": [eng.maze.width, eng.maze.height],
        "radius": eng.maze.radius,
        "num_balls": len(eng.maze.balls),
        "num_hatches": len(eng.maze.hatches),
        "num_teleports": len(eng.maze.teleports),
        "num_bags": len(eng.maze.initial_bags),
        "init_s": round(init_s, 2),
        "sim_s": round(sim_s, 2),
        "exp_046": _pack("exp_046_convoy"),
        "exp_044": _pack("exp_044_fight") if include_044 else None,
        "top5": top5,
    }
    return out


if __name__ == "__main__":
    seeds = [int(x) for x in sys.argv[1:]] if len(sys.argv) > 1 else [46001]
    all_res = []
    for sd in seeds:
        res = run_match(sd)
        all_res.append(res)
        p46 = res["exp_046"]
        p44 = res["exp_044"]
        print(
            f"\n[SEED {sd}] map={res['map_size']} balls={res['num_balls']} bags={res['num_bags']} sim={res['sim_s']}s\n"
            f"  exp_046: rank=#{p46['rank']:2d}/25 score={p46['score']:4d} K={p46['kills']:2d} L={p46['losses']:2d} "
            f"evM={p46['evac_mice']:2d} evC={p46['evac_coins']:2d}/{p46['coins_picked']:2d} min_r={p46['min_r']:5.1f} "
            f"1stEv={p46['first_evac_turn']} trap={p46['trap_hits']} tele={p46['teleports']} ball={p46['ball_hits']} "
            f"heal={p46['heals']} dash={p46['dashes']} rec={p46['recalls']} | p50={p46['p50_ms']}ms p95={p46['p95_ms']}ms",
            flush=True,
        )
        if p44:
            print(
                f"  exp_044: rank=#{p44['rank']:2d}/25 score={p44['score']:4d} K={p44['kills']:2d} L={p44['losses']:2d} "
                f"evM={p44['evac_mice']:2d} evC={p44['evac_coins']:2d}/{p44['coins_picked']:2d} min_r={p44['min_r']:5.1f} "
                f"1stEv={p44['first_evac_turn']} trap={p44['trap_hits']} tele={p44['teleports']} ball={p44['ball_hits']} "
                f"| p50={p44['p50_ms']}ms p95={p44['p95_ms']}ms",
                flush=True,
            )
        print("  TOP 5:", [(t["team_id"], t["score"], f"ev={t['evac_mice']}/{t['evac_coins']}", f"K={t['kills']}", f"L={t['losses']}") for t in res["top5"]], flush=True)

    (OUT_DIR / f"eval_{'_'.join(map(str, seeds))}.json").write_text(json.dumps(all_res, indent=2), encoding="utf-8")
