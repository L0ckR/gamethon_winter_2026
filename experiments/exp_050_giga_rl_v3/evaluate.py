"""Benchmark exp_050_giga_rl_v3 (16.53M Joint Squad Transformer RL) on 4x 823x823/911x911 25-team 900-turn matches."""
from __future__ import annotations

import argparse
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

OUT_DIR = ROOT / "experiments" / "exp_050_giga_rl_v3"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_25_pool(ckpt: str) -> List[tuple[str, Any]]:
    roster: List[tuple[str, Any]] = [
        ("exp_050_rl_v3", create_agent("giga_v3", {"ckpt": ckpt, "deterministic": True})),
        ("exp_048_peek", create_agent("peek_convoy")),
        ("exp_046_convoy", create_agent("center_convoy", {"enable_combat": True, "enable_recall": True, "carrier_heal_hp": 75, "h_weight": 1.25})),
    ]
    for i in range(3):
        roster.append((f"runner_pure_{i}", create_agent("center_runner_pure")))
    for i in range(6):
        roster.append((f"ring_hydra_{i}", create_agent("hydra_pack_pure")))
    for i in range(4):
        roster.append((f"ring_solo_{i}", create_agent("solo_ring_hunter")))
    for i in range(3):
        roster.append((f"squad_{i}", create_agent("centralized_squad")))
    for i in range(3):
        roster.append((f"beam_{i}", create_agent("wave_sync_beam")))
    for i in range(3):
        roster.append((f"assassin_{i}", create_agent("assassin_pack")))
    assert len(roster) == 25
    return roster


def run_match(seed: int, ckpt: str, max_turns: int = 900) -> Dict[str, Any]:
    rng = random.Random(seed)
    cfg = random_maze_config(rng, scale="server_realistic")
    cfg.max_turns = max_turns
    cfg.squad_size = 5
    roster = make_25_pool(ckpt)

    team_ids = [tid for tid, _ in roster]
    agents = {tid: ag for tid, ag in roster}
    eng = GameEngine(team_ids=team_ids, maze_cfg=cfg, seed=seed, round_id=f"s50-{seed}")

    cx, cy = float(eng.maze.cx), float(eng.maze.cy)
    tracked = ("exp_050_rl_v3", "exp_048_peek", "exp_046_convoy")
    stats: Dict[str, Dict[str, Any]] = {
        tid: {"think_ms": [], "min_r": 9999.0, "first_evac_turn": None, "evac_mice": 0, "evac_coins": 0, "coins_picked": 0, "ball_hits": 0}
        for tid in team_ids
    }

    t0 = time.perf_counter()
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
        if done:
            break

    sim_s = time.perf_counter() - t0
    standings = eng.get_standings()
    by_id = {r["team_id"]: r for r in standings}

    def _pack(tid: str) -> Dict[str, Any]:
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
            "delivery_ratio": round(st["evac_coins"] / max(1, st["coins_picked"]), 3),
            "min_r": round(st["min_r"], 1),
            "first_evac_turn": st["first_evac_turn"],
            "ball_hits": st["ball_hits"],
            "p50_ms": round(float(np.percentile(tms, 50)), 2) if tms else 0.0,
            "p95_ms": round(float(np.percentile(tms, 95)), 2) if tms else 0.0,
        }

    return {
        "seed": seed,
        "map_size": [eng.maze.width, eng.maze.height],
        "sim_s": round(sim_s, 2),
        "exp_050": _pack("exp_050_rl_v3"),
        "exp_048": _pack("exp_048_peek"),
        "exp_046": _pack("exp_046_convoy"),
        "top5": [_pack(r["team_id"]) for r in standings[:5]],
    }


def _fmt(p: Dict[str, Any]) -> str:
    return (
        f"rank=#{p['rank']:2d}/25 score={p['score']:4d} K={p['kills']:2d} L={p['losses']:2d} "
        f"evM={p['evac_mice']:2d} evC={p['evac_coins']:2d}/{p['coins_picked']:2d}({p['delivery_ratio']*100:4.1f}%) "
        f"1stEv={p['first_evac_turn']} ball={p['ball_hits']} | p50={p['p50_ms']}ms p95={p['p95_ms']}ms"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("seeds", nargs="*", type=int, default=[46001])
    ap.add_argument("--ckpt", default=str(ROOT / "ml/checkpoints/giga_rl_v3_best.pt"))
    args = ap.parse_args()
    res_list = []
    for sd in args.seeds:
        res = run_match(sd, ckpt=args.ckpt)
        res_list.append(res)
        print(f"\n[SEED {sd}] map={res['map_size']} sim={res['sim_s']}s", flush=True)
        print("  exp_050_rl_v3:", _fmt(res["exp_050"]), flush=True)
        print("  exp_048_peek :", _fmt(res["exp_048"]), flush=True)
        print("  exp_046_cnvy :", _fmt(res["exp_046"]), flush=True)
    (OUT_DIR / f"eval_{'_'.join(map(str, args.seeds))}.json").write_text(json.dumps(res_list, indent=2), encoding="utf-8")
