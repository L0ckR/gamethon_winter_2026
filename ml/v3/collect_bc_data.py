"""Multi-Teacher + Live-Log BC v3 Dataset Collector (12 parallel CPU workers on server_calibrated)."""
from __future__ import annotations

import glob
import json
import multiprocessing as mp
import pathlib
import random
import sys
import time
from typing import Dict, List

import numpy as np
import torch

ROOT = pathlib.Path("/home/ivan/projects/gt")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.archetypes import create_agent
from agents.peek_convoy import PeekConvoyAgent
from ml.v3.action_space import build_squad_context, map_teacher_cmd_to_macros
from ml.v3.features import MouseHistoryTracker, extract_squad_features
from sim.engine import GameEngine
from ml.v3.server_profile import LOCAL_TEAMS, ROUND_TURNS, arena, decoder

DATA_DIR = ROOT / "ml" / "v3" / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def _worker_collect(args):
    wid, n_episodes, ep_turns, seed_base, v4_mode = args
    rng = random.Random(seed_base + wid * 1000)
    samples: List[dict] = []

    if v4_mode:
        teacher_specs = [
            ("center_convoy", {"enable_combat": True, "enable_recall": True, "carrier_heal_hp": 75, "h_weight": 1.25}),
            ("peek_convoy", {}),
        ]
    else:
        teacher_specs = [
            ("center_convoy", {}),
            ("peek_convoy", {}),
            ("center_runner_pure", {}),
        ]
    opp_pool = ["hydra_pack_pure", "solo_ring_hunter", "centralized_squad", "wave_sync_beam", "assassin_pack", "center_runner_pure"]

    for ep in range(n_episodes):
        seed = seed_base + wid * 1000 + ep
        cfg = arena(rng, ep_turns)

        t_arch, t_prm = teacher_specs[ep % len(teacher_specs)]
        t_agent = create_agent(t_arch, t_prm)
        helper = decoder()
        hist = MouseHistoryTracker()

        n_opps = LOCAL_TEAMS - 1
        opps = {f"opp_{i}": create_agent(rng.choice(opp_pool)) for i in range(n_opps)}
        team_ids = ["teacher"] + list(opps.keys())
        eng = GameEngine(team_ids=team_ids, maze_cfg=cfg, seed=seed, round_id=f"bc3-w{wid}-e{ep}")

        for turn in range(ep_turns):
            cmds = {}
            obs_t = eng.get_observation("teacher")
            obs_t.pop("_simMeta", None)
            t_cmd = t_agent.act(obs_t)
            cmds["teacher"] = t_cmd

            mice = obs_t.get("mice") or []
            if mice:
                hist.update(obs_t)
                ctx = build_squad_context(helper, obs_t, update_helper=True)
                macs, rec = map_teacher_cmd_to_macros(helper, ctx, t_cmd)
                # Keep 100% of combat/loot/recall/low-hp frames and 50% of pure cruising frames
                has_event = rec == 1 or any(m >= 5 for m in macs) or any(int(m.get("hp", 100)) <= 60 for m in mice) or bool(ctx.enemies)
                if has_event or rng.random() < 0.55:
                    feats = extract_squad_features(helper, ctx, hist)
                    y_mac = np.full(10, -100, dtype=np.int64)
                    y_mac[: len(macs)] = macs
                    samples.append({
                        "ego": feats["ego"],
                        "mice": feats["mice"].astype(np.float16),
                        "mouse_mask": feats["mouse_mask"],
                        "enemies": feats["enemies"].astype(np.float16),
                        "enemy_mask": feats["enemy_mask"],
                        "loot": feats["loot"].astype(np.float16),
                        "loot_mask": feats["loot_mask"],
                        "action_mask": feats["action_mask"],
                        "recall_legal": feats["recall_legal"],
                        "target_macros": y_mac,
                        "target_recall": np.float32(rec),
                    })

            for oid, op in opps.items():
                oo = eng.get_observation(oid)
                oo.pop("_simMeta", None)
                cmds[oid] = op.act(oo)

            if eng.step(cmds):
                break
    return samples


def _collect_from_live_logs() -> List[dict]:
    """Re-label real server observations from test-1..test-14 with fixed PeekConvoyAgent teacher!"""
    out: List[dict] = []
    files = sorted(glob.glob(str(ROOT / "experiments/live_logs/dats-escape-test-*.jsonl")))
    for p in files[-22:]:
        teacher = PeekConvoyAgent()
        helper = decoder()
        hist = MouseHistoryTracker()
        for line in open(p, encoding="utf-8"):
            try:
                obs = json.loads(line).get("obs") or {}
            except Exception:
                continue
            if not obs or not (obs.get("mice") or []):
                continue
            hist.update(obs)
            t_cmd = teacher.act(obs)
            ctx = build_squad_context(helper, obs, update_helper=True)
            if not ctx.mice:
                continue
            macs, rec = map_teacher_cmd_to_macros(helper, ctx, t_cmd)
            feats = extract_squad_features(helper, ctx, hist)
            y_mac = np.full(10, -100, dtype=np.int64)
            y_mac[: len(macs)] = macs
            out.append({
                "ego": feats["ego"],
                "mice": feats["mice"].astype(np.float16),
                "mouse_mask": feats["mouse_mask"],
                "enemies": feats["enemies"].astype(np.float16),
                "enemy_mask": feats["enemy_mask"],
                "loot": feats["loot"].astype(np.float16),
                "loot_mask": feats["loot_mask"],
                "action_mask": feats["action_mask"],
                "recall_legal": feats["recall_legal"],
                "target_macros": y_mac,
                "target_recall": np.float32(rec),
            })
    return out


def collect_all(
    num_workers: int = 12,
    episodes_per_worker: int = 18,
    ep_turns: int = ROUND_TURNS,
    out_path: pathlib.Path | None = None,
    v4_mode: bool = False,
) -> pathlib.Path:
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    seed_base = 80000 if v4_mode else 50000
    tasks = [(w, episodes_per_worker, ep_turns, seed_base, v4_mode) for w in range(num_workers)]
    all_samples: List[dict] = []
    with ctx.Pool(num_workers) as pool:
        for res in pool.map(_worker_collect, tasks):
            all_samples.extend(res)
    sim_n = len(all_samples)

    live_samples = _collect_from_live_logs()
    all_samples.extend(live_samples)

    # Load and 5x upweight engine-verified synthetic tactical scenarios
    syn_p = DATA_DIR / "synth_tactical.pt"
    syn_n = 0
    if syn_p.exists():
        syn = torch.load(str(syn_p), weights_only=True)
        n_s = syn["ego"].shape[0]
        syn_n = n_s
        for _ in range(5):
            for idx in range(n_s):
                all_samples.append({
                    "ego": syn["ego"][idx].numpy(),
                    "mice": syn["mice"][idx].half().numpy(),
                    "mouse_mask": syn["mouse_mask"][idx].numpy(),
                    "enemies": syn["enemies"][idx].half().numpy(),
                    "enemy_mask": syn["enemy_mask"][idx].numpy(),
                    "loot": syn["loot"][idx].half().numpy(),
                    "loot_mask": syn["loot_mask"][idx].numpy(),
                    "action_mask": syn["action_mask"][idx].numpy(),
                    "recall_legal": syn["recall_legal"][idx].numpy(),
                    "target_macros": syn["target_macros"][idx].numpy(),
                    "target_recall": syn["target_recall"][idx].numpy(),
                })

    out_path = out_path or (DATA_DIR / ("bc_v4_dataset.pt" if v4_mode else "bc_v3_dataset.pt"))
    packed = {
        k: torch.from_numpy(np.stack([s[k] for s in all_samples]))
        for k in all_samples[0].keys()
    }
    torch.save(packed, str(out_path))
    dt = time.perf_counter() - t0
    tot_mice = int((packed["target_macros"] >= 0).sum().item())
    print(
        f"BC Dataset collected in {dt:.1f}s: {len(all_samples):,} squad frames "
        f"({tot_mice:,} mouse decisions | 4x rot aug = {tot_mice*4:,}) | "
        f"sim={sim_n:,} live={len(live_samples):,} synth={syn_n:,}x5 -> {out_path}",
        flush=True,
    )
    return out_path


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--episodes", type=int, default=18)
    ap.add_argument("--turns", type=int, default=ROUND_TURNS)
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--v4", action="store_true")
    args = ap.parse_args()
    collect_all(
        num_workers=args.workers,
        episodes_per_worker=args.episodes,
        ep_turns=args.turns,
        out_path=pathlib.Path(args.out) if args.out else None,
        v4_mode=args.v4,
    )
