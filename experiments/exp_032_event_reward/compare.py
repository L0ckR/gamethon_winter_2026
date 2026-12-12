"""Paired PPO training and disjoint evaluation. Run with PYTHONPATH=. PYTHONHASHSEED=0."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import torch

from experiments.evaluate_solo import OPPONENTS, register
from experiments.run_benchmark import run_single_match
from ml.event_reward import EventWeights
from ml.train_ppo_cuda import CKPT_DIR, train_ppo_cuda

OUT = Path(__file__).resolve().parent


def compare(selected=None):
    results_path = OUT / "comparison.json"
    results = json.loads(results_path.read_text()) if selected else {}
    modes = (selected,) if selected else ("route", "events", "delivery", "tuned")
    for mode in modes:
        torch.manual_seed(3200)
        checkpoint = train_ppo_cuda(
            policy_ckpt=CKPT_DIR / "ppo_cuda_best.pt", output_ckpt=OUT / (mode + ".pt"),
            route_reward=mode == "route", event_reward=mode != "route", delivery_only_trace=mode != "events",
            delivery_share=0.25 if mode == "tuned" else 1.0,
            weights=EventWeights() if mode == "tuned" else EventWeights(0.5, 1.5, 0.25),
            publish_dashboard=False, num_workers=3, ep_turns=140,
            max_updates=3, critic_warmup_updates=0, ppo_epochs=2, batch_size=256,
        )
        jobs = []
        for i in range(8):
            scale = "medium" if i < 4 else "server"
            opponents = OPPONENTS if i < 4 else OPPONENTS * 6
            jobs.append(("event-pilot", "ppo_mobile_solo", {"ckpt": str(checkpoint)}, opponents,
                         20320+i, 200, scale, i == 0 and mode == "tuned"))
        with ProcessPoolExecutor(max_workers=2) as pool:
            rows = []
            for job, result in zip(jobs, pool.map(run_single_match, jobs)):
                if "replay" in result:
                    (OUT / "replay.json").write_text(json.dumps(result.pop("replay"), separators=(",",":")))
                result.pop("standings")
                rows.append(dict(result, scale=job[6], teams=len(job[3])+1))
                print(mode, rows[-1], flush=True)
        if selected and results_path.exists():
            results.update(json.loads(results_path.read_text()))
        results[mode] = rows
        results_path.write_text(json.dumps(results, indent=2))
    if "tuned" not in results:
        return
    register(OUT.name, "ppo_mobile_solo", {"ckpt": str(OUT/"tuned.pt")},
             "Event reward with full-episode delivery credit. Eight paired maps across 5 and 25 teams.",
             "exp_031_ppo_route_reward", results["tuned"])


def mobility_check(selected=None):
    path = OUT / "mobility.json"
    data = json.loads(path.read_text()) if selected and path.exists() else {}
    for mode in ((selected,) if selected else ("route", "delivery", "tuned")):
        jobs = [("event-mobility", "ppo_mobile_solo", {"ckpt": str(OUT / (mode + ".pt"))},
                 OPPONENTS, seed, 200, "medium", False) for seed in range(20440, 20444)]
        with ProcessPoolExecutor(max_workers=2) as pool:
            rows = list(pool.map(run_single_match, jobs))
        for row in rows:
            row.pop("standings")
        data[mode] = rows
    path.write_text(json.dumps(data, indent=2))


def long_check(mode):
    # Fresh map, full match clock, and the same 24 opponents for both checkpoints.
    args = ("event-long", "ppo_mobile_solo", {"ckpt": str(OUT / (mode + ".pt"))},
            OPPONENTS * 6, 20390, 900, "server", False)
    result = run_single_match(args)
    result.pop("standings")
    (OUT / ("long_" + mode + ".json")).write_text(json.dumps(result, indent=2))
    print(mode, "900 turns", result, flush=True)


if __name__ == "__main__":
    import multiprocessing as mp
    mp.set_start_method("spawn")
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("route","events","delivery","tuned"))
    parser.add_argument("--long", choices=("route", "delivery", "tuned"))
    parser.add_argument("--mobility", action="store_true")
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if args.audit:
        job = ("event-pilot", "ppo_mobile_solo", {"ckpt": str(OUT / "tuned.pt")},
               OPPONENTS, 20323, 200, "medium", False)
        result = run_single_match(job, reward_audit=True)
        result.pop("standings")
        (OUT / "episode_reward.json").write_text(json.dumps(result, indent=2))
    elif args.mobility:
        mobility_check(args.mode)
    elif args.long:
        long_check(args.long)
    else:
        compare(args.mode)
