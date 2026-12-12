"""Paired local PPO reward pilot. Run with PYTHONHASHSEED=0 and PYTHONPATH=."""
import json
from pathlib import Path

import torch

from experiments.evaluate_solo import OPPONENTS, register
from experiments.run_benchmark import run_single_match
from ml.train_ppo_cuda import CKPT_DIR, train_ppo_cuda

OUT = Path(__file__).resolve().parent
SEEDS = [19311, 19312, 19313, 19314]


def compare():
    results = {}
    for mode in ("baseline", "route"):
        torch.manual_seed(3100)
        checkpoint = train_ppo_cuda(
            policy_ckpt=CKPT_DIR / "ppo_cuda_best.pt",
            output_ckpt=OUT / (mode + ".pt"),
            route_reward=mode == "route",
            publish_dashboard=False,
            num_workers=2,
            ep_turns=120,
            max_updates=1,
            critic_warmup_updates=0,
            ppo_epochs=2,
            batch_size=128,
        )
        rows = []
        for seed in SEEDS:
            result = run_single_match(("reward-pilot", "ppo_mobile_solo", {"ckpt": str(checkpoint)},
                                       OPPONENTS, seed, 200, "medium", False))
            rows.append({k: result[k] for k in ("seed", "rank", "score", "kills", "wall_hits")})
        results[mode] = rows
        (OUT / "comparison.json").write_text(json.dumps(results, indent=2))
        print(mode, rows, flush=True)
        if mode == "route":
            record_candidate(rows)


def record_candidate(rows):
    register(
        OUT.name, "ppo_mobile_solo", {"ckpt": str(OUT / "route.pt")},
        "PPO reward pilot: traversable distance to exits with cargo and wall penalties. "
        "One update, four medium maps, 200 turns, paired baseline in comparison.json.",
        "exp_025_ppo_mobile_solo", [dict(r, won=int(r["rank"] == 1)) for r in rows],
    )


if __name__ == "__main__":
    compare()
