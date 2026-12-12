"""Small comparison of PPO and PPO with an extra synthetic BC term."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import multiprocessing as mp
from pathlib import Path

import torch

from experiments.bc_live_league import COMBAT_OPPONENTS
from experiments.run_benchmark import run_server_match
from ml.train_ppo_cuda import train_ppo_cuda

OUT = Path(__file__).resolve().parent
PARENT = OUT.parent / "exp_035_bc_combat" / "best.pt"


def train(demos, variants):
    for name in variants:
        torch.manual_seed(3700)
        train_ppo_cuda(
            bc_ckpt=PARENT, output_ckpt=OUT / (name + ".pt"),
            num_workers=2, ep_turns=120, max_updates=2, ppo_epochs=2,
            batch_size=256, critic_warmup_updates=0, lr=1e-5,
            event_reward=True, publish_dashboard=False, opponent_count=9,
            imitation_data=demos if name == "ppo_bc" else None,
            imitation_alpha=0.15 if name == "ppo_bc" else 0.,
        )


def evaluate():
    seeds = (35102, 35103)
    variants = {"bc": PARENT, "ppo": OUT / "ppo.pt", "ppo_bc": OUT / "ppo_bc.pt"}
    tasks = [
        (("bc-ppo-pilot", "ppo_mobile_solo", {"ckpt": str(ckpt)},
          list(COMBAT_OPPONENTS) * 4, seed, 260, "large", False), False)
        for ckpt in variants.values() for seed in seeds
    ]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(run_server_match, tasks))
    by_variant = {name: [] for name in variants}
    for name, row in zip((name for name in variants for _ in seeds), rows):
        row.pop("standings")
        by_variant[name].append(row)
    (OUT / "comparison.json").write_text(json.dumps(by_variant, indent=2))


if __name__ == "__main__":
    mp.set_start_method("spawn")
    parser = argparse.ArgumentParser()
    parser.add_argument("demos", type=Path)
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--train-only", choices=("ppo", "ppo_bc"))
    args = parser.parse_args()
    if args.train_only:
        train(args.demos, (args.train_only,))
    else:
        if not args.evaluate_only:
            train(args.demos, ("ppo", "ppo_bc"))
        evaluate()
