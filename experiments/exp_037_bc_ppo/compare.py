"""Controlled BC vs PPO vs PPO+BC comparison using the synthetic data bundle."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path

import torch

from experiments.bc_live_league import COMBAT_OPPONENTS
from experiments.exp_037_bc_ppo.audit_dataset import verify
from experiments.exp_037_bc_ppo.fit_bc import assess, fit
from experiments.run_benchmark import run_server_match
from ml.train_ppo_cuda import train_ppo_cuda

PARENT = Path(__file__).resolve().parents[1] / "exp_035_bc_combat" / "best.pt"


def train(out, train_data, val_data, updates):
    fit(PARENT, train_data, val_data, out / "bc_only.pt")
    for mode in ("ppo_only", "ppo_plus_bc"):
        torch.manual_seed(3700)
        mixed = mode == "ppo_plus_bc"
        train_ppo_cuda(
            bc_ckpt=PARENT, output_ckpt=out / (mode + ".pt"),
            num_workers=2, ep_turns=120, max_updates=updates, ppo_epochs=2,
            batch_size=256, critic_warmup_updates=0, lr=1e-5,
            event_reward=True, publish_dashboard=False, opponent_count=9,
            imitation_data=train_data if mixed else None, imitation_alpha=0.15 if mixed else 0.,
            checkpoint_on_last_update=True, public_observations=True, solo_inputs=True,
        )


def evaluate(out, test_data, full):
    checkpoints = {"parent": PARENT, **{
        mode: out / (mode + ".pt") for mode in ("bc_only", "ppo_only", "ppo_plus_bc")
    }}
    action_metrics = {mode: assess(path, test_data) for mode, path in checkpoints.items()}
    (out / "heldout_actions.json").write_text(json.dumps(action_metrics, indent=2))
    seeds = (35102, 35103) if not full else (20390, 20491)
    turns, scale = (900, "server") if full else (260, "large")
    tasks = [
        (("bc-ppo-paired", "ppo_mobile_solo", {"ckpt": str(path)},
          list(COMBAT_OPPONENTS) * 4, seed, turns, scale, False),
         "exp_037 · BC synth" if mode == "bc_only" else False)
        for mode, path in checkpoints.items() for seed in seeds
    ]
    by_mode = {name: [] for name in checkpoints}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for mode, row in zip((mode for mode in checkpoints for _ in seeds), pool.map(run_server_match, tasks)):
            row.pop("standings")
            coins = sum(row[field] for field in ("delivered_coins", "dropped_coins", "recalled_coins", "held_end"))
            if row["picked_coins"] != coins:
                raise RuntimeError(f"Unbalanced cargo for {mode} on seed {row['seed']}")
            by_mode[mode].append(row)
            print(mode, row["seed"], "rank", row["rank"], "kills", row["kills"],
                  "losses", row["losses"], "coins", row["delivered_coins"], flush=True)
    (out / ("full_rounds.json" if full else "combat_rounds.json")).write_text(json.dumps(by_mode, indent=2))


if __name__ == "__main__":
    mp.set_start_method("spawn")
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--updates", type=int, default=3)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    train_data, val_data, test_data = [args.dataset / (split + ".npz") for split in ("train", "val", "test")]
    (args.out / "dataset_audit.json").write_text(json.dumps(verify([train_data, val_data, test_data]), indent=2))
    if not args.evaluate_only:
        train(args.out, train_data, val_data, args.updates)
    evaluate(args.out, test_data, args.full)
