"""Evaluate saved group-rollout policies and their parent on paired full rounds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path

from experiments.bc_live_league import COMBAT_OPPONENTS
from experiments.exp_038_group_rollouts.train import PARENT
from experiments.run_benchmark import run_server_match


def evaluate(directory, turns, ppo_control=None):
    variants = ({"ppo_control": ppo_control} if ppo_control else
                {"parent": PARENT, **{name: directory / f"{name}.pt" for name in ("ce", "rank", "grpo")}})
    seeds = (20390, 20491) if turns == 900 else (35104, 35105)
    scale = "server" if turns == 900 else "large"
    labels = [name for name in variants for _ in seeds]
    jobs = [
        (("group-rollout-eval", "ppo_mobile_solo", {"ckpt": str(path)}, list(COMBAT_OPPONENTS) * 4,
          seed, turns, scale, False), False)
        for path in variants.values() for seed in seeds
    ]
    rows = {name: [] for name in variants}
    with ProcessPoolExecutor(max_workers=6) as pool:
        for name, row in zip(labels, pool.map(run_server_match, jobs)):
            row.pop("standings")
            if sum(row[k] for k in ("delivered_coins", "dropped_coins", "recalled_coins", "held_end")) != row["picked_coins"]:
                raise RuntimeError(f"Unbalanced cargo for {name} on seed {row['seed']}")
            rows[name].append(row)
            path = directory / (f"ppo_control_{turns}.json" if ppo_control else f"matches_{turns}.json")
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(rows, indent=2))
            tmp.replace(path)
            print(name, row["seed"], row["rank"], row["score"], row["kills"], row["losses"],
                  row["delivered_coins"], row["picked_coins"], flush=True)


if __name__ == "__main__":
    mp.set_start_method("spawn")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--turns", type=int, default=900, choices=(260, 900))
    parser.add_argument("--ppo-control", type=Path)
    args = parser.parse_args()
    evaluate(args.directory, args.turns, args.ppo_control)
