"""Fresh matched full rounds for the 2-by-2 beam budget experiment."""

import argparse
import json
from pathlib import Path

from experiments.exp_043_cuda_beam.evaluate import LEAGUE_OPPONENTS, run_single_match
from experiments.exp_046_root_budget.evaluate import params

OUT = Path(__file__).resolve().parent
SEEDS = (471101, 471102, 471103, 471104)
CONFIGS = {
    f"r{roots}w{width}": (roots, width) for roots in (48, 96) for width in (1024, 2048)
}

CONFIGS["r96w2048reserve"] = (96, 2048)


def config(name):
    roots, width = CONFIGS[name]
    return dict(
        params(roots),
        cuda_search_width=width,
        reserve_attack_plies=4 if name.endswith("reserve") else 0,
    )


def main(name, seed):
    record = seed == SEEDS[0]
    row = run_single_match(
        (
            "paired047",
            "joint_cmpo_bc",
            config(name),
            (LEAGUE_OPPONENTS * 2)[:24],
            seed,
            900,
            "large",
            record,
        ),
        server_observations=True,
        reward_audit=True,
    )
    row.pop("standings")
    if record:
        replay = row.pop("replay")
        replay.update(exp_id=OUT.name, budget=name, seed=seed)
        (OUT / f"replay_{name}.json").write_text(
            json.dumps(replay, separators=(",", ":"))
        )
    (OUT / f"{name}_{seed}.json").write_text(json.dumps(row, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=CONFIGS)
    p.add_argument("seed", type=int, choices=SEEDS)
    args = p.parse_args()
    main(args.name, args.seed)
