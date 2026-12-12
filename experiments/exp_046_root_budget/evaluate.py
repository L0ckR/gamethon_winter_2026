"""Paired evaluation with the archived 12-root control from experiment 045."""

import argparse
import json
from pathlib import Path

from experiments.exp_043_cuda_beam.evaluate import LEAGUE_OPPONENTS, run_single_match
from experiments.exp_045_beam_budget.evaluate import OUT as CONTROL
from experiments.exp_045_beam_budget.evaluate import SEEDS

OUT = Path(__file__).resolve().parent


def params(roots):
    return dict(
        json.loads((CONTROL / "meta.json").read_text())["params"],
        beam_roots=roots,
        attack_audit=True,
    )


def match(roots, seed):
    record = seed == SEEDS[0]
    result = run_single_match(
        (
            "paired045",
            "joint_cmpo_bc",
            params(roots),
            (LEAGUE_OPPONENTS * 2)[:24],
            seed,
            900,
            "large",
            record,
        ),
        server_observations=True,
        reward_audit=True,
    )
    result.pop("standings")
    if record:
        replay = result.pop("replay")
        replay.update(exp_id=OUT.name, seed=seed, beam_roots=roots)
        (OUT / f"replay_{roots}.json").write_text(
            json.dumps(replay, separators=(",", ":"))
        )
    (OUT / f"r{roots}_{seed}.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("roots", choices=(12, 24, 48), type=int)
    p.add_argument("seed", choices=SEEDS, type=int)
    args = p.parse_args()
    match(args.roots, args.seed)
