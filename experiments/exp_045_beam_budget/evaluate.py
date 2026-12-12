"""Fresh paired rounds; keep IDs, observation, weights and opponents fixed."""

import argparse
import json
from pathlib import Path

from experiments.exp_043_cuda_beam.evaluate import LEAGUE_OPPONENTS, run_single_match

OUT = Path(__file__).resolve().parent
PARENT = OUT.parent / "exp_044_fight_value"
SEEDS = (451101, 451102, 451103, 451104)


def match(w, d, seed, record=False):
    params = dict(
        json.loads((PARENT / "meta.json").read_text())["params"],
        cuda_search_width=w,
        cuda_search_depth=d,
        attack_audit=True,
    )
    args = (
        "paired045",
        "joint_cmpo_bc",
        params,
        (LEAGUE_OPPONENTS * 2)[:24],
        seed,
        900,
        "large",
        record,
    )
    r = run_single_match(args, server_observations=True, reward_audit=True)
    r.pop("standings")
    if record:
        replay = r.pop("replay")
        replay.update(exp_id=OUT.name, seed=seed, width=w, depth=d)
        with (OUT / "replay.json").open("w") as f:
            json.dump(replay, f, separators=(",", ":"))
    (OUT / f"w{w}d{d}_{seed}.json").write_text(json.dumps(r, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("width", type=int)
    p.add_argument("depth", type=int)
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    match(args.width, args.depth, args.seed, args.record)
