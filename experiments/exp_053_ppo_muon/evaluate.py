"""Both fine-tunes face the same 24 rivals on four fresh maps."""

import argparse
import json

from experiments.run_benchmark import run_single_match

from .train import OUT, SEEDS

RIVALS = (
    ["peek_convoy", "center_convoy"]
    + ["center_runner_pure"] * 3
    + ["hydra_pack_pure"] * 6
    + ["solo_ring_hunter"] * 4
    + ["centralized_squad"] * 3
    + ["wave_sync_beam"] * 3
    + ["assassin_pack"] * 3
)


def main(arm, seed):
    record = arm == "muon" and seed == SEEDS[0]
    config = {"ckpt": str(OUT / arm / "latest.pt"), "deterministic": True}
    result = run_single_match(
        ("paired053", "giga_v3", config, RIVALS, seed, 900, "server_realistic", record),
        server_observations=True,
    )
    if record:
        with (OUT / "replay.json").open("w") as f:
            json.dump(result.pop("replay"), f, separators=(",", ":"))
    (OUT / arm / f"seed_{seed}.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=("adamw", "muon"))
    p.add_argument("seed", type=int, choices=SEEDS)
    args = p.parse_args()
    main(args.arm, args.seed)
