"""Measure live squad diameter on the same weights, maps and opponents."""
import argparse
import json
from itertools import combinations
from pathlib import Path
from statistics import mean

from experiments.exp_053_ppo_muon.evaluate import RIVALS
from experiments.run_benchmark import run_single_match

ROOT = Path(__file__).parent


def evaluate(tag, seed):
    diameters = []

    def observe(engine, agents, cmds, tid):
        mice = [m for m in engine.teams[tid].mice if m.alive]
        if len(mice) >= 2:
            diameters.append(max(abs(a.x-b.x) + abs(a.y-b.y) for a,b in combinations(mice, 2)))

    result = run_single_match(("pack054", "giga_v3", {"ckpt": str(ROOT / "start.pt")},
                               RIVALS, seed, 900, "server_realistic", False),
                              server_observations=True, observe_decision=observe)
    result.update(multi_turns=len(diameters), mean_diameter=mean(diameters))
    (ROOT / f"{tag}_{seed}.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    evaluate(args.tag, args.seed)
