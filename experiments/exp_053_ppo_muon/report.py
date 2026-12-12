"""Summarize optimizer diagnostics and paired held-out matches."""

import json
import re
from statistics import mean, median

from .train import OUT, SEEDS


def main():
    summary = {}
    for arm in ("adamw", "muon"):
        games = [
            json.loads((OUT / arm / f"seed_{seed}.json").read_text()) for seed in SEEDS
        ]
        assert [g["seed"] for g in games] == list(SEEDS)
        logs = (OUT / arm / "train.log").read_text().splitlines()
        updates = [line for line in logs if line.startswith("[PPG-PPO")]
        assert len(updates) == 5
        summary[arm] = {
            "scores": [g["score"] for g in games],
            "ranks": [g["rank"] for g in games],
            "mean_score": mean(g["score"] for g in games),
            "median_score": median(g["score"] for g in games),
            "mean_rank": mean(g["rank"] for g in games),
            "win_rate": mean(g["won"] for g in games),
            **{
                k: sum(g[k] for g in games)
                for k in (
                    "kills",
                    "losses",
                    "expeditions",
                    "delivered_coins",
                    "picked_coins",
                )
            },
            "turn_ms": mean(g["turn_ms"] for g in games),
            "mean_ppo_kl": mean(
                float(re.search(r"ppo_kl=([\d.]+)", line)[1]) for line in updates
            ),
            "gpu_phase_seconds": sum(
                float(re.search(r"gpu=([\d.]+)s", line)[1]) for line in updates
            ),
            "fresh_frames": sum(
                int(re.search(r"fresh=(\d+)", line)[1]) for line in updates
            ),
        }
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
