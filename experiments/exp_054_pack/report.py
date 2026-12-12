"""Aggregate four paired 900-turn matches per decoder."""
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).parent
SEEDS = range(54101, 54105)


def main():
    report = {}
    for version in ("before", "after", "spaced"):
        rows = [json.loads((ROOT / f"{version}_{seed}.json").read_text()) for seed in SEEDS]
        turns = sum(r["multi_turns"] for r in rows)
        report[version] = {
            "mean_diameter": sum(r["mean_diameter"] * r["multi_turns"] for r in rows) / turns,
            "multi_mouse_turns": turns,
            "mean_score": mean(r["score"] for r in rows),
            "mean_rank": mean(r["rank"] for r in rows),
            **{k: sum(r[k] for r in rows) for k in ("collisions", "kills", "losses", "picked_coins",
                "delivered_coins", "healthy_stationary", "healthy_turns", "squad_wipes")},
        }
    (ROOT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
