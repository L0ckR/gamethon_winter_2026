"""Measure server-confirmed exposure to new floor by vulnerable carriers."""
from collections import Counter
import json
from pathlib import Path

from experiments.stats_scraper import ROOT, atomic_write

OUT = Path(__file__).resolve().parent


def exposure(number):
    rows = {}
    paths = (ROOT / "experiments/live_logs").glob(f"dats-escape-test-{number}_*.jsonl")
    for path in sorted(paths, key=lambda p: p.name[-21:]):
        with path.open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    break
                row = json.loads(line)
                if row.get("_type") == "turn":
                    rows[row["obs"]["turnNo"]] = row
    passed = set()
    counts = {key: Counter() for key in ("previously_crossed", "no_confirmed_crossing")}
    for t, row in sorted(rows.items()):
        if t+1 not in rows or row.get("move_http") != 200:
            continue
        response = row.get("move_resp") or {}
        if response.get("code") != 0 or response.get("errors"):
            continue
        mice = {m["id"]: m for m in row["obs"].get("mice") or []}
        moves = {v["mouseId"]: v for v in rows[t+1]["obs"].get("moves") or []}
        crossed_now = set()
        for order in row["cmd"].get("mice") or []:
            mid = order["id"]
            mouse = mice.get(mid)
            move = moves.get(mid, {})
            path = order.get("path") or []
            steps = move.get("steps", 0)
            if (not mouse or order.get("target") or move.get("action") != "move"
                    or move.get("reason") == "teleport" or move.get("requested") != len(path)
                    or not 0 < steps <= len(path) or path[steps-1] != move.get("position")):
                continue
            prefix = list(map(tuple, path[:steps]))
            crossed_now.update(prefix)
            if mouse["pocket"]["coins"] and mouse["hp"] <= 50 and not mouse["equipment"]["cap"]:
                for point in prefix:
                    key = "previously_crossed" if point in passed else "no_confirmed_crossing"
                    counts[key]["steps"] += 1
                if move.get("reason") == "trap" and move.get("alive") is False:
                    counts[key]["fatal_trap_endpoints"] += 1
        passed.update(crossed_now)
    return dict(round=number, last=max(rows, default=None), counts=counts)


if __name__ == "__main__":
    rounds = [exposure(n) for n in range(49, 57)]
    atomic_write(OUT / "footsteps.json", {"rounds": rounds})
    for key in rounds[0]["counts"]:
        counts = sum((r["counts"][key] for r in rounds), Counter())
        print(key, counts)
