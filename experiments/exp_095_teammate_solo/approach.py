"""Measure the observed distance to center and the event ending each cargo spell."""
from collections import Counter
import json
import math
from pathlib import Path
import statistics

from experiments.stats_scraper import ROOT, atomic_write


def calculate(number):
    records = {}
    paths = (ROOT / "experiments/live_logs").glob(f"dats-escape-test-{number}_*.jsonl")
    for path in sorted(paths, key=lambda p: p.name[-21:]):
        with path.open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    break
                record = json.loads(line)
                if record.get("_type") == "turn":
                    obs = record["obs"]
                    records[obs["turnNo"]] = obs
    active = {}
    spans = []
    observed_exits = 0
    prev = None
    for turn, obs in sorted(records.items()):
        if prev is not None and turn != prev + 1:
            active.clear()
        loaded = {m["id"]: m for m in obs.get("mice") or [] if m["pocket"]["coins"]}
        visible_exit = bool(obs.get("evacuationCells"))
        observed_exits += visible_exit
        moves = {v["mouseId"]: v for v in obs.get("moves") or []}
        center = [v//2 for v in obs["size"]]
        for mid in active.keys() - loaded.keys():
            span = active.pop(mid)
            move = moves.get(mid, {})
            span["end"] = move.get("reason", "unknown")
            span["dead"] = move.get("alive") is False
            if span["dead"] and move.get("position"):
                span["death_distance"] = round(math.dist(center, move["position"]), 1)
        for mid, m in loaded.items():
            distance = round(math.dist(center, m["position"]), 1)
            if mid not in active:
                active[mid] = dict(id=mid, first=turn, start_distance=distance, nearest=distance,
                                   saw_team_exit=False, end="censored", dead=False)
                spans.append(active[mid])
            s = active[mid]
            s.update(last=turn, nearest=min(s["nearest"], distance), saw_team_exit=s["saw_team_exit"] or visible_exit)
        prev = turn
    return dict(round=number, observed=len(records), last=prev, turns_with_exit=observed_exits, spans=spans)


if __name__ == "__main__":
    rounds = [calculate(n) for n in range(49, 57)]
    atomic_write(Path(__file__).with_name("server_approach.json"), {"rounds": rounds})
    for r in rounds:
        spans = r["spans"]
        print(r["round"], r["observed"], r["last"], len(spans), min((s["nearest"] for s in spans), default=None),r["turns_with_exit"])
    closed = [s for r in rounds for s in r["spans"] if s.get("death_distance") is not None]
    print("death", len(closed), Counter(s["end"] for s in closed), "median distance", statistics.median(s["death_distance"] for s in closed))
