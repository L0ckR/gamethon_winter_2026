"""Summarize consecutive server observations of each loaded mouse during the Go trial."""
from collections import Counter
import json
import math
from pathlib import Path
import sys

from experiments.stats_scraper import ROOT, atomic_write

OUT = Path(__file__).parent


def report(number):
    rows = {}
    for path in sorted((ROOT / "experiments/live_logs").glob(f"dats-escape-test-{number}_{OUT.name}_*.jsonl")):
        with path.open() as stream:
            for line in stream:
                if line.endswith("}\n"):
                    row = json.loads(line)
                    if row.get("_type") == "turn":
                        rows[row["obs"]["turnNo"]] = row
    active = {}
    spans = []
    first_exit = None
    prior = None
    for t, row in sorted(rows.items()):
        obs = row["obs"]
        mice = {m["id"]: m for m in obs.get("mice") or []}
        moves = {v["mouseId"]: v for v in obs.get("moves") or []}
        if obs.get("evacuationCells") and first_exit is None:
            first_exit = t
        for mid in list(active):
            if t != prior + 1 or mid not in mice or not mice[mid]["pocket"]["coins"]:
                span = active.pop(mid)
                span["end_event"] = (moves.get(mid) or {"reason": "unobserved"}) if t == prior+1 else {"reason": "observation_gap"}
        center = tuple(v//2 for v in obs["size"])
        for mid, mouse in mice.items():
            coins = mouse["pocket"]["coins"]
            if not coins:
                continue
            distance = round(math.dist(mouse["position"], center), 1)
            if mid not in active:
                active[mid] = dict(id=mid, first=t, nearest=distance, peak=coins, start_distance=distance, outcomes=Counter())
                spans.append(active[mid])
            s = active[mid]
            s.update(last=t, nearest=min(distance, s["nearest"]), peak=max(coins,s["peak"]),
                     end_distance=distance, last_hp=mouse["hp"], last_coins=coins)
            if t == s["first"] or prior is None:
                continue
            prev = rows[prior]
            action = next((a for a in prev["cmd"].get("mice") or [] if a["id"] == mid), {})
            move = moves.get(mid, {})
            if prev.get("move_http") == 200 and prev["move_resp"].get("code") == 0 and not prev["move_resp"].get("errors"):
                path = action.get("path") or []
                steps = move.get("steps",0)
                if move.get("action") == "move" and move.get("requested") == len(path) and 0 < steps <= len(path) and path[steps-1] == move["position"]:
                    s["outcomes"]["confirmed_steps"] += steps
                if action.get("heal") and move.get("action") == "heal":
                    s["outcomes"]["heal_actions"] += 1
        prior = t
    return dict(round=number, through=max(rows,default=None), first_visible_exit=first_exit, spans=spans)


if __name__ == "__main__":
    n = int(sys.argv[1])
    summary = report(n)
    atomic_write(OUT / f"carriers_test{n}.json", summary)
    print(summary)
