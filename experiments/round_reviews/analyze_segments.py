"""Deduplicate server turns and attribute outcomes to the preceding command."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def analyze(round_name, d):
    d.mkdir(parents=True, exist_ok=True)
    rows = {}
    for p in sorted(Path("experiments/live_logs").glob(round_name + "_*.jsonl")):
        for line in p.open():
            row = json.loads(line)
            if row.get("_type") == "turn":
                t = row["obs"]["turnNo"]
                rows[t] = (p.name.removeprefix(round_name + "_").rsplit("_", 2)[0], row)
    segments = defaultdict(Counter)
    ranges = defaultdict(list)
    known = set()
    prev = None
    radius = {}
    for t, (v, row) in sorted(rows.items()):
        o = row["obs"]
        cmd = row["cmd"]
        s = segments[v]
        ranges[v].append(t)
        for trap in o.get("traps") or []:
            if trap.get("type") == "hatch":
                known.add(tuple(trap["position"]))
        orders = {m["id"]: m for m in cmd.get("mice", [])}
        s["recall_commands"] += bool(cmd.get("recall"))
        s["hatch_path_steps"] += sum(
            tuple(q) in known for m in orders.values() for q in m.get("path", [])
        )
        for m in o.get("mice", []):
            pos = tuple(m["position"])
            mid = m["id"]
            size = o.get("size")
            if size:
                r = math.dist(pos, [n // 2 for n in size])
                radius[v] = min(radius.get(v, 1e9), r)
            elig = m["hp"] <= 50 and m.get("pocket", {}).get("cheese", 0) > 0
            s["low_hp_cheese_mouse_turns"] += elig
            s["heal_orders"] += bool(orders.get(mid, {}).get("heal"))
            s["healed_when_low_and_stocked"] += elig and bool(
                orders.get(mid, {}).get("heal")
            )
            s["one_mouse_one_coin_turns"] += (
                len(o["mice"]) == 1 and m.get("pocket", {}).get("coins", 0) == 1
            )
        if prev and prev[0] == t - 1:
            lastv, old = prev[1]
            ss = segments[lastv]
            earlier = {m["id"]: m for m in old["obs"].get("mice", [])}
            for move in o.get("moves", []):
                if move.get("reason") == "trap":
                    ss["trap_move_outcomes"] += 1
                if move.get("alive") is False and move.get("reason") not in (
                    "recalled",
                    "evacuated",
                    "evacuation",
                ):
                    ss["reported_dead_moves"] += 1
                    ss["dead_reason_" + str(move.get("reason"))] += 1
                    mid = move["mouseId"]
                    oldmouse = earlier.get(mid)
                    if oldmouse and oldmouse.get("pocket", {}).get("coins", 0):
                        ss["carrier_dead_moves"] += 1
        prev = t, (v, row)
    out = {
        v: dict(
            s,
            turns=len(ranges[v]),
            first=min(ranges[v]),
            last=max(ranges[v]),
            min_radius=round(radius[v], 1) if v in radius else None,
        )
        for v, s in segments.items()
    }
    (d / "segments.json").write_text(json.dumps(out, indent=2))
    print(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("round_name")
    p.add_argument("output", type=Path)
    args = p.parse_args()
    analyze(args.round_name, args.output)
