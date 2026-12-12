"""Measure repeat trap deaths and consecutive carrier idles in actual arena observations."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

from experiments.exp_083_wall_evidence.audit import read


def summarize(round_number):
    rows = read(round_number)
    recent = defaultdict(list)
    idle = {}
    counts = Counter()
    cases = []
    for turn, row in sorted(rows.items()):
        prior = rows.get(turn - 1)
        if prior is None:
            recent.clear()
            idle.clear()
            continue
        reply = prior.get("move_resp") or {}
        if prior.get("move_http") != 200 or reply.get("errors"):
            idle.clear()
            continue
        previous = {m["id"]: m for m in prior["obs"].get("mice") or []}
        current = {m["id"]: m for m in row["obs"].get("mice") or []}
        commands = {c["id"]: c for c in prior["cmd"].get("mice") or []}
        # A skipped empty POST also counts as idle when a living carrier receives no order.
        if reply.get("code") == 0 or reply.get("skipped"):
            for mid, mouse in previous.items():
                if (
                    mid not in current
                    or mouse["position"] != current[mid]["position"]
                    or not mouse["pocket"]["coins"]
                    or mid in commands
                    or prior["cmd"].get("recall")
                ):
                    idle.pop(mid, None)
                    continue
                idle[mid] = idle.get(mid, 0) + 1
                counts["max_carrier_idle"] = max(counts["max_carrier_idle"], idle[mid])
        if reply.get("code") != 0:
            continue
        for mv in row["obs"].get("moves") or []:
            mid = mv["mouseId"]
            mouse = previous.get(mid)
            if not mouse:
                continue
            live = current.get(mid)
            history = [(t, path) for t, path in recent[mid] if turn - t <= 12]
            if not live:
                if (
                    mv.get("alive") is False
                    and mv.get("reason") == "trap"
                    and mouse["pocket"]["coins"]
                ):
                    counts["loaded_trap_deaths"] += 1
                    pos = tuple(mv["position"])
                    seen = next(
                        (t for t, path in reversed(history) if pos in path), None
                    )
                    if seen is not None:
                        counts["loaded_repeated_hit_path_deaths"] += 1
                        cases.append(
                            dict(
                                turn=turn,
                                prior_hit_observed=seen,
                                mouse=mid,
                                position=pos,
                                coins=mouse["pocket"]["coins"],
                            )
                        )
                recent.pop(mid, None)
                continue
            path = commands.get(mid, {}).get("path") or []
            steps = mv.get("steps", 0)
            if (
                mv["action"] == "move"
                and mv.get("reason") != "teleport"
                and mouse["hp"] - live["hp"] == 75
                and 0 < steps <= len(path)
                and path[steps - 1] == live["position"]
            ):
                history.append((turn, set(map(tuple, path[:steps]))))
                counts["hit_paths_observed"] += 1
            recent[mid] = history
    return {"last": max(rows, default=None), "counts": counts, "cases": cases}


if __name__ == "__main__":
    result = {n: summarize(int(n)) for n in sys.argv[1:]}
    print(json.dumps(result, indent=2))
