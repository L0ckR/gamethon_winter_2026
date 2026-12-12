"""Audit first entries and confirmed deaths using public server observations and team event logs."""

from collections import Counter
import json
from math import dist
from pathlib import Path
import re
import sys

from experiments.exp_083_wall_evidence.audit import read

OUT = Path(__file__).parent
HATCH = re.compile(r"(?:hatch trap|hatch) at \[(\d+) (\d+)\]")


def observed_hatches(n):
    cells = set()
    for path in (OUT.parent / "live_logs").glob(f"dats-escape-test-{n}_*.jsonl"):
        with path.open() as stream:
            for line in stream:
                if 'logs"' not in line[:55] or not line.endswith("}\n"):
                    continue
                for event in json.loads(line).get("logs") or []:
                    m = HATCH.search(event["message"])
                    if m:
                        cells.add(tuple(map(int, m.groups())))
    return cells


def audit(n):
    rows = read(n)
    hatches = observed_hatches(n)
    bags, visited = set(), set()
    entries = {"bag": Counter(), "other": Counter()}
    deaths, examples = Counter(), []
    for t, row in sorted(rows.items()):
        obs = row["obs"]
        bags.update(tuple(b["position"]) for b in obs.get("bags") or [])
        reply = row.get("move_resp") or {}
        if (
            row.get("move_http") != 200
            or reply.get("code") != 0
            or reply.get("errors")
            or t + 1 not in rows
        ):
            continue
        cmds = {c["id"]: c for c in row["cmd"].get("mice") or []}
        mice = {m["id"]: m for m in obs.get("mice") or []}
        new_steps = set()
        for mv in rows[t + 1]["obs"].get("moves") or []:
            mid = mv["mouseId"]
            mouse = mice.get(mid)
            cmd = cmds.get(mid, {})
            path = cmd.get("path") or []
            if (
                not mouse
                or cmd.get("target")
                or mv["action"] != "move"
                or not 0 <= mv["steps"] <= len(path)
            ):
                continue
            new_steps.update(map(tuple, path[: mv["steps"]]))
            if mv.get("alive") is False and mv.get("reason") == "trap":
                deaths["all"] += 1
                pos = tuple(mv["position"])
                if pos in bags:
                    deaths["on_previously_seen_bag"] += 1
                    deaths["carrying_coins"] += bool(mouse["pocket"]["coins"])
                    deaths["bag_was_destination"] += (
                        list(pos) == path[-1] if path else False
                    )
                    examples.append(
                        dict(
                            turn=t,
                            mouse=mid,
                            cell=pos,
                            hp=mouse["hp"],
                            coins=mouse["pocket"]["coins"],
                            target=path[-1] if path else None,
                        )
                    )
        for pos in new_steps - visited:
            if dist(pos, (411, 411)) <= 380 and obs["size"] == [823, 823]:
                c = entries["bag" if pos in bags else "other"]
                c["entries"] += 1
                c["confirmed_hatch_sites"] += pos in hatches
        visited.update(new_steps)
    return dict(
        through=max(rows), first_entries=entries, trap_deaths=deaths, examples=examples
    )


if __name__ == "__main__":
    print(json.dumps({n: audit(int(n)) for n in sys.argv[1:]}, indent=2))
