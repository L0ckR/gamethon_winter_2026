"""How far apart actual entrances and landings are on each round's observed floor graph."""

import json
import sys
from collections import deque
from math import dist
from pathlib import Path

OUT = Path(__file__).parent


def audit(n):
    rows = {}
    floor = set()
    walls = set()
    for f in sorted(
        (OUT.parent / "live_logs").glob(f"dats-escape-test-{n}_*.jsonl"),
        key=lambda f: f.name[-21:],
    ):
        for line in f.open():
            if not line.endswith("}\n"):
                continue
            r = json.loads(line)
            if r.get("_type") != "turn":
                continue
            o = r["obs"]
            rows[o["turnNo"]] = r
            floor.update(map(tuple, o.get("cells") or []))
            walls.update(map(tuple, o.get("walls") or []))
    floor -= walls
    jumps = []
    for t, r in sorted(rows.items()):
        prior = rows.get(t - 1)
        if (
            not prior
            or prior.get("move_http") != 200
            or prior["move_resp"].get("errors")
        ):
            continue
        cmds = {c["id"]: c.get("path", []) for c in prior["cmd"]["mice"]}
        starts = {m["id"]: m for m in prior["obs"].get("mice") or []}
        for mv in r["obs"].get("moves") or []:
            if mv.get("reason") != "teleport":
                continue
            mid = mv["mouseId"]
            i = mv.get("steps", 0)
            p = cmds.get(mid, [])
            if not 0 < i <= len(p) or mid not in starts:
                continue
            origin = tuple(p[i - 1])
            end = tuple(mv["position"])
            q = deque([(origin, 0)])
            seen = {origin}
            walk = None
            while q:
                pos, cost = q.popleft()
                if pos == end:
                    walk = cost
                    break
                for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                    step = pos[0] + dx, pos[1] + dy
                    if step in floor and step not in seen:
                        seen.add(step)
                        q.append((step, cost + 1))
            center = [v // 2 for v in r["obs"]["size"]]
            jumps.append(
                {
                    "round": n,
                    "turn": t - 1,
                    "entrance": origin,
                    "landing": end,
                    "direct": round(dist(origin, end), 2),
                    "known_walk": walk,
                    "inward": round(dist(origin, center) - dist(end, center), 2),
                    "coins": starts[mid]["pocket"]["coins"],
                }
            )
    return jumps


if __name__ == "__main__":
    rows = [r for n in map(int, sys.argv[1:]) for r in audit(n)]
    (OUT / "observed_jumps.json").write_text(json.dumps(rows, indent=2))
    print(
        len(rows),
        sum(r["known_walk"] is not None for r in rows),
        sum((r["known_walk"] or 0) >= 24 for r in rows),
    )
    print(
        sorted(
            (r for r in rows if r["known_walk"] and r["inward"] > 0),
            key=lambda r: -r["known_walk"],
        )[:3]
    )
