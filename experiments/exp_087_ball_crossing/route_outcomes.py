"""Attribute a server move to the logged planning decision made one observation earlier."""

from collections import Counter, defaultdict
import json
from math import dist
import sys
from experiments.exp_083_wall_evidence.audit import read


def review(n):
    rows = read(n)
    totals = defaultdict(Counter)
    for t, r in sorted(rows.items()):
        if t + 1 not in rows or not r.get("navigation_choices"):
            continue
        reply = r.get("move_resp") or {}
        if r.get("move_http") != 200 or reply.get("code") != 0 or reply.get("errors"):
            continue
        o = r["obs"]
        mice = {m["id"]: m for m in o.get("mice") or []}
        moves = {v["mouseId"]: v for v in rows[t + 1]["obs"].get("moves") or []}
        cmds = {v["id"]: v for v in r["cmd"].get("mice") or []}
        center = [k // 2 for k in o["size"]]
        for mid, plan in r["navigation_choices"].items():
            m = mice[mid]
            mv = moves.get(mid, {})
            cmd = cmds.get(mid, {})
            k = plan["reason"]
            for scope in ["all", "carriers"] if m["pocket"]["coins"] else ["all"]:
                c = totals[scope + "." + k]
                c["decisions"] += 1
                if not cmd.get("path"):
                    c["no_path_sent"] += 1
                    continue
                if mv.get("action") != "move":
                    continue
                c["moves"] += 1
                c["steps"] += mv["steps"]
                if mv.get("reason") in ("wall", "collision", "trap"):
                    c[mv["reason"]] += 1
                if mv.get("reason") != "teleport" and mv.get("position"):
                    c["inward_distance"] += dist(m["position"], center) - dist(
                        mv["position"], center
                    )
    return {k: {x: round(v, 1) for x, v in c.items()} for k, c in totals.items()}


if __name__ == "__main__":
    print(json.dumps(review(int(sys.argv[1])), indent=2))
