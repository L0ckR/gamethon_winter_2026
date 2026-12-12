"""Audit predictions against accepted moves and their next server observation."""

from collections import Counter
import json
from pathlib import Path
import sys

OUT = Path(__file__).parent


def read(n):
    rows = {}
    for path in sorted(
        (OUT.parent / "live_logs").glob(f"dats-escape-test-{n}_*.jsonl"),
        key=lambda p: p.name[-21:],
    ):
        with path.open() as stream:
            for line in stream:
                if line.endswith("}\n"):
                    r = json.loads(line)
                    if r.get("_type") == "turn":
                        rows[r["obs"]["turnNo"]] = r
    return rows


def audit(n):
    rows = read(n)
    floor = set()
    walls = set()
    counts = Counter()
    examples = []
    for t, r in sorted(rows.items()):
        o = r["obs"]
        floor.update(map(tuple, o.get("cells") or []))
        walls.update(map(tuple, o.get("walls") or []))
        if (
            t + 1 not in rows
            or r.get("move_http") != 200
            or r["move_resp"].get("errors")
        ):
            continue
        commands = {c["id"]: c for c in r["cmd"]["mice"]}
        owned = {m["id"]: m for m in o.get("mice") or []}
        for mv in rows[t + 1]["obs"].get("moves") or []:
            mid = mv["mouseId"]
            cmd = commands.get(mid, {})
            p = cmd.get("path", [])
            k = mv.get("steps", 0)
            mouse = owned.get(mid)
            if not mouse or mv.get("action") != "move" or not p or not 0 <= k <= len(p):
                continue
            for i, (x, y) in enumerate(p[: k + (mv.get("reason") == "wall")]):
                hit = i == k
                if (x, y) in floor or (x, y) in walls:
                    kind = "known_wall" if (x, y) in walls else "known_floor"
                else:
                    bx = x if x % 2 else x - 1
                    by = y if y % 2 else y - 1
                    mates = {(bx, by), (bx + 1, by), (bx, by + 1), (bx + 1, by + 1)} - {
                        (x, y)
                    }
                    if mates & walls and not mates & floor:
                        kind = "wall_sibling"
                    elif mates & floor and not mates & walls:
                        kind = "floor_sibling"
                    elif x % 4 in (1, 2) and y % 4 in (1, 2):
                        kind = "corner_no_evidence"
                    else:
                        kind = "other_unknown"
                counts[kind, str(hit)] += 1
                if n == 53 and 438 <= t <= 446 and hit and mouse["pocket"]["coins"]:
                    examples.append(
                        dict(
                            t=t,
                            mid=mid,
                            pos=mouse["position"],
                            coins=mouse["pocket"]["coins"],
                            steps=k,
                            requested=len(p),
                            rejected_cell=[x, y],
                            kind=kind,
                        )
                    )
    return dict(
        round=n,
        through=max(rows),
        by_kind={
            k: {"blocked": counts[k, "True"], "entered": counts[k, "False"]}
            for k in sorted({v[0] for v in counts})
        },
        examples=examples,
    )


if __name__ == "__main__":
    reports = [audit(n) for n in map(int, sys.argv[1:])]
    (OUT / "observed_moves.json").write_text(json.dumps(reports, indent=2))
    print([(r["round"], r["by_kind"]) for r in reports])
    print(reports[-1]["examples"])
