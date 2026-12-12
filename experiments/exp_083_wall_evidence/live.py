"""Public server commands, consecutive observations and outcomes by deployed version."""

import json
from collections import Counter
from pathlib import Path
import math
import sys
import statistics

from experiments.exp_083_wall_evidence.audit import OUT


def summarize(n):
    rows = {}
    for p in sorted(
        (OUT.parent / "live_logs").glob(f"dats-escape-test-{n}_*.jsonl"),
        key=lambda p: p.name[-21:],
    ):
        exp = p.name.split(f"dats-escape-test-{n}_", 1)[1].rsplit("_", 2)[0]
        with p.open() as stream:
            for line in stream:
                if not line.endswith("}\n"):
                    continue
                r = json.loads(line)
                if r.get("_type") == "turn":
                    rows[r["obs"]["turnNo"]] = (exp, r)
    stats = {}
    floor = set()
    walls = set()
    for t, (exp, r) in sorted(rows.items()):
        s = stats.setdefault(
            exp,
            dict(
                first=t,
                last=t,
                accepted_turns=0,
                move_errors=0,
                skipped_turns=Counter(),
                unmatched_moves=Counter(),
                missing_next_observation=0,
                think_ms=[],
                recalls=[],
                mice=Counter(),
                loaded=Counter(),
                nearest_loaded=None,
                first_accepted=None,
            ),
        )
        o = r["obs"]
        s["last"] = t
        s["think_ms"].append(r["think_ms"])
        floor.update(map(tuple, o.get("cells") or []))
        walls.update(map(tuple, o.get("walls") or []))
        mice = {m["id"]: m for m in o.get("mice") or []}
        center = [v // 2 for v in o["size"]]
        for m in mice.values():
            if m["pocket"]["coins"]:
                d = round(math.dist(m["position"], center), 1)
                if s["nearest_loaded"] is None or d < s["nearest_loaded"]["distance"]:
                    s["nearest_loaded"] = dict(
                        turn=t,
                        distance=d,
                        coins=m["pocket"]["coins"],
                        hp=m["hp"],
                        position=m["position"],
                    )
        response = r.get("move_resp") or {}
        if response.get("skipped"):
            s["skipped_turns"][response["skipped"]] += 1
            continue
        if r.get("move_http") != 200 or response.get("errors") or response.get("code") != 0:
            s["move_errors"] += 1
            continue
        if r["cmd"].get("mice") and s["first_accepted"] is None:
            s["first_accepted"] = t
        s["accepted_turns"] += 1
        if r["cmd"].get("recall"):
            s["recalls"].append(
                dict(turn=t, coins=sum(m["pocket"]["coins"] for m in mice.values()))
            )
        if t + 1 not in rows:
            s["missing_next_observation"] += 1
            continue
        nxt = rows[t + 1][1]["obs"]
        cmds = {c["id"]: c for c in r["cmd"].get("mice") or []}
        outcomes = {v["mouseId"]: v for v in nxt.get("moves") or []}
        for mid, order in cmds.items():
            if order.get("path") and not order.get("target") and outcomes.get(mid, {}).get("action") != "move":
                s["unmatched_moves"]["missing_move_result"] += 1
        for mv in outcomes.values():
            mid = mv["mouseId"]
            cmd = cmds.get(mid, {})
            m = mice.get(mid)
            if (
                not m
                or mv.get("action") != "move"
                or not cmd.get("path")
                or cmd.get("target")
            ):
                continue
            k = mv.get("steps", 0)
            p = cmd["path"]
            if mv.get("requested") != len(p) or not 0 <= k <= len(p):
                s["unmatched_moves"]["length_mismatch"] += 1
                continue
            if mv.get("reason") == "teleport":
                s["unmatched_moves"]["teleported"] += 1
                continue
            expected = p[k-1] if k else m["position"]
            if mv.get("position") != expected:
                s["unmatched_moves"]["position_mismatch"] += 1
                continue
            blocked = mv.get("reason") == "wall"
            known_bad = False
            if blocked and k < len(p):
                x, y = p[k]
                bx = x if x % 2 else x - 1
                by = y if y % 2 else y - 1
                block = {(bx, by), (bx + 1, by), (bx, by + 1), (bx + 1, by + 1)}
                known_bad = bool(
                    (x, y) not in walls
                    and (x, y) not in floor
                    and block & walls
                    and not block & floor
                )
            for out in (
                [s["mice"], s["loaded"]] if m["pocket"]["coins"] else [s["mice"]]
            ):
                out.update(
                    moves=1,
                    requested=len(p),
                    steps=k,
                    walls=int(blocked),
                    spawn_blocks=int(mv.get("reason") == "spawn"),
                    fatal_traps=int(mv.get("reason") == "trap" and mv.get("alive") is False),
                    predicted_wall_hits=int(known_bad),
                    collisions=int(mv.get("reason") == "collision"),
                )
    for s in stats.values():
        times = sorted(s.pop("think_ms"))
        s.update(
            p50_ms=statistics.median(times),
            p95_ms=times[math.ceil(0.95 * len(times)) - 1],
        )
    return stats


if __name__ == "__main__":
    n = int(sys.argv[1])
    out = summarize(n)
    (OUT / f"comparisons_test{n}.json").write_text(json.dumps(out, indent=2))
    for k, s in out.items():
        print(
            k,
            s["first"],
            s["last"],
            s["first_accepted"],
            s["mice"],
            s["loaded"],
            s["nearest_loaded"],
        )
