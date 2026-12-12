"""Match actual post-hit movement, team event location and visible ball axes."""

import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import sys
from experiments.exp_083_wall_evidence.audit import read

OUT = Path(__file__).parent
HIT = re.compile(r"mouse (\S+) hit by rolling ball at \[(\d+) (\d+)\]")


def audit(n):
    events = defaultdict(set)
    for f in (OUT.parent / "live_logs").glob(f"dats-escape-test-{n}_*"):
        for l in f.open():
            if 'logs"' not in l[:50] or not l.endswith("}\n"):
                continue
            for event in json.loads(l).get("logs") or []:
                m = HIT.search(event["message"])
                if m:
                    events[m[1]].add(
                        (
                            datetime.fromisoformat(
                                event["time"].replace("Z", "+00:00")
                            ).timestamp(),
                            (int(m[2]), int(m[3])),
                        )
                    )
    rows = read(n)
    counts = Counter()
    examples = []
    for t, b in rows.items():
        a = rows.get(t - 1)
        if (
            not a
            or a.get("move_http") != 200
            or a["move_resp"].get("code") != 0
            or a["move_resp"].get("errors")
        ):
            continue
        obs = b["obs"]
        prior = {m["id"]: m for m in a["obs"].get("mice") or []}
        moves = {v["mouseId"]: v for v in obs.get("moves") or []}
        cmds = {v["id"]: v for v in a["cmd"].get("mice") or []}
        for m in obs.get("mice") or []:
            mid = m["id"]
            mv = moves.get(mid, {})
            if (
                mid not in prior
                or prior[mid]["hp"] - m["hp"] != 75
                or mv.get("action") != "move"
            ):
                continue
            path = (cmds.get(mid, {}).get("path") or [])[: mv["steps"]]
            if not path or path[-1] != m["position"]:
                continue
            possible_events = [
                p
                for stamp, p in events[mid]
                if a["ts"] - 0.4 < stamp < b["ts"] + 0.4 and list(p) in path
            ]
            if len(possible_events) != 1:
                continue
            actual = possible_events[0]
            guesses = set()
            for ball in obs.get("traps") or []:
                if ball.get("type") != "ball":
                    continue
                horizontal = ball["facing"] in ("left", "right")
                x, y = ball["position"]
                for px, py in path:
                    if (horizontal and y == py and abs(x - px) <= 6) or (
                        not horizontal and x == px and abs(y - py) <= 6
                    ):
                        guesses.add((px, py))
            counts["identified_hits"] += 1
            if len(guesses) == 1:
                counts["single_guess"] += 1
                counts["single_correct"] += actual in guesses
            if guesses:
                counts["any_guess"] += 1
                counts["includes_actual"] += actual in guesses
            if guesses and actual in guesses and list(actual) != path[-1]:
                counts["midpath_covered"] += 1
                examples.append(
                    dict(
                        turn=t,
                        mouse=mid,
                        actual=actual,
                        end=path[-1],
                        candidates=sorted(guesses),
                    )
                )
    return dict(counts=counts, examples=examples)


if __name__ == "__main__":
    print(json.dumps({n: audit(int(n)) for n in sys.argv[1:]}, indent=2))
