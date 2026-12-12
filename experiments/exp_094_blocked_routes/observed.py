"""Measure server execution of replacement routes in a named round."""
import json
from pathlib import Path
import sys

from experiments.exp_083_wall_evidence.audit import read


def observed(number):
    rows = read(number)
    result = []
    for t, row in sorted(rows.items()):
        following = rows.get(t + 1)
        if not following or following["obs"]["roundId"] != row["obs"]["roundId"]:
            continue
        moves = {v["mouseId"]: v for v in following["obs"].get("moves") or []}
        orders = {v["id"]: v for v in row["cmd"].get("mice") or []}
        for mid, choice in (row.get("navigation_choices") or {}).items():
            if choice["reason"] != "go_after_block":
                continue
            path = orders.get(mid, {}).get("path") or []
            v = moves.get(mid, {})
            k = v.get("steps", 0)
            accepted = row.get("move_http") == 200 and row["move_resp"].get("code") == 0 and not row["move_resp"].get("errors")
            matched = (accepted and v.get("action") == "move" and v.get("requested") == len(path)
                       and 0 < k <= len(path) and v.get("position") == path[k-1])
            result.append(dict(turn=t, id=mid, obstruction=choice["obstruction"], original=choice["original"],
                               sent=path, accepted=accepted, matched=matched, outcome=v))
    return dict(round=number, through=max(rows), cases=result)


if __name__ == "__main__":
    n = int(sys.argv[1])
    summary = observed(n)
    Path(__file__).with_name(f"observed_test{n}.json").write_text(json.dumps(summary, indent=2))
    print(summary["through"], len(summary["cases"]), sum(x["matched"] for x in summary["cases"]))
