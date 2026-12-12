"""Measure responses after accepted movement clipped by an occupied enemy endpoint."""
from collections import Counter
import json
from pathlib import Path
from experiments.stats_scraper import ROOT, atomic_write

OUT = Path(__file__).resolve().parent


def accepted(row):
    reply = row.get("move_resp") or {}
    return row.get("move_http") == 200 and reply.get("code") == 0 and not reply.get("errors")


def read_round(number):
    by_turn = {}
    prefix = f"dats-escape-test-{number}_"
    for path in sorted((ROOT / "experiments/live_logs").glob(prefix + "*.jsonl"), key=lambda p:p.name[-21:]):
        version = path.name[len(prefix):].rsplit("_",2)[0]
        with path.open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    break
                row = json.loads(line)
                if row.get("_type") == "turn":
                    by_turn[row["obs"]["turnNo"]] = version, row
    return by_turn


def report(number):
    rows = read_round(number)
    counts, examples = {}, {}
    for t, (version, row) in sorted(rows.items()):
        if not accepted(row) or t+1 not in rows or rows[t+1][0] != version:
            continue
        nxt = rows[t+1][1]
        enemies = {tuple(e["position"]):e["id"] for e in nxt["obs"].get("enemy") or []}
        mice = {m["id"] for m in nxt["obs"].get("mice") or []}
        orders = {a["id"]:a for a in row["cmd"].get("mice") or []}
        responses = {a["id"]:a for a in nxt["cmd"].get("mice") or []}
        for v in nxt["obs"].get("moves") or []:
            mid = v["mouseId"]
            action = orders.get(mid,{})
            path = action.get("path") or []
            steps = v["steps"]
            if (v["action"] != "move" or v.get("reason") != "collision" or mid not in mice or action.get("target")
                or not 0 <= steps < len(path) or v["requested"] != len(path)
                or steps and v["position"] != path[steps-1]):
                continue
            cell = tuple(path[-1])
            if cell not in enemies or tuple(path[steps]) != cell:
                continue
            counts.setdefault(version, Counter())["eligible"] += 1
            reply = responses.get(mid,{})
            end = (reply.get("path") or [None])[-1]
            if not accepted(nxt):
                kind = "unconfirmed"
            elif reply.get("target") == enemies[cell]:
                kind = "attack_blocker"
            elif not reply.get("target") and end == list(cell):
                kind = "retry_same_cell"
            elif end is not None:
                kind = "other_destination"
            else:
                kind = "stay"
            counts[version][kind] += 1
            outcome = None
            if t+2 in rows:
                outcome = next((v for v in rows[t+2][1]["obs"].get("moves") or [] if v["mouseId"]==mid),None)
            if accepted(nxt) and outcome and outcome["position"] != v["position"]:
                counts[version]["changed_position"] += 1
            sample = examples.setdefault(version,[])
            if len(sample)<6:
                sample.append(dict(t=t,mouse=mid,cell=cell,kind=kind,reply=reply,result=outcome))
    return dict(round=number,through=max(rows,default=None),counts=counts,examples=examples)


if __name__ == "__main__":
    result=report(58)
    atomic_write(OUT/"collision_test58.json",result)
    print(result["through"],result["counts"])
