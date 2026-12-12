"""Join server bag drops to fatal events and the version that submitted the turn."""
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import re

from experiments.stats_scraper import ROOT, atomic_write

OUT = Path(__file__).resolve().parent
DROP = re.compile(r"mouse (\S+) died at \[(\d+) (\d+)\](?:, dropped a bag: (.*))?$")
COINS = re.compile(r"\b(\d+) coins?\b")


def report(number, version):
    prefix = f"dats-escape-test-{number}_"
    rows = {}
    events = defaultdict(set)
    for path in sorted((ROOT/"experiments/live_logs").glob(prefix+"*.jsonl"),key=lambda p:p.name[-21:]):
        exp = path.name[len(prefix):].rsplit("_",2)[0]
        with path.open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    break
                row = json.loads(line)
                if row.get("_type") == "turn":
                    rows[row["obs"]["turnNo"]] = exp,row
                logs = row.get("logs")
                if not isinstance(logs, list):
                    continue
                for event in logs:
                    message = event["message"]
                    if message.startswith("mouse "):
                        events[message.split()[1]].add((event["time"],message))
    versions = {t for t,(exp,_) in rows.items() if exp==version}
    if not versions:
        return None
    facts = []
    for mid, group in events.items():
        timeline = [(datetime.fromisoformat(iso).timestamp(),message) for iso,message in sorted(group)]
        for ts,message in timeline:
            match = DROP.fullmatch(message)
            coins = COINS.search(match[4] or "") if match else None
            if not coins:
                continue
            causes = set()
            for when, other in timeline:
                if abs(when-ts) > 0.25:
                    continue
                if "was crushed by a rolling ball" in other:
                    causes.add("ball")
                elif "fell into a hatch" in other and "and died" in other:
                    causes.add("hatch")
                elif "was hit" in other and "(HP 0)" in other:
                    causes.add("combat")
            cell=[int(match[2]),int(match[3])]
            attribution=[]
            for t in versions:
                if t+1 not in rows:
                    continue
                row=rows[t][1]; nxt=rows[t+1][1]
                if not row["ts"]-0.5 <= ts <= nxt["ts"]+0.5:
                    continue
                results=nxt["obs"].get("moves") or []
                if any(v["mouseId"]==mid and v.get("alive") is False and v.get("position")==cell for v in results):
                    attribution.append(t)
            cause=next(iter(causes)) if len(causes)==1 else "unknown"
            if len(attribution)==1:
                facts.append(dict(turn=attribution[0],mouse=mid,cell=cell,coins=int(coins[1]),cause=cause))
    accepted=Counter()
    matched={(e["turn"],e["mouse"]) for e in facts}
    unclassified=[]
    for t in sorted(versions):
        row=rows[t][1]
        if t+1 in rows:
            cargo={m["id"]:m["pocket"]["coins"] for m in row["obs"].get("mice") or []}
            for move in rows[t+1][1]["obs"].get("moves") or []:
                mid=move["mouseId"]
                if (cargo.get(mid) and move.get("alive") is False
                        and move.get("reason")!="recalled" and (t,mid) not in matched):
                    unclassified.append(dict(turn=t,mouse=mid,cell=move.get("position"),
                                             coins_before=cargo[mid],arena_reason=move.get("reason")))
        if row.get("move_http")==200 and row["move_resp"].get("code")==0 and not row["move_resp"].get("errors"):
            for m in row["obs"].get("mice") or []:
                if m["pocket"]["coins"]:
                    accepted["loaded_mouse_turns"]+=1
    totals=defaultdict(Counter)
    for event in facts:
        c=totals[event["cause"]]; c["carrier_deaths"]+=1; c["coins_dropped"]+=event["coins"]
    official=None
    with (ROOT/"experiments/standings_history.jsonl").open() as stream:
        for line in stream:
            if prefix[:-1] in line[:100] and line.endswith("\n"):
                row=json.loads(line)
                if row.get("realm")==prefix[:-1] and row.get("final") and row.get("our_result"):
                    official=dict(fetched_at=row["fetched_at"],team=row["our_result"])
    return dict(round=number,version=version,other_versions=sorted({exp for exp,_ in rows.values() if exp!=version}),first=min(versions),last=max(versions),observed_turns=len(versions),
                exposure=accepted,confirmed_drops=totals,unmatched_carrier_losses=unclassified,events=sorted(facts,key=lambda v:v["turn"]),official=official)


if __name__=="__main__":
    configs={57:"exp_095_teammate_solo",58:OUT.name,59:OUT.name}
    for number in configs:
        data=report(number,configs[number])
        if data:
            atomic_write(OUT/f"scorecard_test{number}.json",data)
            print(number,data["last"],data["exposure"],dict(data["confirmed_drops"]))
