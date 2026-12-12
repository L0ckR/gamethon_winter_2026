"""Measure server teleport displacement and known walking alternatives before landing."""
from collections import Counter, defaultdict, deque
from datetime import datetime
import json
import math
from pathlib import Path
import re
from statistics import median

from experiments.stats_scraper import ROOT, atomic_write

OUT = Path(__file__).resolve().parent
PORTAL = re.compile(r"mouse (\S+) teleported \[(\d+) (\d+)\] -> \[(\d+) (\d+)\]")


def distance(src, dst, floor):
    if dst not in floor or src not in floor:
        return None
    q=deque([(src,0)])
    seen={src}
    while q:
        cell,n=q.popleft()
        if cell==dst:
            return n
        x,y=cell
        for p in ((x+1,y),(x-1,y),(x,y+1),(x,y-1)):
            if p in floor and p not in seen:
                q.append((p,n+1))
                seen.add(p)
    return None


def analyze(n):
    rows={}
    messages=defaultdict(set)
    for path in sorted((ROOT/"experiments/live_logs").glob(f"dats-escape-test-{n}_*.jsonl"),key=lambda p:p.name[-21:]):
        with path.open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    break
                row=json.loads(line)
                if row.get("_type")=="turn":
                    rows[row["obs"]["turnNo"]]=row
                for item in row.get("logs") or []:
                    m=PORTAL.fullmatch(item["message"])
                    if m:
                        messages[m[1]].add((datetime.fromisoformat(item["time"]).timestamp(),
                                            (int(m[2]),int(m[3])),(int(m[4]),int(m[5]))))
    floor=set()
    out=[]
    for t,row in sorted(rows.items()):
        obs=row["obs"]
        floor.update(map(tuple,obs.get("cells") or []))
        if t+1 not in rows:
            continue
        nxt=rows[t+1]
        mice={m["id"]:m for m in obs.get("mice") or []}
        center=[x//2 for x in obs["size"]]
        for move in nxt["obs"].get("moves") or []:
            mid=move["mouseId"]
            if mid not in mice or move.get("reason")!="teleport":
                continue
            dst=tuple(move["position"])
            origins={src for ts,src,end in messages[mid] if end==dst and row["ts"]-.5<=ts<=nxt["ts"]+.5}
            if len(origins)!=1:
                continue
            src=origins.pop()
            out.append(dict(round=n,turn=t,mouse=mid,coins=mice[mid]["pocket"]["coins"],entrance=src,
                            landing=dst,radial_gain=round(math.dist(center,src)-math.dist(center,dst),2),
                            known_walk=distance(src,dst,floor),landing_seen=dst in floor))
    return out


if __name__=="__main__":
    events=[e for n in range(49,58) for e in analyze(n)]
    atomic_write(OUT/"portal_outcomes.json",{"events":events})
    for subset in (events,[e for e in events if e["coins"]]):
        walks=[e["known_walk"] for e in subset if e["known_walk"] is not None]
        print(len(subset),sum(e["radial_gain"]>0 for e in subset),round(median(e["radial_gain"] for e in subset),2),
              len(walks),median(walks),sum(d>8 for d in walks),sum(d>20 for d in walks),sum(not e["landing_seen"] for e in subset))
