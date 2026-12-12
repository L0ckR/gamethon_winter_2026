"""Bound the time from round start to the first positive delivery visible in top-five snapshots."""
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path

OUT = Path(__file__).parent
def parse(s):
    return datetime.fromisoformat(s.replace("Z","+00:00"))

def measure():
    rounds=defaultdict(list)
    with (OUT.parent/"standings_history.jsonl").open() as stream:
        for line in stream:
            report=json.loads(line)
            number=int(report['realm'].rsplit('-',1)[1])
            if number < 49:
                continue
            age=(parse(report['fetched_at'])-parse(report['startedAt'])).total_seconds()
            if 0<=age<=1350:
                rounds[number].append((round(age/1.5),max((p['counters'].get('coinsEvacuated',0) for p in report['top5']),default=0)))
    result={}
    for number,samples in rounds.items():
        samples.sort()
        first=next((turn for turn,coins in samples if coins>0),None)
        result[number]=dict(first_sample=samples[0][0], first_positive=first,
                            previous_sample=max((turn for turn,coins in samples if first is not None and turn<first),default=None))
    return result

if __name__=="__main__":
    data=measure()
    (OUT/'official_arrivals.json').write_text(json.dumps(data,indent=2))
    print(data)
