"""Measure pre-command information at server-confirmed ball strikes."""
import json
import re
from datetime import datetime
from pathlib import Path
from agents.archetypes import create_agent
from experiments.exp_059_evac_scout.evaluate import VARIANTS

OUT = Path(__file__).parent
HIT = re.compile(r'mouse ([\w-]+).*?(?:was crushed by a rolling ball|(?:was )?hit by (?:a )?rolling ball|cap shattered absorbing (?:rolling )?ball).*?\[(\d+) (\d+)\]')

def audit(number):
    files = sorted((OUT.parent/"live_logs").glob(f"dats-escape-test-{number}_*.jsonl"), key=lambda f:f.name[-21:])
    records, messages = {}, {}
    for file in files:
        for line in file.open():
            if not line.endswith('}\n'):
                continue
            row = json.loads(line)
            if row.get('_type') == 'turn':
                records[row['obs']['turnNo']] = row
            for log in row.get('logs',[]):
                match = HIT.search(log['message'])
                if match:
                    messages[(log['time'], log['message'])] = match.groups()
    hits = {}
    for (timestamp, message), (mid,x,y) in messages.items():
        when = datetime.fromisoformat(timestamp.replace('Z','+00:00')).timestamp()
        pos = (int(x),int(y))
        # Confirm both endpoints of the tick, the mouse and the path over the reported contact.
        for t, row in records.items():
            if t+1 not in records or not row['ts']-.10 <= when <= records[t+1]['ts']+.10:
                continue
            m = next((m for m in row['obs'].get('mice') or [] if m['id']==mid),None)
            if not m or row['move_http'] != 200 or row['move_resp'].get('errors'):
                continue
            path = next((c.get('path',[]) for c in row['cmd']['mice'] if c['id']==mid),[])
            if list(pos) not in [m['position'],*path]:
                continue
            hits.setdefault(t,[]).append((mid,pos,message))
            break
    a = create_agent(*VARIANTS['groups'])
    seen = {}; result = []
    for t,row in sorted(records.items()):
        o=row['obs']
        a.mem.update(o)
        a._ensure_world_grid(o)
        a._update_balls(o,t)
        phase=a._corridor_ball_sweep(o,t,90)
        fog=a._fog_ball_sweep(o,t,5)
        for tr in o.get('traps') or []:
            if tr['type']=='ball':
                x,y=tr['position']; h=tr.get('facing') in ('left','right')
                seen[h,y if h else x]=t
        for mid,p,msg in hits.get(t,[]):
            ally=next(m for m in o['mice'] if m['id']==mid)
            result.append(dict(turn=t,mouse=mid,hp=ally['hp'],cargo=ally['pocket']['coins'],position=p,
                start=ally['position'],in_current_sweep=p in a._ball_danger,phase=p in phase, fog=p in fog, either=p in phase or p in fog,
                in_remembered_lane=a._ball_lane_memory.get(p,0)>t,
                axis_last_seen=min([t-seen[k] for k in ((True,p[1]),(False,p[0])) if k in seen],default=None),
                message=msg))
        a.mem.last_cmd_paths={c['id']:c['path'] for c in row['cmd']['mice'] if c.get('path')
            } if t+1 in records and row['move_http']==200 and not row['move_resp'].get('errors') else {}
    return dict(round=number,unique_ball_messages=len(messages),matched_hits=result,
        by_signal={k:sum(r[k] for r in result) for k in ['in_current_sweep','phase','fog','either','in_remembered_lane']})

if __name__ == '__main__':
    import sys
    for n in map(int,sys.argv[1:]):
        d=audit(n)
        (OUT/f'ball_contacts_test{n}.json').write_text(json.dumps(d,indent=2)+'\n')
        print(n,d['unique_ball_messages'],len(d['matched_hits']),d['by_signal'],flush=True)
