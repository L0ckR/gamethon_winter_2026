"""Measure server hatch intervals and check the escape command on identical public observations."""
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import re
from agents.archetypes import create_agent
from experiments.exp_059_evac_scout.evaluate import VARIANTS

OUT = Path(__file__).parent
HIT = re.compile(r'mouse ([\w-]+) fell into a hatch at \[(\d+) (\d+)\]')

def audit(number, detailed=False):
    policies=[create_agent(*VARIANTS[k]) for k in ('patient_retry','leave_hatch')]
    hits=defaultdict(set)
    cases=[]
    previous=-1
    for f in sorted((OUT.parent/'live_logs').glob(f'dats-escape-test-{number}_*.jsonl'),key=lambda f:f.name[-21:]):
        for line in f.open():
            if not line.endswith('}\n'):continue
            r=json.loads(line)
            for log in r.get('logs',[]):
                m=HIT.search(log['message'])
                if m:hits[m.groups()].add(log['time'])
            if not detailed or r.get('_type')!='turn':continue
            obs=r['obs'];turn=obs['turnNo']
            if turn<=previous:continue
            if turn!=previous+1:
                for p in policies:p.mem.last_cmd_paths={}
            commands=[p.act(obs) for p in policies]
            by_id=[{m['id']:m for m in cmd['mice']} for cmd in commands]
            sent={m['id']:m for m in r['cmd']['mice']}
            for m in obs.get('mice') or []:
                mid=m['id'];pos=tuple(m['position']);trap=policies[1].mem.traps.get(pos)
                if trap and trap[0]=='hatch':
                    old=by_id[0].get(mid,{});new=by_id[1].get(mid,{})
                    if new!=old or (number==52 and pos==(771,431)):
                        cases.append(dict(turn=turn,mid=mid,start=pos,hp=m['hp'],cargo=m['pocket']['coins'],
                                          control=old,candidate=new,actual=sent.get(mid,{}),
                                          end_previously_walked=bool(new.get('path')) and tuple(new['path'][-1]) in policies[1].mem.proven_safe))
            accepted=r['move_http']==200 and not r['move_resp'].get('errors')
            for p in policies:p.mem.last_cmd_paths={m['id']:m['path'] for m in sent.values() if m.get('path')} if accepted else {}
            previous=turn
    repeat=[]
    for (mid,x,y),times in hits.items():
        times=sorted(times)
        for t1,t2 in zip(times,times[1:]):
            dt=(datetime.fromisoformat(t2.replace('Z','+00:00'))-datetime.fromisoformat(t1.replace('Z','+00:00'))).total_seconds()
            if 1<dt<=10:
                repeat.append(dict(mid=mid,cell=[int(x),int(y)],seconds=round(dt,3),ticks=round(dt/1.5),time=t1))
    return dict(round=number,through=previous,repeat=repeat,cases=cases)

if __name__=='__main__':
    import sys
    for n in map(int,sys.argv[1:]):
        d=audit(n,n>=50)
        (OUT/f'test{n}.json').write_text(json.dumps(d,indent=2))
        print(n,len(d['repeat']),len(d['cases']),flush=True)
