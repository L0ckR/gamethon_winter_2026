"""Supply actually visible on first exploration, binned by fraction of map radius."""
from collections import Counter
import json
from pathlib import Path
import math
import sys

OUT=Path(__file__).parent
class Supply:
    def __init__(self):
        self.seen=set()
        self.counts={k:Counter() for k in ('outer','middle','inner')}
        self.last=-1

    def observe(self,o):
        t=o['turnNo']
        if t<=self.last:return
        self.last=t
        w,h=o['size']; cx,cy=w//2,h//2;radius=min(cx,cy)
        def bucket(x,y):
            r=math.hypot(x-cx,y-cy)/radius
            return 'outer' if r>=.72 else ('middle' if r>=.4 else 'inner')
        fresh=set(map(tuple,o.get('cells') or []))-self.seen
        self.seen.update(fresh)
        for x,y in fresh:self.counts[bucket(x,y)]['floor']+=1
        for key in ('coins','cheese','bags'):
            items={tuple(v['position']) if isinstance(v,dict) else tuple(v[:2]) for v in o.get(key) or []}
            for x,y in items&fresh:self.counts[bucket(x,y)][key]+=1
        for m in o.get('mice') or []:
            b=self.counts[bucket(*m['position'])];b['mouse_ticks']+=1
            if m['pocket']['cheese']:b['has_cheese']+=1
            if m['equipment']['cap']:b['has_cap']+=1
            if m['pocket']['coins']:b['has_coins']+=1

def live(n):
    a=Supply()
    for f in sorted((OUT.parent/'live_logs').glob(f'dats-escape-test-{n}_*.jsonl'),key=lambda f:f.name[-21:]):
        for line in f.open():
            if line.endswith('}\n') and '"_type":"turn"' in line[:40]:
                a.observe(json.loads(line)['obs'])
    return a

def sim(seed):
    from experiments.exp_059_evac_scout import evaluate as ev
    run=ev.run_single_match
    a=Supply()
    def observe(engine,agents,cmds,focus):
        o=engine.get_observation(focus)
        a.observe(dict(o,size=[engine.maze.width,engine.maze.height]))
    def measure(args,**kw):
        kw['observe_decision']=observe
        args=(*args[:5],180,*args[6:])
        return run(args,**kw)
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        ev.OUT=Path(d);ev.run_single_match=measure
        try:ev.evaluate(('groups_ball_guard',seed,True,True,8))
        finally:ev.run_single_match=run
    return a

if __name__=='__main__':
    for s in sys.argv[1:]:
        a=sim(int(s)) if int(s)>1000 else live(int(s))
        d=dict(through_turn=a.last,counts=a.counts)
        (OUT/f'supply_{s}.json').write_text(json.dumps(d,indent=2)+'\n')
        print(s,a.counts['outer'],flush=True)
