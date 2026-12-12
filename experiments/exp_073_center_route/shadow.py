"""Compare the explored-map frontier and a whole-map path against the same delivery target."""
import json, math
from pathlib import Path
from agents.archetypes import create_agent
from agents.center_convoy import CenterConvoyAgent
from experiments.exp_059_evac_scout.evaluate import VARIANTS

def audit():
    root=Path(__file__).parent
    agent=create_agent(*VARIANTS['groups']); prev=-1;results=[]
    original=agent._plan_freespace
    def inspect(mid,start,target,**options):
        old=original(mid,start,target,**options)
        m=next(m for m in o.get('mice') or [] if m['id']==mid)
        if m['pocket']['coins'] and tuple(target)==tuple(options['center']):
            cache=agent._path_cache.copy()
            other=CenterConvoyAgent._plan_freespace(agent,mid,start,target,**options)
            agent._path_cache=cache
            if old and other:
                n=m['speed'];a,b=old[:n],other[:n]
                results.append(dict(turn=t,start=start,hp=m['hp'],cargo=m['pocket']['coins'],
                    local=a, global_path=b,local_gain=math.dist(start,target)-math.dist(a[-1],target),
                    global_gain=math.dist(start,target)-math.dist(b[-1],target),
                    global_known=sum(agent._world_grid[y,x]!=0 for x,y in b).item()))
        return old
    agent._plan_freespace=inspect
    for f in sorted((root.parent/'live_logs').glob('dats-escape-test-51*'),key=lambda f:f.name[-21:]):
        for line in f.open():
            if not line.endswith('}\n'):continue
            r=json.loads(line);o=r.get('obs',{});t=o.get('turnNo',-1)
            if t<=prev or t>180:continue
            if t!=prev+1:agent.mem.last_cmd_paths={}
            agent.act(o);prev=t
            agent.mem.last_cmd_paths={c['id']:c['path'] for c in r['cmd']['mice'] if c.get('path')} if r['move_http']==200 and not r['move_resp'].get('errors') else {}
    (root/'test51_approaches.json').write_text(json.dumps(results,indent=2))
    print(len(results),sum(r['local_gain'] for r in results),sum(r['global_gain'] for r in results))
if __name__=='__main__':audit()
