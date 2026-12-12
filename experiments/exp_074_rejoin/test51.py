"""Reissue group commands on the live observations before and after the documented stalled junction."""
from pathlib import Path
import json
from agents.archetypes import create_agent
from experiments.exp_059_evac_scout.evaluate import VARIANTS

def audit():
    p=Path(__file__).parent
    a=create_agent(*VARIANTS['groups_rejoin']);previous=-1
    rows=[]
    for f in sorted((p.parent/'live_logs').glob('dats-escape-test-51*'),key=lambda f:f.name[-21:]):
        for line in f.open():
            if not line.endswith('}\n'):continue
            r=json.loads(line);o=r.get('obs',{});t=o.get('turnNo',-1)
            if t<=previous or t>168:continue
            if t!=previous+1:a.mem.last_cmd_paths={}
            cmd=a.act(o);previous=t
            if 149<=t<=168:
                m=next((m for m in o.get('mice') or [] if m['position']==[561,272]),None)
                if m:
                    def path(c):return next((v.get('path',[]) for v in c['mice'] if v['id']==m['id']),[])
                    old,new=path(r['cmd']),path(cmd)
                    rows.append(dict(turn=t,start=m['position'],old=old,new=new))
                    assert [562,272] not in new
            a.mem.last_cmd_paths={c['id']:c['path'] for c in r['cmd']['mice'] if c.get('path')} if r['move_http']==200 and not r['move_resp'].get('errors') else {}
    new_paths=sum(bool(r['new']) and not r['old'] for r in rows)
    assert new_paths and any(r['turn']==150 and r['new'][0]==[561,271] for r in rows if r['new'])
    return dict(new_moves=new_paths,samples=rows)
if __name__=='__main__':
    d=audit()
    (Path(__file__).parent/'test51_junction.json').write_text(json.dumps(d,indent=2))
    print(d['new_moves'],len(d['samples']))
