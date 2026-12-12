"""Reissue baseline and guarded commands on the same recorded observations and real accepted history."""
import json
from collections import Counter
from pathlib import Path
from agents.archetypes import create_agent
from experiments.exp_059_evac_scout.evaluate import VARIANTS

OUT = Path(__file__).parent
def compare():
    hits = json.loads((OUT/'ball_contacts_test50.json').read_text())['matched_hits']
    hits = {(r['turn'],r['mouse']):r for r in hits}
    counts = Counter()
    samples = []
    previous = -1
    agents = None
    for f in sorted((OUT.parent/'live_logs').glob('dats-escape-test-50_*.jsonl'),key=lambda p:p.name[-21:]):
        variant = "groups" if "three_groups" in f.name else "caps_frontier"
        arch, params = VARIANTS[variant]
        agents = [create_agent(arch, params | options) for options in ({}, {'known_ball_corridor_turns':90,'ball_fog_turns':5})]
        # The runner restores shared map memory before the first action in each new process.
        if previous >= 0:
            from current_active_version.live_runner import restore_round_memory
            for a in agents:
                restore_round_memory(a, 'dats-escape-test-50', rid, previous, f)
        for line in f.open():
            if not line.endswith('}\n'):continue
            row=json.loads(line)
            if row.get('_type')!='turn': continue
            o=row['obs']; t=o['turnNo']; rid=o['roundId']
            if t<=previous: continue
            sent={c['id']:c.get('path',[]) for c in row['cmd']['mice']}
            accepted = row['move_http']==200 and not row['move_resp'].get('errors')
            plans=[]
            for a in agents:
                if t!=previous+1:a.mem.last_cmd_paths={}
                plans.append({c['id']:c.get('path',[]) for c in a.act(o)['mice']})
                a.mem.last_cmd_paths={mid:path for mid,path in sent.items() if path} if accepted else {}
            for m in o.get('mice') or []:
                mid=m['id'];old,new=(plan.get(mid,[]) for plan in plans)
                counts['decisions']+=1
                counts['changed']+=int(old!=new)
                counts['walk_to_wait']+=int(bool(old) and not new)
                hit=hits.get((t,mid))
                if hit:
                    cell=hit['position']; start=m['position']
                    before=cell in [start,*old]; after=cell in [start,*new]
                    counts['matched']+=1;counts['baseline_crosses']+=before
                    counts['guard_crosses']+=after
                    counts['baseline_matches_sent']+=old==sent.get(mid,[])
                    if before and not after:
                        counts['removed_crossing']+=1
                        counts['removed_fatal_crossing']+='crushed' in hit['message']
                        samples.append({'turn':t,'mid':mid,'cargo':m['pocket']['coins'],'hit':cell,'old':old,'new':new})
            previous=t
    return {'through_turn':previous,'counts':dict(counts),'examples':samples}
if __name__=='__main__':
    d=compare()
    (OUT/'test50_shadow.json').write_text(json.dumps(d,indent=2)+'\n')
    print(d['counts'])
