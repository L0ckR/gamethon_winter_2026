"""Count accepted, observed walk steps by available evidence before the command."""
import json
from collections import Counter
from pathlib import Path

OUT=Path(__file__).parent
def exposure(n):
    stats=Counter(); own=set(); rival=set(); known_traps=set(); last=None; last_t=-1
    for f in sorted((OUT.parent/'live_logs').glob(f'dats-escape-test-{n}_*.jsonl'),key=lambda f:f.name[-21:]):
        for line in f.open():
            if '"_type":"turn"' not in line[:38] or not line.endswith('}\n'):continue
            row=json.loads(line);obs=row['obs'];t=obs['turnNo']
            if t<=last_t:continue
            walked=set(); triggers=set()
            if last is not None and t==last_t+1:
                for mv in obs.get('moves') or []:
                    m=mv['mouseId']; path=last.get(m,[]);steps=mv.get('steps',0);reason=mv.get('reason')
                    if mv.get('action')!='move' or not 1<=steps<=len(path):continue
                    cells=[tuple(x) for x in path[:steps]]
                    if reason!='teleport' and cells[-1]!=tuple(mv.get('position',[])):continue
                    for j,cell in enumerate(cells):
                        tag='known_trap' if cell in known_traps else 'own' if cell in own else 'enemy' if cell in rival else 'unverified'
                        stats[tag+'_steps']+=1
                        if j==steps-1 and reason in ('trap','teleport'):
                            stats[tag+'_trigger']+=1;triggers.add(cell)
                        else: walked.add(cell)
            own.update(walked);known_traps.update(triggers)
            own.update(tuple(m['position']) for m in obs.get('mice') or [])
            for e in obs.get('enemy') or []:rival.update(map(tuple,(e.get('walked') or [])[:-1]))
            last={m['id']:m.get('path',[]) for m in row['cmd']['mice'] if not m.get('target')} if row['move_http']==200 and not row['move_resp'].get('errors') else {}
            last_t=t
    return stats
if __name__=='__main__':
    out={n:exposure(n) for n in range(36,52)}
    (OUT/'exposure.json').write_text(json.dumps(out,indent=2))
    total=sum(out.values(),Counter());print(total)
