"""Find the first additional legal recall in each observed live expedition."""
import json
from pathlib import Path
import sys
from math import dist

from agents.archetypes import create_agent
from experiments.exp_059_evac_scout.evaluate import VARIANTS

OUT = Path(__file__).parent

def replay(number, candidate):
    policies = [create_agent(*VARIANTS[name]) for name in ("delivery_recovery", candidate)]
    prev = -1
    candidates = []
    actual_recalls = []
    observed_waves = []
    last_ids = set()
    for path in sorted((OUT.parent/"live_logs").glob(f"dats-escape-test-{number}_*.jsonl"), key=lambda f:f.name[-21:]):
        with path.open() as stream:
            for line in stream:
                if not line.endswith("}\n"):
                    continue
                row = json.loads(line)
                obs = row.get("obs") or {}
                turn = obs.get("turnNo", -1)
                if turn <= prev:
                    continue
                mice = obs.get("mice") or []
                ids = {m["id"] for m in mice}
                if ids and not ids.intersection(last_ids):
                    observed_waves.append(dict(first_seen=turn, closest=None, last_seen=turn))
                if ids:
                    wave = observed_waves[-1]
                    center = [v//2 for v in obs['size']]
                    radius = min(dist(m['position'], center) for m in mice)
                    wave.update(last_seen=turn, closest=round(min(radius, wave['closest'] if wave['closest'] is not None else radius),1))
                if prev + 1 != turn:
                    for p in policies:
                        p.mem.last_cmd_paths = {}
                old, new = [p.act(obs) for p in policies]
                if row['cmd'].get('recall'):
                    actual_recalls.append(dict(turn=turn, alive=len(mice),
                        coins=sum(m['pocket']['coins'] for m in mice), control_recall=bool(old.get('recall')),
                        candidate_recall=bool(new.get('recall')), move_response=row['move_resp']))
                if new.get("recall") and not old.get("recall") and not wave.get('retry'):
                    sample = dict(wave=wave['first_seen'],turn=turn,alive=len(mice),remaining=900-turn,
                                  radius=round(radius,1),coins=sum(m['pocket']['coins'] for m in mice),
                                  health=[m['hp'] for m in mice], actual_recall=bool(row['cmd'].get('recall')))
                    candidates.append(sample)
                    wave['retry'] = turn
                accepted = row.get('move_http')==200 and (row.get('move_resp') or {}).get('code')==0 and not row['move_resp'].get('errors')
                for p in policies:
                    p.mem.last_cmd_paths = {m['id']:m['path'] for m in row['cmd']['mice'] if m.get('path')} if accepted else {}
                last_ids,prev = ids,turn
    return dict(round=number,variant=candidate,through=prev,actual_recalls=actual_recalls,
                additional_first_recalls=candidates,observed_waves=observed_waves)

if __name__ == '__main__':
    for number in map(int,sys.argv[2:]):
        report=replay(number,sys.argv[1])
        (OUT/f'test{number}_{sys.argv[1]}.json').write_text(json.dumps(report,indent=2))
        print(number,report['additional_first_recalls'],flush=True)
