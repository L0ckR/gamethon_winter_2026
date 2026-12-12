"""Pair a single legal reset and continuation from the same natural distant-survivor state."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import sys
from math import hypot
from pathlib import Path
import tempfile
from experiments.exp_059_evac_scout import evaluate as ev
from sim.engine import StationaryTrap

OUT = Path(__file__).parent
def trial(job):
    seed, reset, attrition = job
    event = {}
    next_delivery = None
    wave_delivered = False
    last_wave = None
    def observe(engine, agents, cmds, focus):
        nonlocal wave_delivered, last_wave, next_delivery
        t = engine.teams[focus]
        turn = engine.turn_no
        if attrition and turn == 40:
            survivors = sorted((m for m in t.mice if m.alive), key=lambda m: (-m.hp, m.id))
            for m in survivors[2:]:
                m.cap = 0
                m.hp = 25
                engine.stationary_traps[m.x,m.y] = StationaryTrap(m.x, m.y, "hatch", turn)
            return
        if t.expeditions != last_wave:
            wave_delivered = False
            last_wave = t.expeditions
        if t.step_evac_coins:
            wave_delivered = True
            if event and next_delivery is None:
                next_delivery = turn
        if event or turn > 600 or wave_delivered or cmds[focus].get("recall"):
            return
        mice = [m for m in t.mice if m.alive]
        if len(mice) not in (1,2):
            return
        dist = min(hypot(m.x-engine.maze.width//2,m.y-engine.maze.height//2) for m in mice)
        if dist < .42*(engine.maze.width//2):
            return
        o = engine.get_observation(focus)
        evidence = json.dumps(o, sort_keys=True).encode()
        event.update(turn=turn, mice=len(mice), radius=round(dist,1), coins=sum(m.coins for m in mice),
                     state=hashlib.sha256(evidence).hexdigest(), wave=t.expeditions, score=t.score)
        if reset:
            cmds[focus] = dict(roundId=o['roundId'], turnNo=turn, recall=True, mice=[])
            agents[focus].mem.last_cmd_paths={}
    with tempfile.TemporaryDirectory() as tmp:
        ev.OUT=Path(tmp)
        ev.evaluate(('delivery_recovery',seed,True,True,8),decision_observer=observe,braid_prob=.30)
        row=json.loads(next(ev.OUT.glob('*.json')).read_text())
    out=dict(seed=seed,reset=reset,synthetic_attrition=attrition,braid_prob=.30,event=event,next_delivery=next_delivery,
             score=row['score'],rank=row['rank'],delivered=row['delivered_coins'],losses=row['losses'],
             waves=row['wave_deliveries'])
    prefix = 'attrition' if attrition else 'fork'
    (OUT/f'{prefix}_{seed}_{int(reset)}.json').write_text(json.dumps(out,indent=2))
    print(seed,reset,event,next_delivery,flush=True)

if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(trial,[(seed,reset,'--attrition' in sys.argv) for seed in [97301,97302,97303] for reset in (False,True)]))
