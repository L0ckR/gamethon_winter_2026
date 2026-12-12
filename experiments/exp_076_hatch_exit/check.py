"""Reproduce the server hatch timing and the stationary carrier's first safe step."""
from pathlib import Path
import json
from sim.constants import CELL_FLOOR
from sim.engine import StationaryTrap
from experiments.exp_036_bc_synthetic.generate import make_engine

def ticks():
    eng=make_engine(7601); hero=eng.teams['hero'].mice[0]
    pos=(10,30)
    hero.x,hero.y=pos
    hero.in_spawn=False
    hero.hp=100
    hero.cap=0
    eng.maze.grid[30,10]=CELL_FLOOR
    eng.balls.clear()
    eng.stationary_traps[pos]=StationaryTrap(*pos,'hatch',0)
    actual=[]
    for t in range(6):
        eng.step({})
        if any(e.get('mouseId')==hero.id and e['type']=='hatch' for e in eng.teams['hero'].last_trap_events):
            actual.append(t)
    assert actual==[0,5] and not hero.alive,actual
    return actual

def replay():
    raw=json.loads((Path(__file__).parent/'test52.json').read_text())
    case=next(r for r in raw['cases'] if r['turn']==36 and r['start']==[771,431])
    assert not case['control'] and not case['actual'] and case['candidate']['path']==[[771,432]] and case['end_previously_walked']
    assert next(r for r in raw['cases'] if r['turn']==35 and r['start']==[771,431])['candidate']['heal']==1
    return case

if __name__=='__main__':
    print(ticks(),replay()['candidate'])
