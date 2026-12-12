"""Use public observations and the turn engine to check equipment order and a hidden hatch."""
import json

from agents.archetypes import create_agent
from experiments.exp_036_bc_synthetic.generate import make_engine
from experiments.exp_059_evac_scout.evaluate import VARIANTS
from sim.constants import CELL_EXIT, CELL_FLOOR, CELL_WALL, DIR_RIGHT
from sim.engine import StationaryTrap
from agents.memory import WorldMemory


def gear(boots, cap, bags):
    a = create_agent(*VARIANTS["caps_frontier"])
    m = {"id":"m", "position":[60, 60], "facing":"right", "hp":100, "speed":8+2*boots,
         "pocket":{"cheese":2,"coins":1}, "equipment":{"boots":boots,"cap":cap}}
    obs = {"roundId":"gear", "turnNo":20, "size":[301,301], "mice":[m], "bags":bags,
           "coins":[[61,60]], "cells":[[x,y] for x in range(52,71) for y in range(52,71)]}
    action = a.act(obs)["mice"][0]
    return action["path"][-1]


def crossing(formation):
    eng = make_engine(6601, squad_size=2)
    rear, scout = eng.teams["hero"].mice
    cy = eng.maze.cy
    # The unprotected mouse starts closer to the hidden hatch and is first in the engine's roster.
    for m, x in ((rear, 18), (scout, 15)):
        m.x, m.y, m.facing = x, cy, DIR_RIGHT
        m.in_spawn, m.immunity_turns, m.coins = False, 0, 1
    scout.cap = 1
    eng.maze.grid[cy-2:cy+3, 10:34] = CELL_WALL
    eng.maze.grid[cy, 10:34] = CELL_FLOOR
    eng.maze.grid[cy, eng.maze.cx] = CELL_EXIT
    eng.stationary_traps[(20,cy)] = StationaryTrap(20,cy,"hatch",0)
    eng.turn_no = 20
    eng._recompute_observations()
    arch, params = VARIANTS["caps_frontier"]
    agent = create_agent(arch, {**params, "caps_lead":formation})
    rows = []
    for _ in range(2):
        obs = dict(eng.get_observation("hero"))
        obs.pop("_simMeta", None)
        cmd = agent.act(obs)
        eng.step({"hero":cmd})
        rows.append({"turn":obs["turnNo"],"actions":cmd["mice"],
                     "rear":[rear.x,rear.hp,rear.cap], "scout":[scout.x,scout.hp,scout.cap]})
    return rows


def cap_stock():
    memory = WorldMemory()
    p = (60, 60)
    m = {"id":"m","position":[60,60],"facing":"right","hp":100,"equipment":{"cap":1},"pocket":{}}
    obs = {"roundId":"bag","turnNo":0,"size":[151,151],"mice":[m],"cells":[list(p),[61,60]],
           "bags":[{"position":list(p),"cap":2}]}
    memory.update(obs)
    assert memory.bag_cap_stock[p] == 2
    obs["turnNo"] += 1
    obs["mice"] = [{**m,"position":[61,60]}]
    obs["bags"] = [{"position":list(p),"cap":0}]
    memory.update(obs)
    assert memory.bag_cap_stock[p] == 2
    obs["turnNo"] += 1
    obs["enemy"] = [{**m,"id":"e","position":list(p),"seenBy":["m"]}]
    memory.update(obs)
    assert p not in memory.bag_cap_stock


if __name__ == "__main__":
    cap_stock()
    boots_bag = {"position":[64,60], "boots":1, "cap":0}
    cap_bag = {"position":[60,64], "boots":0, "cap":1}
    belt_bag = {"position":[61,60], "boots":0, "cap":0, "belt":1}
    priority = {"empty_slots":gear(0,0,[boots_bag,cap_bag,belt_bag]),
                "has_boots":gear(1,0,[boots_bag,cap_bag,belt_bag]),
                "known_cap_only":gear(0,0,[cap_bag,belt_bag])}
    assert priority == {"empty_slots":[64,60], "has_boots":[60,64], "known_cap_only":[60,64]}, priority
    control, capped = crossing(False), crossing(True)
    assert control[0]["rear"][1] == 50, control
    assert capped[0]["rear"] == [18,100,0] and capped[0]["scout"] == [20,100,0], capped
    assert capped[1]["rear"][0] > capped[0]["rear"][0], capped
    print(json.dumps({"priority":priority,"control":control,"cap_leads":capped}, indent=2))
