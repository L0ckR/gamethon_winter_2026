"""Public-observation checks for early equipment selection."""
import copy
import json
from pathlib import Path

from agents.archetypes import create_agent

def choose(enabled, boots=0, contents=None, hp=100):
    agent = create_agent("waypoint_scout", {"boots_first": enabled})
    mouse = {"id":"m","position":[60,60],"facing":"right","hp":hp,"speed":7 if boots else 5,
             "immunityTurns":0,"dashCooldown":0,"pocket":{"cheese":0,"coins":0},
             "equipment":{"cap":0,"belt":0,"armor":0,"boots":boots}}
    floor = [[x,y] for x in range(52,71) for y in range(52,71)]
    bag = {"position":[68,60],"coins":0,"cheese":0,"boots":0,"belt":0,"armor":0,"cap":0}
    o = {"roundId":"boots-test","turnNo":20,"size":[301,301],"mice":[mouse],"cells":floor,
         "walls":[],"bags":[bag],"coins":[[61,60]],"cheese":[[60,61]] if hp<=50 else [],"moves":[]}
    if contents is not None:
        reveal=copy.deepcopy(o)
        # Another mouse stands on this bag while its inventory is visible.
        reveal["mice"][0]["position"]=[68,60]
        reveal["bags"][0]["boots"]=contents
        agent.mem.update(reveal)
        o["turnNo"]+=1
    cmd=agent.act(o); path=cmd["mice"][0].get("path",[])
    return path[-1] if path else None, agent.mem.bag_boot_stock.get((68,60))

if __name__=="__main__":
    rows={k:choose(*args) for k,args in {
        "control":(False,), "closed_bag":(True,), "confirmed_boots":(True,0,1),
        "opened_empty":(True,0,0), "wearing_boots":(True,1), "wearing_control":(False,1),
        "urgent_cheese":(True,0,None,50),
    }.items()}
    assert rows["closed_bag"][0]==rows["confirmed_boots"][0]==[65,60],rows
    assert rows["confirmed_boots"][1]==1 and rows["opened_empty"][1]==0,rows
    assert rows["opened_empty"][0]==rows["control"][0]==[61,60],rows
    assert rows["wearing_boots"]==rows["wearing_control"],rows
    assert rows["urgent_cheese"][0]==[60,61],rows
    print(json.dumps(rows,indent=2))
