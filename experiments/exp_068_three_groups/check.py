"""Public observations at a three-way junction, a damaged guide and a truncated move."""
from collections import Counter
import json

from agents.archetypes import create_agent
from experiments.exp_059_evac_scout.evaluate import VARIANTS
from experiments.exp_036_bc_synthetic.generate import make_engine
from sim.constants import CELL_FLOOR, DIR_RIGHT


def pickup():
    engine = make_engine(6801)
    m = engine.teams["hero"].mice[0]
    m.x, m.y, m.in_spawn, m.facing = 10, 30, False, DIR_RIGHT
    m.belt, m.cheese = 1, 1
    engine.maze.grid[29:32, 9:19] = CELL_FLOOR
    engine.cheese[(13, 30)] = 3
    engine._recompute_observations()
    obs = dict(engine.get_observation("hero"))
    obs.pop("_simMeta", None)
    agent = create_agent(*VARIANTS["groups"])
    cmd = agent.act(obs)
    engine.step({"hero":cmd})
    assert m.cheese == 4 and (13,30) not in engine.cheese, (m.cheese, cmd)
    return {"before":1,"picked":3,"after":m.cheese}


def handoff_at_fork():
    agent = create_agent(*VARIANTS["groups"])
    cells = {(x,100) for x in range(40,51)} | {(44,y) for y in range(98,103)}
    ends = {(51,100), (44,97), (44,103)}
    walls = {(x+dx,y+dy) for x,y in cells for dx,dy in ((0,1),(0,-1),(1,0),(-1,0))} - cells - ends
    mice = [dict(id=str(i),position=[40,100],hp=100,speed=8,equipment={"cap": int(i<3)},
                 pocket={},facing="right") for i in range(7)]
    obs = dict(roundId="handoff",turnNo=2,size=[201,201],mice=mice,cells=list(cells),walls=list(walls))
    agent.act(obs)
    g = agent._groups
    parties = dict(g.members)
    initial = {k:v[-1] for k,v in g.goals.items()}
    assert set(initial.values()) == ends
    old = g.guides[0]
    for m in mice:
        if m["id"] == old:
            m["hp"] = 75
        elif parties[m["id"]] == 0:
            m["position"] = [44,98]
    obs["turnNo"] += 1
    cmd = agent.act(obs)
    new = g.guides[0]
    assert new != old and parties == g.members
    assert {k:v[-1] for k,v in g.goals.items()} == initial
    paths = {m["id"]:m.get("path",[]) for m in cmd["mice"]}
    assert len(paths) == len(cmd["mice"])
    assert [44,100] in paths[new] and paths[new][-1][0] > 44, paths[new]
    # Newly revealed walls close both side branches. All three parties still have a legal passage.
    obs["turnNo"] += 1
    obs["walls"] += [(44,97),(44,103)]
    agent.act(obs)
    assert {v[-1] for v in g.goals.values()} == {(51,100)} and len(g.goals) == 3
    return dict(initial=initial,old_guide=old,new_guide=new,guide_path=paths[new],only_open_passage=(51,100))


def run():
    agent = create_agent(*VARIANTS["groups"])
    origin = (40, 100)
    floor = {(x,100) for x in range(40,52)} | {(44,y) for y in range(92,109)}
    frontiers = {(52,100),(44,91),(44,109)}
    walls = {(x+dx,y+dy) for x,y in floor for dx,dy in ((0,1),(0,-1),(1,0),(-1,0))} - floor - frontiers
    mice = [dict(id=str(i),position=list(origin),hp=100,speed=8,equipment={"cap": int(i<3)},pocket={},
                 facing="right") for i in range(7)]
    obs = dict(roundId="branches",turnNo=2,size=[201,201],mice=mice,cells=list(floor),walls=list(walls))
    first = agent.act(obs)
    g = agent._groups
    assert Counter(g.members.values()) == {0:3,-1:2,1:2}
    assert {route[-1] for route in g.goals.values()} == frontiers, g.goals
    assert g.goals[0][-1] == (52,100),g.goals
    guides = dict(g.guides)
    commands = {c['id']:c for c in first['mice']}
    assert all(commands[mid].get('path') for mid in guides.values()),first
    mid = guides[0]
    path = commands[mid]['path'][:3]
    assert len(path) == 3
    obs['moves']=[dict(mouseId=mid,action='move',steps=3,completed=False,reason='collision',position=path[-1])]
    mice[int(mid)]['position']=path[-1]
    obs['turnNo']+=1
    obs['cheese']=[[*path[1],1]]
    second = agent.act(obs)
    assert list(g.trails[mid]) == [origin]+[tuple(p) for p in path]
    followers = {m for m,v in g.members.items() if v==0 and m!=mid}
    follow = [c.get('path',[]) for c in second['mice'] if c['id'] in followers]
    assert follow and all(p==path[:len(p)] for p in follow),follow
    assert any(c.get('path', [None])[-1]==path[1] for c in second['mice']),second
    mice[int(mid)]['hp']=75
    obs['moves']=[]
    obs['turnNo']+=1
    agent.act(obs)
    assert g.guides[0]!=mid and mice[int(g.guides[0])]['hp']==100
    obs['turnNo']=180
    agent.act(obs)
    assert not g.goals
    assert set(floor) & agent.mem.proven_safe
    away = (49,100)
    follower = next(i for i in followers if i != g.guides[0])
    g._request_guide(follower, away, 180)
    g._request_guide(follower, away, 181)
    return_path = g.reconnect(agent, 0, (44,100), False, 182)
    assert return_path == [(45,100),(46,100),(47,100),(48,100)], return_path
    saved_guides, saved_members = dict(g.guides), dict(g.members)
    obs.update(turnNo=183, mice=[], moves=[])
    agent.act(obs)
    assert not agent._groups.guides and origin in agent.mem.proven_safe
    return dict(fork_handoff=handoff_at_fork(),cheese=pickup(),members=saved_members,first_guides=guides,new_middle_guide=saved_guides[0],
                confirmed_path=path,follower_paths=follow,opening_ended=not g.goals,return_path=return_path)

if __name__ == '__main__':
    print(json.dumps(run(),indent=2))
