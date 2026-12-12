"""Verify the arena's walked field against resolved movements, including a teleport."""
from pathlib import Path
import json

from agents.archetypes import create_agent
from experiments.exp_036_bc_synthetic.generate import make_engine
from experiments.exp_059_evac_scout.evaluate import VARIANTS
from sim.constants import CELL_FLOOR, CELL_WALL
from sim.engine import StationaryTrap


def simulate():
    eng = make_engine(7901, ("hero", "foe"))
    witness, actor = (eng.teams[k].mice[0] for k in ("hero", "foe"))
    eng.maze.grid[9:17,10:31] = CELL_FLOOR
    eng.stationary_traps.clear()
    eng.balls.clear()
    witness.x,witness.y,witness.in_spawn,witness.facing = 12,13,False,1
    actor.x,actor.y,actor.in_spawn,actor.facing = 16,13,False,1
    eng._recompute_observations()

    def observation():
        return next(e for e in eng.get_observation("hero")["enemy"] if e["id"] == actor.id)
    assert "walked" not in observation()
    path = [[x,13] for x in range(17,23)]
    eng.step({"foe":{"mice":[{"id":actor.id,"path":path}]}})
    assert observation()["walked"] == path[-4:]
    eng.step({})
    assert "walked" not in observation()
    eng.maze.grid[13,25] = CELL_WALL
    eng.step({"foe":{"mice":[{"id":actor.id,"path":[[23,13],[24,13],[25,13],[26,13]]}]}})
    assert observation()["walked"] == [[23,13],[24,13]]
    eng.maze.grid[13,25] = CELL_FLOOR
    eng.stationary_traps[25,13]=StationaryTrap(25,13,"teleport",0)
    eng.step({"foe":{"mice":[{"id":actor.id,"path":[[25,13],[26,13]]}]}})
    assert actor.last_positions == [(25,13)]

def track_memory():
    agent = create_agent(*VARIANTS["enemy_track_floor"])
    obs={"roundId":"tracks","size":[40,40],"cells":[[10,12]],"walls":[[14,12]],
         "enemy":[{"walked":[[11,12],[12,12],[13,12],[14,12]]}]}
    agent._ensure_world_grid(obs)
    assert all(agent._world_grid[12,x]==CELL_FLOOR for x in (11,12,13))
    assert agent._world_grid[12,14]==CELL_WALL and not agent.mem.proven_safe
    agent.mem.forbidden_cells.add((13,12))
    obs.update(enemy=[], walls=[])
    agent._ensure_world_grid(obs)
    assert agent._world_grid[12,13]!=CELL_FLOOR

if __name__=="__main__":
    simulate()
    track_memory()
    print("movement, wall truncation, idle, teleport, and fog evidence passed")
