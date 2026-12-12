"""Verify walking and dash limits against the live decoder and two simulation backends."""
import json
from types import SimpleNamespace

from agents.archetypes import create_agent
from experiments.exp_036_bc_synthetic.generate import make_engine
from experiments.exp_043_cuda_beam.selector import MAX_PATH, Position
from sim.constants import CELL_FLOOR, DIR_RIGHT


def check(speed, boots, boost, extra, dash):
    eng = make_engine(4901, ("hero", "foe"))
    a, b = [eng.teams[team].mice[0] for team in ("hero", "foe")]
    x, y = 12, 21
    walk_limit = speed + 2 * boots
    dash_limit = (11 if speed == 8 else 8) + 2 * boots + 3 * boost
    length = (dash_limit if dash else walk_limit) + extra
    for m in (a, b):
        m.base_speed, m.in_spawn, m.immunity_turns, m.facing = speed, False, 0, DIR_RIGHT
    a.x, a.y, a.boots, a.cheese = x, y, boots, int(boost)
    b.x, b.y = x + length + 1, y
    grid = eng.maze.grid
    grid[y-1:y+2, x-2:b.x+2] = CELL_FLOOR
    eng._recompute_observations()
    obs = eng.get_observation("hero")
    ally, enemy = obs["mice"][0], obs["enemy"][0]
    assert ally["speed"] == walk_limit and a.dash_range == dash_limit - 3 * boost
    path = [[x + i + 1, y] for i in range(length + int(dash))]
    command = {"id": a.id, "path": path}
    if dash:
        command.update(target=b.id, boost=bool(boost))
        helper = create_agent("waypoint_scout", {"boots_first": True})
        helper.mem.update(obs)
        helper._ensure_world_grid(obs)
        candidate = helper._find_dash_path(ally, enemy, allow_boost=bool(boost))
        assert bool(candidate) == (extra == 0), (speed, boots, boost, length, candidate)
        if candidate:
            assert list(map(list, candidate[0])) == path
    plan = {"mice": [command]}
    if dash and len(path) <= MAX_PATH:
        packed = Position(obs, SimpleNamespace(grid=grid, ox=0, oy=0), [plan], [0])
        units, _ = packed.debug(1)
        assert (units[1, 1] < 100) == (extra == 0)
    eng.step({"hero": plan})
    assert (a.x, a.y) == ((x + length, y) if extra == 0 else (x, y))
    if dash:
        assert (b.hp < 100) == (extra == 0)
    return {"base_speed": speed, "boots": boots, "boost": boost, "action": "dash" if dash else "walk",
            "approach_steps": length, "accepted": extra == 0}


if __name__ == "__main__":
    cases = [check(speed, boots, boost, extra, dash)
             for speed in (5, 8) for boots in (0, 1) for extra in (0, 1)
             for dash, boost in ((False, 0), (True, 0), (True, 1))]
    print(json.dumps(cases, indent=2))
