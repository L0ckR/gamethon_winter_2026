"""Differential checks over four turns against the arena engine, with passive rivals."""

import json
from types import SimpleNamespace

import numpy as np

from experiments.exp_036_bc_synthetic.generate import floor_cells, make_engine
from experiments.exp_043_cuda_beam.evaluate import OUT
from experiments.exp_043_cuda_beam.selector import Position
from sim.constants import DIR_LEFT, DIR_RIGHT, DIR_UP


def check(seed, kind):
    eng = make_engine(seed, ("hero", "foe"), 2)
    a, b = eng.teams["hero"].mice
    c, d = eng.teams["foe"].mice
    grid = eng.maze.grid
    for items in (
        eng.coins,
        eng.cheese,
        eng.bags,
        eng.boots,
        eng.belts,
        eng.armors,
        eng.caps,
    ):
        items.clear()
    x, y = next(
        (x, y)
        for x, y in floor_cells(eng)
        if x + 6 < grid.shape[1] and np.all(grid[y, x : x + 7] == 2)
    )
    for j, m in enumerate((a, b, c, d)):
        m.x, m.y = x + (0, 3, 4, 6)[j], y
        m.in_spawn = False
        m.immunity_turns = 0
        m.facing = DIR_RIGHT
        m.hp = 100
    c.facing = DIR_LEFT
    eng.turn_no = 12
    if kind == "collision":
        cmd = [
            {"id": a.id, "path": [[x + 1, y], [x + 2, y]]},
            {"id": b.id, "path": [[x + 2, y]]},
        ]
    elif kind == "collision_tie":
        b.x = x + 2
        cmd = [{"id": a.id, "path": [[x + 1, y]]}, {"id": b.id, "path": [[x + 1, y]]}]
    elif kind == "evacuate":
        grid[y, x + 1] = 4
        eng._exit_set.add((x + 1, y))
        a.coins = 4
        cmd = [{"id": a.id, "path": [[x + 1, y]]}]
    elif kind == "wall":
        grid[y, x + 2] = 1
        cmd = [{"id": a.id, "path": [[x + 1, y], [x + 2, y]]}]
    elif kind == "heal":
        b.hp = 15
        b.cheese = 2
        cmd = [{"id": b.id, "heal": 2}, {"id": a.id, "facing": "up"}]
    elif kind == "pickup":
        eng.coins[(x + 1, y)] = 4
        eng.cheese[(x + 1, y)] = 1
        cmd = [{"id": a.id, "path": [[x + 1, y]]}]
    else:
        c.hp = 20
        c.coins = 4
        c.cheese = 2
        if kind == "invalid_cd":
            b.dash_cooldown = 2
        if kind == "armor":
            c.armor = 1
        if kind == "immune":
            c.immunity_turns = 3
        if kind == "side":
            c.facing = DIR_UP
            c.hp = 100
        cmd = [{"id": b.id, "target": c.id, "path": [[c.x, c.y]]}]
    eng._recompute_observations()
    obs = eng.get_observation("hero")
    plan = {"mice": cmd}
    pos = Position(obs, SimpleNamespace(grid=grid, ox=0, oy=0), [plan], [0])
    for depth in (1, 2, 3, 4):
        units, loot = pos.debug(depth)
        eng.step({"hero": plan if depth == 1 else {"mice": []}})
        for mid, row in zip(pos.ids, units):
            m = eng._mouse_by_id[mid]
            expected = [
                m.y * grid.shape[1] + m.x,
                -1 if m.evacuated else m.hp,
                m.facing,
                m.dash_cooldown,
                m.immunity_turns,
                m.coins,
                m.cheese,
                m.armor,
                m.belt,
                m.boots,
            ]
            assert list(row) == expected, (seed, kind, depth, mid, row, expected)
        gpu = {int(p): (int(co), int(ch)) for p, co, ch, *_ in loot if co or ch}
        tiles = set(eng.coins) | set(eng.cheese) | set(eng.bags)
        ref = {}
        for q in tiles:
            bag = eng.bags.get(q)
            ref[q[1] * grid.shape[1] + q[0]] = (
                eng.coins.get(q, 0) + getattr(bag, "coins", 0),
                eng.cheese.get(q, 0) + getattr(bag, "cheese", 0),
            )
        assert gpu == ref, (kind, depth, gpu, ref)


def counterattack(seed, distance):
    eng = make_engine(seed, ("hero", "foe"), 1)
    grid = eng.maze.grid
    a = eng.teams["hero"].mice[0]
    b = eng.teams["foe"].mice[0]
    x, y = next(
        (x, y)
        for x, y in floor_cells(eng)
        if x + 5 < grid.shape[1] and np.all(grid[y, x : x + 6] == 2)
    )
    for m, px, facing in ((a, x, DIR_RIGHT), (b, x + distance, DIR_LEFT)):
        m.x, m.y, m.facing, m.hp, m.coins = px, y, facing, 20, 2
        m.in_spawn = False
        m.immunity_turns = 0
    eng.turn_no = 12
    eng._recompute_observations()
    hero = {
        "mice": [
            {
                "id": a.id,
                "target": b.id,
                "path": [[q, y] for q in range(x + 1, b.x + 1)],
            }
        ]
    }
    foe = {
        "mice": [
            {
                "id": b.id,
                "target": a.id,
                "path": [[q, y] for q in range(b.x - 1, x - 1, -1)],
            }
        ]
    }
    pos = Position(
        eng.get_observation("hero"),
        SimpleNamespace(grid=grid, ox=0, oy=0),
        [hero],
        [0],
        counterdash=2,
    )
    units, drops = pos.debug(scenario=1)
    eng.step({"hero": hero, "foe": foe})
    for m, row in zip((a, b), units):
        assert (row[0], row[1], row[3], row[5]) == (
            m.y * grid.shape[1] + m.x,
            m.hp,
            m.dash_cooldown,
            m.coins,
        )
    assert sum(drop[1] for drop in drops) >= sum(bag.coins for bag in eng.bags.values())


if __name__ == "__main__":
    kinds = (
        "collision",
        "heal",
        "pickup",
        "kill_drop",
        "armor",
        "immune",
        "side",
        "invalid_cd",
        "collision_tie",
        "wall",
        "evacuate",
    )
    for seed in range(430, 435):
        for distance in (1, 3):
            counterattack(seed, distance)
        for kind in kinds:
            check(seed, kind)
    (OUT / "parity.json").write_text(
        json.dumps(
            {
                "seeds": 5,
                "kinds": kinds,
                "turns_checked": 5 * len(kinds) * 4 + 10,
                "simultaneous_dash_checks": 10,
            },
            indent=2,
        )
    )
