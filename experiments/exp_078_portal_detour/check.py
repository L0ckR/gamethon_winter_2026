"""Compare a long corridor return, a nearby doorway and an inactive teleport."""

import json
import math
import random
from pathlib import Path

import numpy as np

from agents.archetypes import create_agent
from agents.portal_detour import portal_detour
from experiments.exp_059_evac_scout.evaluate import VARIANTS
from sim.constants import CELL_EXIT, CELL_FLOOR, CELL_WALL, DIR_VEC, TELEPORT_RADIUS
from sim.maze_gen import ball_lane, generate_maze, random_maze_config
from sim.pathfinder import bfs_distance_field


def lanes():
    rows = []
    for seed, scale in [(31, "small"), (32, "medium"), (33, "server_calibrated_full")]:
        cfg = random_maze_config(random.Random(seed), scale)
        maze = generate_maze(cfg, seed)
        occupied = set()
        traps = set(maze.hatches + maze.teleports)
        for x, y, d in maze.balls:
            segment = set(ball_lane(maze.grid, x, y, *DIR_VEC[d]))
            assert not (segment & (traps | occupied))
            occupied.update(segment)
        assert maze.balls
        rows.append(
            {
                "seed": seed,
                "balls": len(maze.balls),
                "target": cfg.num_balls,
                "cells": len(occupied),
                "stationary": len(traps),
            }
        )
    return rows


def lane_memory():
    agent = create_agent(*VARIANTS["portal_only"])
    obs = {
        "roundId": "first",
        "size": [32, 32],
        "cells": [[9, 10], [10, 10], [11, 10], [10, 11], [14, 10]],
        "walls": [[8, 10]],
        "traps": [{"type": "ball", "position": [10, 10], "facing": "right"}],
    }
    agent._ensure_world_grid(obs)
    assert agent._confirmed_ball_floor == {(9, 10), (10, 10), (11, 10)}
    assert not agent.mem.proven_safe
    obs.update(cells=[[12, 10]], walls=[[13, 10]], traps=[])
    agent._ensure_world_grid(obs)
    assert (12, 10) in agent._confirmed_ball_floor and (
        14,
        10,
    ) not in agent._confirmed_ball_floor
    assert (10, 11) not in agent._confirmed_ball_floor
    agent._ensure_world_grid({"roundId": "second", "size": [32, 32]})
    assert not agent._confirmed_ball_floor
    return {
        "extension_after_fog": True,
        "stops_at_wall": True,
        "side_corridor_unconfirmed": True,
        "cleared_next_round": True,
    }


def shortcut():
    a = create_agent(*VARIANTS["portal_detour"])
    g = np.full((120, 120), CELL_WALL, dtype=np.uint8)
    g[18:51, 49:51] = CELL_FLOOR
    g[18:20, 49:60] = CELL_FLOOR
    g[18:60, 53:70] = CELL_FLOOR
    g[49, 62] = CELL_EXIT
    start = (50, 50)
    portal = (49, 50)
    target = (62, 49)
    mouse = {"id": "scout", "position": start, "hp": 100, "speed": 8}
    a._world_grid = g
    a._world_pen = np.zeros(g.shape, dtype=np.float32)
    a._H, a._W = g.shape
    a.mem.traps = {portal: ("teleport", 0)}
    a.mem.turn_no = 40
    # Exact remaining turns on this fully known maze, over every legal landing.
    walkable = ((g == CELL_FLOOR) | (g == CELL_EXIT)).astype(np.uint8)
    distance = bfs_distance_field(
        walkable, np.array([target[0]]), np.array([target[1]])
    )
    walking_turns = math.ceil(int(distance[start[1], start[0]]) / mouse["speed"])
    via_portal = [
        1 + math.ceil(int(distance[y, x]) / mouse["speed"])
        for y, x in zip(*np.where(g == CELL_FLOOR))
        if (x, y) != portal and math.dist((x, y), portal) <= TELEPORT_RADIUS
    ]
    benchmark = {
        "walking_turns": walking_turns,
        "landing_cells": len(via_portal),
        "mean_turns_via_portal": round(sum(via_portal) / len(via_portal), 2),
        "better": sum(t < walking_turns for t in via_portal),
        "equal": sum(t == walking_turns for t in via_portal),
        "worse": sum(t > walking_turns for t in via_portal),
    }
    assert benchmark["mean_turns_via_portal"] < walking_turns
    got = portal_detour(a, mouse, target, set(), set(), False)
    assert got == [portal], got
    assert not portal_detour(a, mouse, target, set(), set(), False)
    a._portal_retry_after.clear()
    a.mem.traps[portal] = ("teleport", 41)
    assert not portal_detour(a, mouse, target, set(), set(), False)
    a.mem.turn_no = 41
    a._ball_danger = {portal}
    assert not portal_detour(a, mouse, target, set(), set(), False)
    a._ball_danger.clear()
    a.mem.temp_blocked[portal] = 45
    assert not portal_detour(a, mouse, target, set(), set(), False)
    a.mem.temp_blocked.clear()
    assert not portal_detour(a, mouse, target, {portal}, set(), False)
    assert not portal_detour(a, mouse, target, set(), {portal}, False)
    g[18:20, 51:53] = CELL_WALL
    a.cfg["portal_requires_known_walk"] = True
    assert not portal_detour(a, mouse, target, set(), set(), False)
    a.cfg["portal_requires_known_walk"] = False
    assert portal_detour(a, mouse, target, set(), set(), False) == [portal]
    a._portal_retry_after.clear()
    g[49, 50:54] = CELL_FLOOR
    assert not portal_detour(a, mouse, target, set(), set(), False)
    return {
        "long_way": got,
        "exact_detour": benchmark,
        "short_way": [],
        "inactive": [],
        "immediate_repeat": [],
        "swept_by_ball": [],
    }


if __name__ == "__main__":
    data = {"maps": lanes(), "memory": lane_memory(), "decision": shortcut()}
    (Path(__file__).parent / "rules.json").write_text(json.dumps(data, indent=2))
    print(data)
