"""Use the observed maze on the far side of the fog when choosing the next frontier."""
import math

import numpy as np
from numba import njit

from agents.evac_scout import WaypointScoutAgent, corridor_route
from sim.constants import CELL_EXIT, CELL_FLOOR, CELL_SPAWN, CELL_WALL
from sim.pathfinder import bfs_distance_field


@njit(cache=True)
def coarse_passages(grid):
    # Room lanes on server maps align at (2i-1, 2i). This field guides the
    # search. Only the fine map authorizes steps, so a partially blocked tile
    # cannot authorize a move through an observed wall or a foreign spawn.
    height, width = grid.shape
    rows, cols = height // 2 + 1, width // 2 + 1
    opened = np.zeros((rows, cols), dtype=np.uint8)
    blocked = np.zeros((rows, cols), dtype=np.uint8)
    for y in range(height):
        for x in range(width):
            terrain = grid[y, x]
            j,i = (y+1)//2, (x+1)//2
            if terrain == CELL_FLOOR or terrain == CELL_EXIT:
                opened[j,i] = 1
            elif terrain == CELL_WALL or terrain == CELL_SPAWN:
                blocked[j,i] = 1
    return (opened | (1 - blocked)).astype(np.uint8)


class MazeDistanceAgent(WaypointScoutAgent):
    name = "maze_distance"

    def _reset_internal(self):
        super()._reset_internal()
        self._distance_key = None
        self._goal_distances = None

    def _plan_freespace(self, mid, start, target, allow_own_spawn, center, radius,
                        hp_low_no_cap, soft_outer_r=0.0, unknown_cost_override=0.0):
        if math.dist(target, center) <= 8:
            # One field per target and four turns, shared among the mice.
            key = (tuple(target), self.mem.turn_no // 4, self._world_grid.shape)
            if key != self._distance_key:
                passages = coarse_passages(self._world_grid)
                gx,gy = (target[0]+1)//2, (target[1]+1)//2
                self._goal_distances = bfs_distance_field(passages, np.array([gx]), np.array([gy]))
                self._distance_key = key
            path = corridor_route(
                self._world_grid, self._world_pen, *start, *target, *center, radius,
                allow_own_spawn, hp_low_no_cap, 70, float(self._p("frontier_weight")),
                goal_distances=self._goal_distances, information_weight=float(self.cfg.get("frontier_information", 0)),
            )
            if path:
                return path
        return super()._plan_freespace(mid, start, target, allow_own_spawn, center, radius,
                                       hp_low_no_cap, soft_outer_r, unknown_cost_override)
