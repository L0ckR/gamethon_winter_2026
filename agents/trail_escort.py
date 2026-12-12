"""Use observed maze geometry and previously walked corridors for loaded mice."""
import math

import numpy as np

from agents.red_city import RedCityAgent
from sim.constants import CELL_EXIT, CELL_VOID, CELL_WALL


class TrailEscortAgent(RedCityAgent):
    name = "trail_escort"
    DEFAULT_PARAMS = {
        **RedCityAgent.DEFAULT_PARAMS,
        "express_coins": 2, "enable_intercept": False,
        "max_loot_dist": 34, "heal_hp_threshold": 75,
        "h_weight": 2.45, "max_expansions": 90000,
    }

    def _reset_internal(self):
        super()._reset_internal()
        self._risk = None
        self._walked = None
        self._observed = None
        self._counts = np.zeros((2, 4, 4), dtype=np.int64)
        self._next_prior = 128

    def _ensure_world_grid(self, obs):
        super()._ensure_world_grid(obs)
        grid = self._world_grid
        if self._risk is None or self._risk.shape != grid.shape:
            self._risk = np.zeros(grid.shape, dtype=np.float32)
            self._walked = np.zeros(grid.shape, dtype=np.bool_)
            self._observed = np.zeros(grid.shape, dtype=np.bool_)
            for x, y in self.mem.proven_safe:
                if 0 <= x < self._W and 0 <= y < self._H:
                    self._walked[y, x] = True
        for flag, key in enumerate(("cells", "walls")):
            points = obs.get(key) or []
            if not points:
                continue
            coords = np.asarray(points, dtype=np.int32)
            xs, ys = coords[:, 0], coords[:, 1]
            new = ~self._observed[ys, xs]
            xs, ys = xs[new], ys[new]
            self._observed[ys, xs] = True
            np.add.at(self._counts[flag], (ys % 4, xs % 4), 1)
            self._risk[ys, xs] = 0.9 if not flag else 0.0
        count = self._counts.sum()
        if count >= self._next_prior:
            # Shrink sparse phase estimates toward this round's observed wall rate.
            total = self._counts.sum(axis=0)
            mean = self._counts[1].sum() / count
            wall_prob = (self._counts[1] + 20 * mean) / (total + 20)
            # Known terrain overrides the prior. Unknown cells always remain traversable.
            for y in range(4):
                for x in range(4):
                    layer = self._risk[y::4, x::4]
                    layer[grid[y::4, x::4] == CELL_VOID] = 1.0 + 5.0 * wall_prob[y, x]
            self._next_prior = count + max(128, count // 6)
        for x, y in self.mem.new_proven_safe:
            self._walked[y, x] = True
            self._risk[y, x] = 0.0
        for enemy in obs.get("enemy") or []:
            for x, y in enemy.get("walked") or []:
                if (0 <= x < self._W and 0 <= y < self._H and
                        grid[y, x] != CELL_WALL and (x, y) not in self.mem.traps):
                    self._risk[y, x] = 0.0
                    self._walked[y, x] = True
        self._squad = {m["id"]: m for m in obs.get("mice") or []}
        self._astar.traversal_cost = self._risk

    def _plan_freespace(self, mid, start, target, allow_own_spawn, center, radius,
                        hp_low_no_cap, soft_outer_r=0.0, unknown_cost_override=0.0):
        m = self._squad[mid]
        if (m["pocket"]["coins"] and not self.mem.exit_cells and
                self.mem.turn_no >= self._force_center_until.get(mid, 0)):
            r = math.dist(start, center)
            guides = []
            for other in self._squad.values():
                if other["id"] == mid:
                    continue
                pos = tuple(other["position"])
                distance = abs(pos[0] - start[0]) + abs(pos[1] - start[1])
                gain = r - math.dist(pos, center)
                if 6 <= distance <= 32 and gain >= max(5.0, 0.55 * distance):
                    guides.append((gain, pos, distance))
            for _, pos, distance in sorted(guides, reverse=True):
                path = self._local_bfs_path(start, pos, max_steps=distance+8,
                                            allow_own_spawn=allow_own_spawn,
                                            avoid_danger=True, avoid_hatches=True,
                                            allow_unknown=False)
                if path and all(self._walked[y, x] for x, y in path):
                    self._path_cache.pop(mid, None)
                    return path
        return super()._plan_freespace(mid, start, target, allow_own_spawn, center,
                                       radius, hp_low_no_cap, soft_outer_r,
                                       unknown_cost_override)
