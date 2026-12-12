"""Plan a cargo route against several plausible layouts of hidden hatches."""
from collections import Counter

import numpy as np
import torch

from agents.evac_scout import WaypointScoutAgent
from sim.cuda_routes import CudaRoutes, best_routes, pack_graph, untested_cells
from sim.constants import CELL_SPAWN, CELL_WALL


class CudaFrontierAgent(WaypointScoutAgent):
    name = "cuda_frontier"
    DEFAULT_PARAMS = {
        **WaypointScoutAgent.DEFAULT_PARAMS, "risk_scenarios": 16, "risk_horizon": 96,
    }

    def __init__(self, overrides=None):
        if not torch.cuda.is_available():
            raise RuntimeError("cuda_frontier requires CUDA")
        self._gpu_workspaces = {}
        super().__init__(overrides)

    def _reset_internal(self):
        super()._reset_internal()
        self._squad = []
        self._planned_turn = -1
        self._paths = {}
        self.search_stats = Counter()

    def _ensure_world_grid(self, obs):
        super()._ensure_world_grid(obs)
        self._squad = obs.get("mice") or []
        if not self._squad:
            self._paths.clear()

    def _known_prefix(self, mid, start, allow_spawn):
        path = self._paths.get(mid)
        if not path or start not in path:
            return []
        idx = path.index(start) + 1
        remaining = path[idx:]
        if not remaining:
            return []
        if any(self._world_grid[y, x] == CELL_WALL or
               (self._world_grid[y, x] == CELL_SPAWN and not allow_spawn) or
               self._world_pen[y, x] >= 35 for x, y in remaining):
            return []
        if self.mem.mouse_stuck_turns.get(mid, 0) >= 3:
            return []
        return remaining

    def _plan_batch(self, center, radius):
        turn = self.mem.turn_no
        eligible = [m for m in self._squad if m["pocket"].get("coins", 0) or
                    (m["hp"] <= 50 and not m["equipment"].get("cap", 0))]
        if not eligible:
            return
        positions = np.asarray([m["position"] for m in eligible], dtype=np.int32)
        spawn = [self._is_in_own_spawn(*m["position"], turn) for m in eligible]
        hurt = [m["hp"] <= 50 and not m["equipment"].get("cap", 0) for m in eligible]
        bounds = (self.mem.ox, self.mem.oy, self.mem.ox+self.mem.W, self.mem.oy+self.mem.H)
        graph = pack_graph(self._world_grid, self._world_pen, positions, center, radius,
                           int(self._p("risk_horizon")), spawn, hurt, bounds)
        coords, neighbors, incoming, fog, exits, roots, costs, leaves, radial = graph
        count = int(self._p("risk_scenarios"))
        n = len(eligible)
        rs = np.tile(roots, count)
        self.search_stats["gpu_batches"] += 1
        self.search_stats["gpu_queries"] += len(rs)
        cs = np.tile(costs, (count, 1))
        unknown_traps = untested_cells(coords, self._untested_pen, fog, self.mem.traps)
        unknown_traps[roots] = False
        rng = np.random.default_rng(turn + 16001)
        for scenario in range(1, count):
            hazard = (rng.random(len(coords)) < 0.0145) & unknown_traps
            for i, wounded in enumerate(hurt):
                cs[scenario*n+i, hazard] += 1e12 if wounded else 180
        shape = ((len(coords)+511)//512*512, len(rs))
        if shape not in self._gpu_workspaces:
            # Release old graph captures as the observed region grows.
            if len(self._gpu_workspaces) >= 6:
                del self._gpu_workspaces[next(iter(self._gpu_workspaces))]
            self._gpu_workspaces[shape] = CudaRoutes(*shape)
        dist, _ = self._gpu_workspaces[shape].solve(incoming, rs, cs)
        picks, objectives = best_routes(neighbors, fog, exits | (radial == 0), rs, cs,
                                        np.tile(leaves, (count, 1)), radial, dist)
        for i, mouse in enumerate(eligible):
            # Vote on the actual first step. Use a representative route with that step.
            options = [j for j in range(i, len(rs), n) if picks[j, 0] >= 0]
            if not options:
                continue
            votes = Counter(int(picks[j, 1]) for j in options)
            first = votes.most_common(1)[0][0]
            choices = sorted((j for j in options if picks[j, 1] == first), key=lambda j: objectives[j])
            j = choices[len(choices)//2]
            u = picks[j, 0]
            path = []
            while u != roots[i]:
                path.append(tuple(map(int, coords[u])))
                preds = neighbors[u]
                preds = preds[preds >= 0]
                preds = preds[(~fog[preds]) | (preds == roots[i])]
                u = preds[np.argmin(dist[j, preds])]
            path.reverse()
            self._paths[mouse["id"]] = [tuple(mouse["position"])] + path

    def _plan_freespace(self, mid, start, target, allow_own_spawn, center, radius,
                        hp_low_no_cap, soft_outer_r=0.0, unknown_cost_override=0.0):
        m = next(m for m in self._squad if m["id"] == mid)
        if (m["pocket"].get("coins", 0) or hp_low_no_cap) and (target == center or target in self.mem.exit_cells):
            path = self._known_prefix(mid, start, allow_own_spawn)
            if not path and self._planned_turn != self.mem.turn_no:
                self._planned_turn = self.mem.turn_no
                self._plan_batch(center, radius)
                path = self._known_prefix(mid, start, allow_own_spawn)
            if path:
                self.search_stats["gpu_routes_used"] += 1
                return path
        return super()._plan_freespace(mid, start, target, allow_own_spawn, center,
                                       radius, hp_low_no_cap, soft_outer_r, unknown_cost_override)
