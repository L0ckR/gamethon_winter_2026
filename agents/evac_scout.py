"""Plan toward the exit through observed corridors, choosing where to enter fog."""
import heapq
import math

import numpy as np
from numba import njit

from agents.red_city import RedCityAgent
from sim.constants import CELL_EXIT, CELL_FLOOR, CELL_SPAWN, CELL_VOID, CELL_WALL


@njit(cache=True)
def corridor_route(grid, penalties, sx, sy, tx, ty, cx, cy, radius, allow_spawn,
                   wounded, horizon, distance_weight, blocks=None, phase_cost=None,
                   walked=None, new_cell_cost=0.0, goal_distances=None, information_weight=0.0,
                   inward_radius=0.0, cell_distances=None, fog_distances=None,
                   wall_behind_probe_cost=0.0):
    """Shortest known route to the exit or a reachable exploration frontier."""
    height, width = grid.shape
    x0, y0 = max(0, sx - horizon), max(0, sy - horizon)
    x1, y1 = min(width, sx + horizon + 1), min(height, sy + horizon + 1)
    stride = x1 - x0
    size = stride * (y1 - y0)
    cost = np.full(size, np.inf)
    parent = np.full(size, -1, dtype=np.int32)
    origin = (sy - y0) * stride + sx - x0
    cost[origin] = 0.0
    queue = [(0.0, origin)]
    end = -1
    best = np.inf
    while queue:
        spent, cell = heapq.heappop(queue)
        if spent > cost[cell]:
            continue
        x, y = x0 + cell % stride, y0 + cell // stride
        if cell != origin:
            crossed = (inward_radius > 0 and grid[y, x] == CELL_FLOOR
                       and (x-cx)**2 + (y-cy)**2 <= inward_radius**2)
            if grid[y, x] == CELL_EXIT or crossed or (inward_radius == 0 and x == tx and y == ty):
                end = cell
                break
            fog = grid[y, x] == CELL_VOID
            if fog or max(abs(x - sx), abs(y - sy)) == horizon:
                remaining = math.hypot(tx - x, ty - y)
                if goal_distances is not None:
                    coarse = goal_distances[(y + 1) // 2, (x + 1) // 2]
                    if coarse >= 0:
                        remaining = 2.0 * coarse + 0.1 * remaining
                    else:
                        remaining += width + height
                if cell_distances is not None:
                    steps_to_center = cell_distances[y, x]
                    remaining = (steps_to_center if steps_to_center >= 0 else width + height)
                score = spent + distance_weight * remaining
                if fog and fog_distances is not None and fog_distances[y, x] < 0:
                    # The unknown component cannot currently continue to the center
                    # without returning to observed terrain. Keep it as a fallback.
                    score += 12.0
                if fog and information_weight:
                    # An isolated unobserved corner is less valuable than an entrance
                    # into a genuinely unmapped part of the maze.
                    unknown = 0
                    for yy in range(max(y-3, 0), min(y+4, height)):
                        for xx in range(max(x-3, 0), min(x+4, width)):
                            if grid[yy, xx] == CELL_VOID:
                                unknown += 1
                    score -= information_weight * unknown
                if score < best:
                    best, end = score, cell
                if fog:
                    continue
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = x + dx, y + dy
            if nx < x0 or nx >= x1 or ny < y0 or ny >= y1:
                continue
            terrain = grid[ny, nx]
            if terrain == CELL_WALL or (terrain == CELL_SPAWN and
                    (not allow_spawn or abs(nx - sx) + abs(ny - sy) > 8)):
                continue
            if terrain == CELL_VOID and (nx - cx)**2 + (ny - cy)**2 > radius**2:
                continue
            risk = penalties[ny, nx]
            if risk >= 99999.0 or (wounded and risk >= 180.0):
                continue
            if walked is not None and not walked[ny, nx]:
                risk += new_cell_cost
            nxt = (ny - y0) * stride + nx - x0
            if terrain == CELL_VOID and wall_behind_probe_cost and width == 823 and height == 823:
                ax, ay = nx + dx, ny + dy
                if 0 <= ax < width and 0 <= ay < height and grid[ay, ax] == CELL_WALL:
                    bx, by = (nx + 1) // 2 * 2 - 1, (ny + 1) // 2 * 2 - 1
                    if 0 <= bx < width - 1 and 0 <= by < height - 1:
                        if (grid[by, bx] == CELL_FLOOR or grid[by, bx+1] == CELL_FLOOR or
                                grid[by+1, bx] == CELL_FLOOR or grid[by+1, bx+1] == CELL_FLOOR):
                            risk += wall_behind_probe_cost
            if terrain == CELL_VOID and blocks is not None and phase_cost is not None:
                evidence = blocks[(ny + 1) // 2, (nx + 1) // 2]
                if evidence == 2:
                    risk += 10.0
                elif evidence != 1:
                    risk += phase_cost[ny % 4, nx % 4]
            new_cost = spent + 1.0 + risk
            if new_cost < cost[nxt]:
                cost[nxt] = new_cost
                parent[nxt] = cell
                heapq.heappush(queue, (new_cost, nxt))
    path = [(0, 0) for _ in range(0)]
    while end != -1 and end != origin:
        path.append((x0 + end % stride, y0 + end // stride))
        end = parent[end]
    path.reverse()
    return path


class EvacScoutAgent(RedCityAgent):
    name = "evac_scout"
    DEFAULT_PARAMS = {
        **RedCityAgent.DEFAULT_PARAMS,
        "express_coins": 1,
        "max_loot_dist": 26,
        "enable_intercept": False,
        "heal_hp_threshold": 75,
        "frontier_horizon": 42,
        "frontier_weight": 2.4,
    }

    _block_costs = None
    _phase_costs = None

    def _plan_freespace(self, mid, start, target, allow_own_spawn, center, radius,
                        hp_low_no_cap, soft_outer_r=0.0, unknown_cost_override=0.0):
        path = corridor_route(
            self._world_grid, self._world_pen, *start, *target, *center, radius,
            allow_own_spawn, hp_low_no_cap, int(self._p("frontier_horizon")),
            float(self._p("frontier_weight")), self._block_costs, self._phase_costs,
            wall_behind_probe_cost=self.cfg.get("wall_behind_probe_cost", 0.0),
        )
        if path:
            return path
        return super()._plan_freespace(mid, start, target, allow_own_spawn, center,
                                       radius, hp_low_no_cap, soft_outer_r,
                                       unknown_cost_override)

class WaypointScoutAgent(EvacScoutAgent):
    """Keep the chosen corridor through a cycle in the moving search window."""

    name = "waypoint_scout"
    DEFAULT_PARAMS = {
        **EvacScoutAgent.DEFAULT_PARAMS,
        "commit_all_frontiers": False, "recovery_horizon": 84,
    }

    def _reset_internal(self):
        super()._reset_internal()
        self._commitments = {}
        self._recovery_until = {}

    def _ensure_world_grid(self, obs):
        super()._ensure_world_grid(obs)
        if not obs.get("mice"):
            self._commitments.clear()
            self._recovery_until.clear()

    def _plan_freespace(self, mid, start, target, allow_own_spawn, center, radius,
                        hp_low_no_cap, soft_outer_r=0.0, unknown_cost_override=0.0):
        recent = self._recent_pos.get(mid, ())
        turn = self.mem.turn_no
        cycling = sum(pos == start for pos in list(recent)[-8:]) >= 3
        if cycling:
            self._recovery_until[mid] = turn + 20
        committed = self._commitments.pop(mid, None)
        if committed is not None:
            goal, path, expiry = committed
            if goal == target and turn <= expiry and start in path:
                tail = path[path.index(start) + 1:]
                blocked = any(
                    self._world_grid[y, x] == CELL_WALL or
                    (self._world_grid[y, x] == CELL_SPAWN and not allow_own_spawn) or
                    self._world_pen[y, x] >= 35.0 or
                    (x, y) in getattr(self, "wall_evidence_cells", ())
                    for x, y in tail
                )
                if tail and not blocked and self.mem.mouse_stuck_turns.get(mid, 0) < 3:
                    self._commitments[mid] = goal, [start] + tail, expiry
                    return tail
        if self._p("commit_all_frontiers") or turn < self._recovery_until.get(mid, 0):
            horizon = int(self._p("recovery_horizon")) or max(self._W, self._H)
            path = corridor_route(
                self._world_grid, self._world_pen, *start, *target, *center, radius,
                allow_own_spawn, hp_low_no_cap, horizon,
                float(self._p("frontier_weight")), self._block_costs, self._phase_costs,
                wall_behind_probe_cost=self.cfg.get("wall_behind_probe_cost", 0.0),
            )
            if path:
                self._commitments[mid] = target, [start] + path, turn + 5 + len(path) // 2
                return path
        return super()._plan_freespace(mid, start, target, allow_own_spawn, center,
                                       radius, hp_low_no_cap, soft_outer_r,
                                       unknown_cost_override)


class PortalScoutAgent(WaypointScoutAgent):
    """Try a previously observed teleport when the explored approach ends in a cul-de-sac."""

    name = "portal_scout"

    def _reset_internal(self):
        super()._reset_internal()
        self._inner_floor = math.inf
        self._last_gain = 0
        self._attempts = {}
        self._trying = {}
        self._resume_after = {}

    def _ensure_world_grid(self, obs):
        super()._ensure_world_grid(obs)
        turn = self.mem.turn_no
        cx, cy = self._W // 2, self._H // 2
        if math.isinf(self._inner_floor):
            ys, xs = np.nonzero(self._world_grid == CELL_FLOOR)
            if xs.size:
                self._inner_floor = float(np.hypot(xs-cx, ys-cy).min())
                self._last_gain = turn if turn < 30 else turn - 30
        points = obs.get("cells") or []
        if points:
            p = np.asarray(points)
            r = float(np.hypot(p[:, 0]-cx, p[:, 1]-cy).min())
            if r < self._inner_floor - 1:
                self._inner_floor = r
                self._last_gain = turn
        for move in obs.get("moves") or []:
            mid = move["mouseId"]
            if move.get("reason") == "teleport" and mid in self._trying:
                portal = self._trying.pop(mid)
                self._attempts[portal] = self._attempts.get(portal, 0) + 1
                self._resume_after[mid] = turn + 8
        self._cargo = {m["id"]: m["pocket"].get("coins", 0) for m in obs.get("mice") or []}

    def _plan_freespace(self, mid, start, target, allow_own_spawn, center, radius,
                        hp_low_no_cap, soft_outer_r=0.0, unknown_cost_override=0.0):
        turn = self.mem.turn_no
        if (self._cargo.get(mid) and not self.mem.exit_cells and turn - self._last_gain >= 24
                and turn >= self._resume_after.get(mid, 0) and math.dist(start, center) < self._inner_floor + 90):
            candidates = []
            for p, (kind, active_from) in self.mem.traps.items():
                if (kind != "teleport" or self._attempts.get(p, 0) >= 10 or
                        math.dist(p, center) > self._inner_floor + 9 or math.dist(start, p) > 85):
                    continue
                inside = 0
                for dy in range(-10, 11):
                    for dx in range(-10, 11):
                        x, y = p[0] + dx, p[1] + dy
                        if (dx*dx + dy*dy <= 100 and 0 <= x < self._W and 0 <= y < self._H and
                                self._world_grid[y, x] == CELL_VOID and
                                math.hypot(x-center[0], y-center[1]) < self._inner_floor - 1):
                            inside += 1
                if inside >= 8:
                    candidates.append((inside / (10 + math.dist(start, p)), p, active_from))
            for _, p, active_from in sorted(candidates, reverse=True):
                if start == p:
                    self._trying[mid] = p
                    return []
                path = corridor_route(self._world_grid, self._world_pen, *start, *p, *center,
                                      radius, allow_own_spawn, hp_low_no_cap, max(self._W, self._H),
                                      float(self._p("frontier_weight")))
                if path and path[-1] == p:
                    self._trying[mid] = p
                    return path if turn >= active_from else path[:-1]
        self._trying.pop(mid, None)
        return super()._plan_freespace(mid, start, target, allow_own_spawn, center,
                                       radius, hp_low_no_cap, soft_outer_r, unknown_cost_override)


class TileScoutAgent(EvacScoutAgent):
    name = "tile_scout"

    def _reset_internal(self):
        super()._reset_internal()
        self._tile_seen = None
        self._block_costs = self._phase_costs = None
        self._phase_counts = np.zeros((2, 4, 4), dtype=np.int64)
        self._correct = self._predictions = 0

    def _ensure_world_grid(self, obs):
        super()._ensure_world_grid(obs)
        if self._tile_seen is None or self._tile_seen.shape != self._world_grid.shape:
            self._tile_seen = np.zeros(self._world_grid.shape, dtype=np.bool_)
            self._blocks = np.zeros((self._H // 2 + 1, self._W // 2 + 1), dtype=np.uint8)
        updates = []
        for flag, key in enumerate(("cells", "walls")):
            points = obs.get(key) or []
            if not points:
                continue
            xs, ys = np.asarray(points, dtype=np.int32).T
            fresh = ~self._tile_seen[ys, xs]
            xs, ys = xs[fresh], ys[fresh]
            bx, by = (xs + 1) // 2, (ys + 1) // 2
            old = self._blocks[by, bx]
            label = flag + 1
            self._correct += np.count_nonzero(old == label)
            self._predictions += np.count_nonzero((old == 1) | (old == 2))
            self._tile_seen[ys, xs] = True
            np.add.at(self._phase_counts[flag], (ys % 4, xs % 4), 1)
            updates.append((by, bx, label))
        # Score predictions before incorporating any cell from the same observation.
        for by, bx, label in updates:
            np.bitwise_or.at(self._blocks, (by, bx), label)
        if self._predictions >= 32 and self._correct >= 0.78 * self._predictions:
            totals = self._phase_counts.sum(axis=0)
            wall_rate = self._phase_counts[1].sum() / totals.sum()
            self._phase_costs = (5 * (self._phase_counts[1] + 8 * wall_rate) /
                                 (totals + 8)).astype(np.float32)
            self._block_costs = self._blocks
        else:
            self._block_costs = self._phase_costs = None


def update_walked(agent, walked, obs):
    """Maintain guide route evidence from observed movement in the public arena."""
    if walked is None or walked.shape != agent._world_grid.shape:
        walked = np.zeros_like(agent._world_grid, dtype=np.bool_)
        crossed = agent.mem.proven_safe
    else:
        crossed = agent.mem.new_proven_safe
    for x, y in crossed:
        if 0 <= x < agent._W and 0 <= y < agent._H:
            walked[y, x] = True
    for enemy in obs.get("enemy") or []:
        # A triggered hatch or teleport can stop a mouse on its last step.
        for x, y in (enemy.get("walked") or [])[:-1]:
            if 0 <= x < agent._W and 0 <= y < agent._H:
                walked[y, x] = True
    for x, y in agent.mem.traps:
        if 0 <= x < agent._W and 0 <= y < agent._H:
            walked[y, x] = False
    return walked


class ColumnScoutAgent(TileScoutAgent):
    """Keep loaded or wounded mice on routes already crossed by a scout."""

    name = "column_scout"
    DEFAULT_PARAMS = {
        **TileScoutAgent.DEFAULT_PARAMS, "ally_path_penalty": 0.0,
        "single_guide": False,
    }

    def _reset_internal(self):
        super()._reset_internal()
        self._walked = None
        self._guide = None

    def _ensure_world_grid(self, obs):
        super()._ensure_world_grid(obs)
        self._walked = update_walked(self, self._walked, obs)
        self._squad = {m["id"]: m for m in obs.get("mice") or []}
        if self._p("single_guide") and self._squad:
            cx, cy = self._W // 2, self._H // 2
            def scout_score(mouse):
                pocket = mouse.get("pocket") or {}
                equipment = mouse.get("equipment") or {}
                survival = mouse.get("hp", 100) / 50 + pocket.get("cheese", 0) + equipment.get("cap", 0)
                return (8 * min(4, survival) - math.dist(mouse["position"], (cx, cy))
                        - 12 * min(2, pocket.get("coins", 0))
                        + 10 * (mouse["id"] == self._guide)
                        - 5 * min(4, self.mem.mouse_stuck_turns.get(mouse["id"], 0)))

            self._guide = max(self._squad.values(), key=scout_score)["id"]

    def _plan_freespace(self, mid, start, target, allow_own_spawn, center, radius,
                        hp_low_no_cap, soft_outer_r=0.0, unknown_cost_override=0.0):
        mouse = self._squad[mid]
        coins = (mouse.get("pocket") or {}).get("coins", 0)
        vulnerable = coins > 0 or hp_low_no_cap
        horizon = int(self._p("frontier_horizon"))
        weight = float(self._p("frontier_weight"))

        def route(goal, exposure):
            return corridor_route(
                self._world_grid, self._world_pen, *start, *goal, *center, radius,
                allow_own_spawn, hp_low_no_cap, horizon, weight, self._block_costs,
                self._phase_costs, self._walked, exposure,
            )

        distance = math.dist(start, target)
        single = self._p("single_guide")
        follow = (mid != self._guide) if single else vulnerable
        if follow and distance > 30 and self.mem.mouse_stuck_turns.get(mid, 0) < 3:
            guides = []
            for partner in self._squad.values():
                if single and partner["id"] != self._guide:
                    continue
                pos = tuple(partner["position"])
                gap = abs(pos[0] - start[0]) + abs(pos[1] - start[1])
                gain = distance - math.dist(pos, target)
                if single and 1 <= gap <= 28 and gain >= -2:
                    guides.append((gain, gap, pos))
                elif not single and 3 <= gap <= 30 and gain >= max(2.5, 0.45 * gap):
                    guides.append((gain, gap, pos))
            for _, gap, pos in sorted(guides, reverse=True):
                path = route(pos, 1.8)
                if path and path[-1] == pos and len(path) <= gap + 7:
                    if sum(not self._walked[y, x] for x, y in path) <= 2:
                        return path
        path = route(target, 0.85 if vulnerable else 0.2)
        if path:
            return path
        return super()._plan_freespace(mid, start, target, allow_own_spawn, center,
                                       radius, hp_low_no_cap, soft_outer_r,
                                       unknown_cost_override)

class VerifiedSteps:
    """Preserve the selected waypoint while comparing approaches on walked floor."""

    def _reset_internal(self):
        super()._reset_internal()
        self._walked = None
        self._mice_at = {}

    def _ensure_world_grid(self, obs):
        super()._ensure_world_grid(obs)
        self.verified_detours = []
        self._walked = update_walked(self, self._walked, obs)
        self._mice_at = {tuple(m["position"]): m for m in obs.get("mice") or []}

    def _step_from_path(self, start, full_path, speed, allow_own_spawn, reserved_ends,
                        carrier_threat_cells=None, prefer_facing_vec=None):
        mouse = self._mice_at.get(start, {})
        equipment = mouse.get("equipment") or {}
        pocket = mouse.get("pocket") or {}
        vulnerable = mouse.get("hp", 100) <= 75 or pocket.get("coins", 0) > 0
        if full_path and vulnerable and not equipment.get("cap") and start not in self._ball_danger:
            leg = full_path[:speed]
            exposure = sum(not self._walked[y, x] for x, y in leg)
            if exposure >= 2:
                cx, cy, radius = self._get_center_radius()
                alternative = corridor_route(
                    self._world_grid, self._world_pen, *start, *leg[-1], cx, cy, radius,
                    allow_own_spawn, mouse.get("hp", 100) <= 50, speed+5, 2.4,
                    walked=self._walked, new_cell_cost=3.0,
                )
                if (alternative and alternative[-1] == leg[-1] and len(alternative) <= len(leg)+5
                        and not any(p in self.mem.traps or p in self._ball_danger for p in alternative)
                        and len(alternative)+3*sum(not self._walked[y,x] for x,y in alternative)
                        < len(leg)+3*exposure):
                    self.verified_detours.append({
                        "turn": self.mem.turn_no, "id": mouse["id"],
                        "original": [[int(x), int(y)] for x,y in leg],
                        "alternative": [[int(x), int(y)] for x,y in alternative], "new_before": int(exposure),
                        "new_after": sum(int(not self._walked[y,x]) for x,y in alternative),
                    })
                    full_path = alternative + full_path[len(leg):]
        return super()._step_from_path(start, full_path, speed, allow_own_spawn, reserved_ends,
                                       carrier_threat_cells, prefer_facing_vec)


class VerifiedRouteAgent(VerifiedSteps, WaypointScoutAgent):
    name = "verified_route"
