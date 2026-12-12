"""During a delivery stall, rank reachable frontiers against the observed walls."""

import math
import numpy as np

from agents.evac_scout import corridor_route
from agents.ring_passage import VerifiedRingAgent
from sim.constants import CELL_SPAWN, CELL_VOID, CELL_WALL
from sim.pathfinder import bfs_distance_field


class FrontierRecoveryAgent(VerifiedRingAgent):
    name = "delivery_frontier"
    DEFAULT_PARAMS = {**VerifiedRingAgent.DEFAULT_PARAMS, "frontier_recovery": True}

    def _reset_internal(self):
        super()._reset_internal()
        self._distance_key = None
        self.recovery_choices = []

    def act(self, obs):
        self.recovery_choices = []
        command = super().act(obs)
        if self.cfg.get("one_turn_coin") and obs.get("coins") and not command.get("recall"):
            self._collect_visible_coin(obs, command)
        return command

    def _collect_visible_coin(self, obs, command):
        visible = {tuple(c["position"] if isinstance(c, dict) else c[:2]) for c in obs["coins"]}
        routes = {c["id"]: list(map(tuple, c["path"])) for c in command["mice"] if c.get("path")}
        targets = visible - {p[-1] for p in routes.values()}
        if not targets:
            return
        allies = {m["id"]: m for m in obs.get("mice") or []}
        occupied = {tuple(m["position"]) for m in [*allies.values(), *(obs.get("enemy") or [])]}
        hazards = self._ball_danger | self.mem.traps.keys() | self.mem.temp_blocked.keys()
        threats = self.mem.build_enemy_dash_threats()
        best = None
        for order in command["mice"]:
            mid = order["id"]
            m = allies[mid]
            reason = self.navigation_choices.get(mid, {}).get("reason")
            if reason not in ("follow", "group_frontier", "toward_exit") or mid not in routes:
                continue
            start = tuple(m["position"])
            end = routes[mid][-1]
            if (m["hp"] < 75 or m["pocket"]["coins"] or start in hazards or start in threats
                    or end in self.mem.exit_cells or end in self.mem.cheese or end in self.mem.bags
                    or end in self.mem.caps or end in self.mem.boots or order.get("target")):
                continue
            for target in sorted(targets):
                if target in occupied or target in hazards or target in threats:
                    continue
                path = self._local_bfs_path(start, target, m["speed"],
                                            allow_own_spawn=self._is_in_own_spawn(*start, self.mem.turn_no),
                                            avoid_teleports=True)
                if not path or any(p in hazards or p in occupied or p in self.mem.forbidden_cells for p in path):
                    continue
                if any(not set(path).isdisjoint(other) for other_id, other in routes.items() if other_id != mid):
                    continue
                key = len(path), mid, target
                if best is None or key < best[0]:
                    best = key, order, path
        if best:
            (_, mid, target), order, path = best
            order["path"] = [list(p) for p in path]
            self.mem.last_cmd_paths[mid] = path
            self.navigation_choices[mid] = dict(turn=self.mem.turn_no, reason="one_turn_coin", goal=target)

    def _plan_delivery_recovery(
        self,
        mid,
        start,
        target,
        allow_own_spawn,
        center,
        radius,
        hp_low_no_cap,
        soft_outer_r=0.0,
        unknown_cost_override=0.0,
    ):
        if self.mem.exit_cells or math.dist(target, center) > 8:
            return super()._plan_delivery_recovery(
                mid,
                start,
                target,
                allow_own_spawn,
                center,
                radius,
                hp_low_no_cap,
                soft_outer_r,
                unknown_cost_override,
            )
        grid = self._world_grid
        tx, ty = target
        key = self.mem.turn_no, tx, ty, allow_own_spawn
        if key != self._distance_key:
            possible = grid != CELL_WALL
            if not allow_own_spawn:
                possible &= grid != CELL_SPAWN
            xs, ys = np.array([tx]), np.array([ty])
            self._distance = bfs_distance_field(possible, xs, ys)
            self._fog_distance = (
                bfs_distance_field(grid == CELL_VOID, xs, ys)
                if grid[ty, tx] == CELL_VOID
                else None
            )
            self._distance_key = key
        path = corridor_route(
            grid,
            self._world_pen,
            *start,
            tx,
            ty,
            *center,
            radius,
            allow_own_spawn,
            hp_low_no_cap,
            96,
            2.4,
            self._block_costs,
            self._phase_costs,
            information_weight=0.35,
            cell_distances=self._distance,
            fog_distances=self._fog_distance,
            wall_behind_probe_cost=self.cfg.get("wall_behind_probe_cost", 0.0),
        )
        if path:
            ex, ey = path[-1]
            self.recovery_choices.append(
                {
                    "turn": self.mem.turn_no,
                    "id": mid,
                    "start": start,
                    "endpoint": [ex, ey],
                    "steps_to_center": int(self._distance[start[1], start[0]]),
                    "endpoint_steps_to_center": int(self._distance[ey, ex]),
                    "route_steps": len(path),
                    "fog_connected": (
                        bool(self._fog_distance[ey, ex] >= 0)
                        if self._fog_distance is not None and grid[ey, ex] == CELL_VOID
                        else None
                    ),
                }
            )
            return path
        return super()._plan_freespace(
            mid,
            start,
            target,
            allow_own_spawn,
            center,
            radius,
            hp_low_no_cap,
            soft_outer_r,
            unknown_cost_override,
        )
