"""Find a traversable entrance to the middle ring from the observed maze."""

import math

from agents.evac_scout import VerifiedSteps, corridor_route
from agents.wall_evidence import WallEvidenceAgent
from sim.constants import CELL_FLOOR


class RingPassageAgent(WallEvidenceAgent):
    name = "ring_passage"

    def _reset_internal(self):
        super()._reset_internal()
        self._ring_search = {}
        self.ring_choices = []

    def act(self, obs):
        self.ring_choices = []
        live = {m["id"] for m in obs.get("mice") or []}
        self._ring_search = {
            mid: state for mid, state in self._ring_search.items() if mid in live
        }
        return super().act(obs)

    def _plan_freespace(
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
        distance = math.dist(start, center)
        if (
            (self._W, self._H) == (823, 823)
            and 192 < distance <= 230
            and math.dist(target, center) <= 8
            and not self.mem.exit_cells
        ):
            path = self._ring_route(mid, start, center, radius, distance, hp_low_no_cap)
            if path:
                return path
        else:
            self._ring_search.pop(mid, None)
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

    def _ring_route(self, mid, start, center, radius, distance, wounded):
        turn = self.mem.turn_no
        angle = math.atan2(start[1] - center[1], start[0] - center[0])
        state = self._ring_search.get(mid)
        if state is None or turn - state["last"] > 15:
            group = self._groups.members.get(mid, 0) if self._groups else 0
            state = {
                "side": -1 if group < 0 else 1,
                "best": distance,
                "gain": turn,
                "sweeping": False,
                "inner": False,
                "angle": angle,
                "advanced": turn,
            }
            self._ring_search[mid] = state
        state["last"] = turn
        if distance <= 200.5:
            state["inner"] = True
        elif distance > 214:
            state["inner"] = False
        goal_radius = 192 if state["inner"] else 199.5
        if distance < state["best"] - 3:
            state.update(best=distance, gain=turn, sweeping=False)
        if turn - state["gain"] >= 7:
            if not state["sweeping"]:
                state.update(sweeping=True, angle=angle, advanced=turn)
            delta = math.remainder(angle - state["angle"], math.tau)
            if state["side"] * delta * distance > 5:
                state.update(angle=angle, advanced=turn)
            elif turn - state["advanced"] >= 14:
                state.update(side=-state["side"], angle=angle, advanced=turn)
        bearing = angle + (state["side"] * 0.19 if state["sweeping"] else 0.0)
        tx = round(center[0] + goal_radius * math.cos(bearing))
        ty = round(center[1] + goal_radius * math.sin(bearing))
        # A known connected crossing on either side takes priority over a fog probe.
        path = corridor_route(
            self._world_grid,
            self._world_pen,
            *start,
            tx,
            ty,
            *center,
            radius,
            False,
            wounded,
            76,
            2.8,
            self._block_costs,
            self._phase_costs,
            information_weight=0.22,
            inward_radius=goal_radius,
            wall_behind_probe_cost=self.cfg.get("wall_behind_probe_cost", 0.0),
        )
        if path:
            end = path[-1]
            self.ring_choices.append(
                {
                    "turn": turn,
                    "id": mid,
                    "start": start,
                    "goal_radius": goal_radius,
                    "waypoint": end,
                    "known_crossing": bool(
                        math.dist(end, center) <= goal_radius
                        and self._world_grid[end[1], end[0]] == CELL_FLOOR
                    ),
                    "sweep": state["side"] if state["sweeping"] else 0,
                }
            )
        return path


class VerifiedRingAgent(VerifiedSteps, RingPassageAgent):
    name = "verified_ring"
