"""Price unobserved halves of observed wall tiles while preserving manual probes."""

import numpy as np

from agents.evac_scout import WaypointScoutAgent
from sim.constants import CELL_EXIT, CELL_FLOOR, CELL_SPAWN, CELL_VOID, CELL_WALL


class WallEvidenceAgent(WaypointScoutAgent):
    name = "wall_evidence"

    def act(self, obs):
        result = super().act(obs)
        self.hit_path_guards = []
        if not self.cfg.get("avoid_recent_hit_paths") or not self.mem.recent_hit_paths:
            return result
        mice = {m["id"]: m for m in obs.get("mice") or []}
        commands = {c["id"]: c for c in result["mice"]}
        occupied = {tuple(m["position"]) for m in mice.values()}
        reserved = {tuple(c["path"][-1]) for c in commands.values() if c.get("path")}
        for mid, mouse in mice.items():
            if (
                not (mouse.get("pocket") or {}).get("coins")
                or mouse["hp"] > 75
                or (mouse.get("equipment") or {}).get("cap")
            ):
                continue
            risk = self.mem.carrier_return_risk(
                tuple(mouse["position"]), self.cfg.get("localize_ball_crossing")
            )
            # Include routes selected before the main planner, such as a follower or portal.
            command = commands.get(mid, {})
            if command.get("target"):
                continue
            path = command.get("path", [])
            nearby = [
                p
                for p in risk
                if sum(abs(v - w) for v, w in zip(p, mouse["position"]))
                <= mouse["speed"] + 2
            ]
            if not nearby:
                continue
            cut = next(
                (i for i, p in enumerate(path) if tuple(p) in risk),
                None,
            )
            event = {"id": mid, "nearby": nearby, "cut": cut}
            if self.cfg.get("localize_ball_crossing"):
                event["axis_cells"] = [
                    p for p in nearby if p in self.mem.recent_ball_crossings
                ]
            self.hit_path_guards.append(event)
            if cut is None:
                continue
            safe = path[:cut]
            while safe and (tuple(safe[-1]) in occupied or tuple(safe[-1]) in reserved):
                safe.pop()
            if safe:
                reserved.add(tuple(safe[-1]))
                command["path"] = safe
                self.mem.last_cmd_paths[mid] = list(map(tuple, safe))
            else:
                del commands[mid]
                self.mem.last_cmd_paths.pop(mid, None)
        result["mice"] = list(commands.values())
        return result

    def _rebuild_base_penalties(self, turn):
        super()._rebuild_base_penalties(turn)
        self.wall_evidence_cells = set()
        # This phase of the 2x2 tiling was observed in server rounds 49–53.
        if (self._W, self._H) != (823, 823):
            return
        for mouse in self.mem.last_obs_mice:
            x, y = mouse["position"]
            # Odd origins align the observed pairs (2k-1, 2k). Clip to full tiles.
            x0, y0 = max(1, (x - 72) // 2 * 2 - 1), max(1, (y - 72) // 2 * 2 - 1)
            x1, y1 = (
                min(self._W, (x + 72) // 2 * 2 + 1),
                min(self._H, (y + 72) // 2 * 2 + 1),
            )
            floor = self._world_grid[y0:y1, x0:x1]
            tiles = floor.reshape((y1 - y0) // 2, 2, (x1 - x0) // 2, 2)
            has_wall = (tiles == CELL_WALL).any(axis=(1, 3))
            open_tile = (
                (tiles == CELL_FLOOR) | (tiles == CELL_EXIT) | (tiles == CELL_SPAWN)
            ).any(axis=(1, 3))
            suspect = (has_wall & ~open_tile).repeat(2, axis=0).repeat(2, axis=1)
            ys, xs = np.nonzero(suspect & (floor == CELL_VOID))
            self.wall_evidence_cells.update(zip((xs + x0).tolist(), (ys + y0).tolist()))
        for x, y in self.wall_evidence_cells:
            self._set_pen(x, y, 16.0)
