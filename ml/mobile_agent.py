"""Per-mouse PPO with local exploration when a macro action yields no movement."""
from collections import Counter
import zlib

from ml.neural_agent import NeuralTransformerAgent
from sim.constants import CELL_EXIT, CELL_FLOOR, CELL_SPAWN, mouse_speed


class MobileSoloAgent(NeuralTransformerAgent):
    def __init__(self, ckpt_path, params=None):
        super().__init__(ckpt_path, {**(params or {}), "independent": True})
        self.visits = {}

    def act(self, obs):
        if self.mem.round_id != obs.get("roundId"):
            self.visits.clear()
        self.fallback_ids = set()
        cmd = super().act(obs)
        by_id = {c["id"]: c for c in cmd["mice"]}
        mice = obs.get("mice") or []
        self.visits = {m["id"]: self.visits.get(m["id"], Counter()) for m in mice}
        for m in mice:
            mid = m["id"]
            start = tuple(m["position"])
            visits = self.visits[mid]
            visits[start] += 1
            if mid in self.pickup_wait_ids:
                continue
            prev = by_id.get(mid, {})
            if (self.params.get("genetic_moves") and visits[start] >= 3
                    and not prev.get("heal") and not prev.get("target")):
                from ml.genetic_moves import choose_path
                path = choose_path(self.mem, m, visits)
                if path:
                    self.fallback_ids.add(mid)
                    by_id[mid] = {"id":mid,"path":path}
                    self.mem.last_cmd_paths[mid] = path
                    continue
            if prev.get("path") or prev.get("heal") or (prev.get("facing") and prev["facing"] != m.get("facing")):
                continue
            directions = [(1, 0), (0, 1), (-1, 0), (0, -1)]
            k = zlib.crc32(str(mid).encode()) % 4
            directions = directions[k:] + directions[:k]
            path = []
            seen = {start}
            x, y = start
            for _ in range(mouse_speed(m)):
                options = []
                for dx, dy in directions:
                    p = (x + dx, y + dy)
                    if p in seen or p in self.mem.forbidden_cells or p in self.mem.ball_danger_cells or p in self.mem.temp_blocked:
                        continue
                    if p in self.mem.traps or self.mem.get_cell(*p) not in (CELL_FLOOR, CELL_EXIT, CELL_SPAWN):
                        continue
                    options.append(p)
                if not options:
                    break
                x, y = min(options, key=lambda p: (visits[p], self.mem.exit_distance(*p) if m.get("pocket", {}).get("coins") else 0))
                path.append([x, y])
                seen.add((x, y))
            if path:
                self.fallback_ids.add(mid)
                by_id[mid] = {"id": mid, "path": path}
                self.mem.last_cmd_paths[mid] = list(map(tuple, path))
        cmd["mice"] = list(by_id.values())
        if self.params.get("coordinate_paths") and len(mice) > 1:
            from agents.squad_paths import coordinate_paths
            cmd["mice"] = coordinate_paths(obs, cmd["mice"], self.mem, self.visits)
            self.fallback_ids.update(c["id"] for c in cmd["mice"] if c != by_id.get(c["id"]))
            self.mem.last_cmd_paths = {c["id"]: c["path"] for c in cmd["mice"] if c.get("path")}
        return cmd


from agents.solo_beam import SoloBeamAgent


class HistoryBCAgent(SoloBeamAgent):
    name = "solo_history_bc"

    def __init__(self, params):
        super().__init__(params)
        self.prototype = MobileSoloAgent(params["ckpt"], params)

    def finalize_commands(self, obs, commands):
        if not self.params.get("coordinate_paths", True):
            return commands
        from agents.squad_paths import coordinate_paths
        visits = {mid: brain.visits.get(mid, {}) for mid, brain in self.brains.items()}
        final = coordinate_paths(obs, commands, self.mem, visits)
        original = {cmd["id"]: cmd for cmd in commands}
        for cmd in final:
            if original.get(cmd["id"]) != cmd:
                self.brains[cmd["id"]].fallback_ids.add(cmd["id"])
        return final

    def make_brain(self):
        from copy import copy
        from agents.memory import WorldMemory
        from ml.solo_history import SoloHistory
        brain = copy(self.prototype)
        brain.mem = WorldMemory()
        brain.visits = {}
        brain.last_debug = {}
        brain.solo_history = SoloHistory()
        return brain
