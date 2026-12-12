"""Use the teammate planner for a mouse whose accepted movement was blocked."""
import json
from pathlib import Path
import select
import subprocess

from agents.frontier_recovery import FrontierRecoveryAgent
from sim.constants import CELL_WALL, CELL_SPAWN

BINARY = Path(__file__).resolve().parents[1] / "experiments/exp_094_blocked_routes/route_planner"
_worker = None


def planner_command(obs, binary=BINARY, initial_terrain=None):
    global _worker
    try:
        if _worker is not None and _worker.args[0] != str(binary):
            _worker.kill()
            _worker.wait()
            _worker.stdin.close()
            _worker.stdout.close()
            _worker = None
        if _worker is None or _worker.poll() is not None:
            _worker = subprocess.Popen([str(binary)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            if initial_terrain is not None:
                obs = {**obs, **initial_terrain()}
        _worker.stdin.write(json.dumps(obs).encode() + b"\n")
        _worker.stdin.flush()
        if not select.select([_worker.stdout], [], [], 0.15)[0]:
            raise TimeoutError("route planner exceeded 150 ms")
        plan = json.loads(_worker.stdout.readline())
        if plan.get("roundId") != obs["roundId"] or plan.get("turnNo") != obs["turnNo"]:
            raise ValueError(plan.get("error", "planner observation mismatch"))
        return plan
    except (OSError, ValueError, TimeoutError) as exc:
        if _worker is not None:
            _worker.kill()
            _worker.wait()
            _worker.stdin.close()
            _worker.stdout.close()
            _worker = None
        print(f"[blocked routes] {exc}", flush=True)
        return {"roundId": obs["roundId"], "turnNo": obs["turnNo"], "mice": []}


class BlockedRoutesAgent(FrontierRecoveryAgent):
    name = "blocked_routes"

    def act(self, obs):
        prior = self.mem.last_cmd_paths
        blocked = {v["mouseId"]: v["reason"] for v in obs.get("moves") or []
                   if v.get("action") == "move" and v.get("reason") in ("wall", "collision")
                   and v["mouseId"] in prior and v.get("requested") == len(prior[v["mouseId"]])}
        cmd = super().act(obs)
        alternatives = {a["id"]: a for a in planner_command(obs)["mice"]}
        if not blocked or cmd.get("recall"):
            return cmd
        mice = {m["id"]: m for m in obs.get("mice") or []}
        occupied = {tuple(m["position"]) for m in [*mice.values(), *(obs.get("enemy") or [])]}
        paths = {a["id"]: list(map(tuple, a["path"])) for a in cmd["mice"] if a.get("path")}
        for order in cmd["mice"]:
            mid = order["id"]
            original = paths.get(mid)
            alt = alternatives.get(mid, {})
            reason = self.navigation_choices.get(mid, {}).get("reason")
            if (mid not in blocked or not original or original[-1] in self.mem.exit_cells
                    or reason not in ("toward_exit", "group_frontier", "delivery_recovery")
                    or order.get("target") or alt.get("target") or not alt.get("path")):
                continue
            mouse = mice[mid]
            start = tuple(mouse["position"])
            path = list(map(tuple, alt["path"]))
            if path == original or len(path) > mouse["speed"]:
                continue
            forbidden = occupied | self._ball_danger | self.mem.traps.keys() | self.mem.temp_blocked.keys() | self.mem.forbidden_cells
            if (any(p in forbidden or not (0 <= p[0] < self._W and 0 <= p[1] < self._H)
                    or self._world_grid[p[1], p[0]] in (CELL_WALL, CELL_SPAWN)
                    or abs(p[0]-prev[0])+abs(p[1]-prev[1]) != 1 for prev,p in zip([start]+path,path))
                    or not set(path[:-1]).isdisjoint(self.mem.exit_cells)
                    or any(not set(path).isdisjoint(v) for key,v in paths.items() if key != mid)):
                continue
            if mouse["hp"] <= 75 and not mouse["equipment"].get("cap"):
                unchecked = self.mem.bag_sites - self.mem.checked_bag_sites - self.mem.exit_cells
                if not set(path).isdisjoint(unchecked):
                    continue
            if mouse["pocket"]["coins"]:
                risk = self.mem.carrier_return_risk(start, self.cfg.get("localize_ball_crossing"))
                if path[-1] in self.mem.build_enemy_dash_threats() or not set(path).isdisjoint(risk):
                    continue
            paths[mid] = path
            order["path"] = alt["path"]
            self.mem.last_cmd_paths[mid] = path
            self.navigation_choices[mid] = dict(turn=obs["turnNo"], reason="go_after_block",
                                                obstruction=blocked[mid], original=original, goal=path[-1])
        return cmd
