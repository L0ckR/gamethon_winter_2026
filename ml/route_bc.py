"""One policy decision per mouse over executable paths in its local map."""
from collections import deque
import math
import zlib

import numpy as np

from agents.base import BaseAgent
from sim.constants import CELL_EXIT, CELL_FLOOR, CELL_SPAWN, NAME_TO_DIR, mouse_speed, mouse_dash_range

# Progress, length, recent visits, loot, pursuit, wounded target, heal, frontier,
# heading continuity, cargo progress, present/previous action and egocentric geometry.
WEIGHTS = np.array([.18,.4,-2,4,1,7,5,.9,.35,4,0,0,0,0,0,0,0,0,0,0,0,0,0,0], dtype=np.float32)


class RouteAgent(BaseAgent):
    name = "route_solo"

    def __init__(self, params=None):
        super().__init__(params)
        self.weights = np.asarray(self.params.get("weights", WEIGHTS), dtype=np.float32)
        self.history = {}
        self.samples = []
        self.network = None
        if self.params.get("ckpt"):
            from ml.route_net import load_policy
            self.network = load_policy(self.params["ckpt"])

    def choices(self, m, hist):
        mem = self.mem
        mid = m["id"]
        start = tuple(m["position"])
        speed = mouse_speed(m)
        facing = mem.dir_vec(NAME_TO_DIR.get(m.get("facing", "up"), 0))
        enemies = [e for e in mem.enemies.values() if mid in (e.get("seenBy") or [])]
        cargo = m.get("pocket", {}).get("coins", 0)
        cheese = m.get("pocket", {}).get("cheese", 0)
        hp = m.get("hp", 100)
        center = mem.center_est or start
        r = max(1, mem.radius_est)
        def distance(p, q):
            return abs(p[0]-q[0]) + abs(p[1]-q[1])
        def enemy_dist(p):
            return min((distance(p, e["position"]) for e in enemies), default=0)
        before = distance(start, center)
        enemy_before = enemy_dist(start)
        danger = mem.ball_danger_cells | mem.forbidden_cells | set(mem.temp_blocked)
        for p, (_, active) in mem.traps.items():
            if mem.turn_no >= active - 1:
                danger.add(p)
        directions = ((1,0),(0,1),(-1,0),(0,-1))
        offset = zlib.crc32(str(mid).encode()) % 4
        directions = directions[offset:] + directions[:offset]
        predecessor = {start: None}
        queue = deque([(start,0)])
        candidates = []
        features = []
        prev = hist[-1] if hist else (start, 0)
        past = [v[0] for v in hist]
        def add(cmd, path, attack=0., heal=0.):
            end = path[-1] if path else start
            dx, dy = end[0]-start[0], end[1]-start[1]
            progress = (before-distance(end,center))/speed
            loot = sum((p in mem.coins and cargo < 5) + 2*(p in mem.bags) + (p in mem.cheese and cheese < 2)
                       + (p in mem.boots or p in mem.caps or p in mem.armors or p in mem.belts) for p in path)
            frontier = sum(mem.get_cell(end[0]+a,end[1]+b)==0 for a,b in directions)
            features.append([progress,len(path)/speed,sum(past.count(p) for p in path)/speed,loot,
                (enemy_before-enemy_dist(end))/speed,attack,heal,frontier,
                ((start[0]-prev[0][0])*dx+(start[1]-prev[0][1])*dy)/speed**2,
                progress*min(cargo,5),dx/speed,dy/speed,(center[0]-start[0])/r,(center[1]-start[1])/r,
                hp/100,cargo/5,cheese/4,facing[0],facing[1],prev[1]/3,
                (start[0]-prev[0][0])/speed,(start[1]-prev[0][1])/speed,
                min(1,len(hist)/8),mem.turn_no/max(1,mem.max_turns)])
            candidates.append(cmd)
        add({}, [])
        attack_range = mouse_dash_range(m) if enemies and not m.get("dashCooldown") else 0
        while queue:
            p, depth = queue.popleft()
            if depth:
                cur = p
                path = []
                while cur != start:
                    path.append(cur)
                    cur = predecessor[cur]
                path.reverse()
                if depth <= speed:
                    add({"path":path},path)
            else:
                path = []
            for e in enemies:
                ep = tuple(e["position"])
                if (ep == (p[0]+facing[0],p[1]+facing[1]) and not m.get("dashCooldown")
                    and not e.get("immunityTurns") and depth <= attack_range):
                    add({"target":e["id"], "path":path+[ep]},path,attack=1+(100-e.get("hp",100))/100)
            if depth >= max(speed, attack_range):
                continue
            for ax,ay in directions:
                q = p[0]+ax,p[1]+ay
                if q in predecessor or q in danger or mem.get_cell(*q) not in (CELL_FLOOR,CELL_EXIT,CELL_SPAWN):
                    continue
                predecessor[q] = p
                queue.append((q,depth+1))
        if hp < 100 and cheese:
            add({"heal":1}, [], heal=(100-hp)/45)
        return candidates, np.asarray(features, dtype=np.float32)

    def act(self, obs):
        if self.mem.round_id != obs.get("roundId"):
            self.history.clear()
        # The simulator exposes the precise exit and team score in private metadata.
        # Use the same public observations that the server supplies.
        public = {k:v for k,v in obs.items() if k != "_simMeta"}
        self.mem.update(public)
        mice = public.get("mice") or []
        self.history = {m["id"]:self.history.get(m["id"],deque(maxlen=8)) for m in mice}
        cmds = []
        self.samples = []
        for m in mice:
            mid = m["id"]
            candidates, features = self.choices(m,self.history[mid])
            logits = self.network(features) if self.network else features @ self.weights
            index = int(np.argmax(logits))
            c = candidates[index]
            if self.params.get("collect"):
                self.samples.append((features,index))
            self.history[mid].append((tuple(m["position"]),3 if "heal" in c else 2 if "target" in c else int(bool(c))))
            if c:
                cmds.append({"id":mid,**c})
        self.mem.last_cmd_paths = {c["id"]:c["path"] for c in cmds if "path" in c}
        return {"roundId":obs["roundId"],"turnNo":obs["turnNo"],"mice":cmds}
