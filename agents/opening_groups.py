"""Assign stable scouting parties and find reachable branches in the shared map."""
from collections import Counter, deque
from math import hypot

from sim.constants import CELL_EXIT, CELL_FLOOR, CELL_SPAWN, CELL_VOID, DIR_VEC, HATCH_REARM_TURNS


class OpeningGroups:
    def __init__(self):
        self.members = {}
        self.goals = {}
        self.goal_until = {}
        self.forward = (0, 0)
        self.guides = {}
        self.trails = {}
        self.stranded = {}
        self.last_turn = -2
        self.hatch_windows = {}

    def update(self, agent, obs, mice, center, radius, turn, until):
        live = {m["id"] for m in mice}
        self.hatch_windows = {p:end for p,end in self.hatch_windows.items() if end > turn+1}
        moves = {m["mouseId"]: m for m in obs.get("moves") or []}
        for mid in self.trails.keys() - live:
            del self.trails[mid]
        for mouse in mice:
            mid, pos = mouse["id"], tuple(mouse["position"])
            trail = self.trails.setdefault(mid, deque(maxlen=192))
            mv = moves.get(mid, {})
            steps = mv.get("steps", 0)
            sent = agent.mem.last_cmd_paths.get(mid, ())
            segment = [tuple(p) for p in sent[:steps]]
            if (self.last_turn == turn-1 and trail and mv.get("action") == "move"
                    and steps == len(segment) and segment and segment[-1] == pos
                    and mv.get("reason") != "teleport"
                    and (mv.get("reason") != "trap" or agent.cfg.get("follow_dormant_hatch") and mv.get("alive") is True)
                    and all(abs(x-a)+abs(y-b) == 1 for (x,y),(a,b) in zip([trail[-1]]+segment, segment))):
                trail.extend(segment)
                if mv.get("reason") == "trap":
                    self.hatch_windows[pos] = turn-1+HATCH_REARM_TURNS
            elif not trail or trail[-1] != pos:
                trail.clear()
                trail.append(pos)
        self.last_turn = turn
        if live.isdisjoint(self.members):
            self.members.clear()
            self.goals.clear()
            self.goal_until.clear()
            self.guides.clear()
            self.stranded.clear()
            x = sum(m["position"][0] for m in mice) / len(mice)
            y = sum(m["position"][1] for m in mice) / len(mice)
            dx, dy = center[0] - x, center[1] - y
            norm = max(1., hypot(dx, dy))
            self.forward = dx / norm, dy / norm
        self.members = {mid: group for mid, group in self.members.items() if mid in live}
        counts = Counter(self.members.values())
        fresh = sorted((m for m in mice if m["id"] not in self.members),
                       key=lambda m: (-bool(m.get("equipment", {}).get("cap")), m["id"]))
        for mouse in fresh:
            group = min((0, -1, 1), key=lambda g: counts[g] / (3 if g == 0 else 2))
            self.members[mouse["id"]] = group
            counts[group] += 1
        claimed = set()
        targets = []
        unassigned = []
        for group in (0, -1, 1):
            party = [m for m in mice if self.members[m["id"]] == group]
            if not party:
                self.goals.pop(group, None)
                self.guides.pop(group, None)
                self.goal_until.pop(group, None)
                continue
            leader = min(party, key=lambda m: (-m.get("hp", 100), -bool(m.get("equipment", {}).get("cap")),
                                               m["id"] != self.guides.get(group),
                                               hypot(m["position"][0]-center[0], m["position"][1]-center[1]), m["id"]))
            handoff = self.guides.get(group) != leader["id"]
            self.guides[group] = leader["id"]
            if turn >= until:
                self.goals.pop(group, None)
                continue
            start = tuple(leader["position"])
            old = self.goals.get(group)
            if old and old[-1] not in targets and (handoff or turn < self.goal_until.get(group, 0)):
                approach, end = old
                if (start != end and end not in getattr(agent, "wall_evidence_cells", ())
                        and agent._world_grid[end[1], end[0]] in (CELL_VOID, CELL_FLOOR)
                        and all(p not in agent._ball_danger and p not in agent.mem.traps
                                and p not in agent.mem.temp_blocked and p not in agent.mem.forbidden_cells
                                for p in old)):
                    route = agent._local_bfs_path(start, approach, 32,
                                                  allow_own_spawn=agent._is_in_own_spawn(*start, turn),
                                                  avoid_teleports=True)
                    if route is not None and end not in route:
                        targets.append(end)
                        claimed.update(route)
                        claimed.add(end)
                        if handoff:
                            self.goal_until[group] = turn + 4
                        continue
            unassigned.append((group, start))
        for group, start in unassigned:
            result = self._frontier(agent, start, group, center, radius, claimed, targets)
            if result:
                self.goals[group] = result[-2:] if len(result) > 1 else [start, result[-1]]
                self.goal_until[group] = turn + 4
                claimed.update(result)
                targets.append(result[-1])
            else:
                self.goals.pop(group, None)

    def _frontier(self, agent, start, group, center, radius, claimed, targets):
        grid = agent._world_grid
        height, width = grid.shape
        queue = deque([(start, 0, 0)])
        parent = {start: None}
        fx, fy = self.forward
        limit = max(radius + 2, hypot(start[0]-center[0], start[1]-center[1]) + 1)
        spawn = agent._is_in_own_spawn(*start, agent.mem.turn_no)
        old = self.goals.get(group)
        best, goal = None, None
        while queue:
            pos, depth, overlap = queue.popleft()
            if depth >= 32:
                continue
            for dx, dy in DIR_VEC:
                x, y = nxt = (pos[0]+dx, pos[1]+dy)
                if nxt in parent or not (0 <= x < width and 0 <= y < height):
                    continue
                terrain = grid[y, x]
                if nxt in agent._ball_danger or nxt in agent.mem.traps or nxt in agent.mem.temp_blocked:
                    continue
                if terrain == CELL_SPAWN and spawn and (pos == start or grid[pos[1],pos[0]] == CELL_SPAWN):
                    parent[nxt] = pos
                    queue.append((nxt, depth+1, overlap))
                elif terrain in (CELL_FLOOR, CELL_EXIT):
                    parent[nxt] = pos
                    queue.append((nxt, depth+1, overlap + (nxt in claimed)))
                elif terrain == CELL_VOID and hypot(x-center[0], y-center[1]) <= limit:
                    parent[nxt] = pos
                    rx, ry = x-start[0], y-start[1]
                    ahead, side = rx*fx + ry*fy, -rx*fy + ry*fx
                    separation = min((abs(x-a)+abs(y-b) for a,b in targets), default=24)
                    forward_weight = .65 if spawn else 1.65
                    score = (depth+1 - forward_weight*ahead - group*side*.85 + 2*overlap
                             + 2*max(0, 16-separation) - (3 if old and nxt == old[-1] else 0))
                    if nxt in getattr(agent, "wall_evidence_cells", ()):
                        score += 16
                    priority = (nxt in targets, score)
                    if best is None or priority < best:
                        best, goal = priority, nxt
        path = []
        while goal is not None and goal != start:
            path.append(goal)
            goal = parent[goal]
        return path[::-1]

    def path(self, agent, mouse, in_spawn):
        target = self.goals.get(self.members[mouse["id"]])
        if not target:
            return []
        start = tuple(mouse["position"])
        approach, frontier = target
        path = agent._local_bfs_path(start, approach, 48, allow_own_spawn=in_spawn, avoid_teleports=True)
        if path is None or any(p in agent._ball_danger for p in (approach, frontier)):
            return []
        return path + [frontier]

    def reconnect(self, agent, group, start, in_spawn, turn):
        requests = [p for mid, (p, since, last) in self.stranded.items()
                    if self.members.get(mid) == group and mid != self.guides[group]
                    and last == turn-1 and last-since >= 1]
        for pos in sorted(requests, key=lambda p: abs(p[0]-start[0])+abs(p[1]-start[1])):
            distance = abs(pos[0]-start[0])+abs(pos[1]-start[1])
            if 1 < distance <= 45:
                path = agent._local_bfs_path(start, pos, 54, allow_own_spawn=in_spawn, avoid_teleports=True)
                if path and len(path) > 1:
                    return path[:-1]
        return []

    def follow(self, agent, group, mid, start, speed, reserved, want_cheese):
        """Join on verified ground, then follow the guide's observed steps in order."""
        trail = list(self.trails[self.guides[group]])
        indices = {pos: i for i, pos in enumerate(trail)}
        def usable(p):
            x, y = p
            dormant = (p in self.hatch_windows and p in indices and
                       agent.mem.traps.get(p, (None,))[0] == "hatch")
            return (0 <= x < agent._W and 0 <= y < agent._H and
                    (dormant or p in agent.mem.proven_safe or agent._world_grid[y, x] == CELL_SPAWN
                     and p in agent.mem.current_spawn_zone)
                    and p not in agent._ball_danger and (dormant or p not in agent.mem.traps)
                    and p not in agent.mem.temp_blocked and p not in agent.mem.forbidden_cells
                    and p not in agent.mem.wall_cells)
        # A returning guide may have passed this junction twice. Discard the
        # obsolete branch when its first step now leads into a known hazard.
        index = indices.get(start)
        if (agent.cfg.get("rejoin_safe_suffix") and index is not None and index+1 < len(trail)
                and not usable(trail[index+1])):
            last_block = next(i for i in range(len(trail)-1, index, -1) if not usable(trail[i]))
            indices = {p:i for i,p in enumerate(trail) if i > last_block}
            if not indices:
                self._request_guide(mid, start, agent.mem.turn_no)
                return []
        queue, parent = deque([(start, 0)]), {start: None}
        while queue:
            pos, depth = queue.popleft()
            if pos in indices:
                break
            if depth >= 40:
                continue
            for dx, dy in DIR_VEC:
                nxt = pos[0]+dx, pos[1]+dy
                if nxt not in parent and usable(nxt):
                    parent[nxt] = pos
                    queue.append((nxt, depth+1))
        else:
            self._request_guide(mid, start, agent.mem.turn_no)
            return []
        idx = indices[pos]
        path = []
        while pos != start:
            path.append(pos)
            pos = parent[pos]
        path.reverse()
        for cell in trail[idx+1:]:
            if not usable(cell):
                if not path:
                    self._request_guide(mid, start, agent.mem.turn_no)
                break
            path.append(cell)
        path = path[:speed]
        if want_cheese:
            for i, cell in enumerate(path):
                if (cell in agent.mem.cheese or agent.mem.bag_cheese_stock.get(cell)) and cell not in reserved and cell not in agent.mem.traps:
                    path = path[:i+1]
                    break
        while path and (path[-1] in reserved or path[-1] in agent.mem.traps):
            path.pop()
        if path:
            self.stranded.pop(mid, None)
        return path

    def _request_guide(self, mid, pos, turn):
        old_pos, since, last = self.stranded.get(mid, (pos, turn, turn))
        self.stranded[mid] = (pos, since if pos == old_pos and last == turn-1 else turn, turn)
