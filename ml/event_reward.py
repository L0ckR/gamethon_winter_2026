"""Team PPO reward, in game-point units before division by 100."""
from collections import Counter, deque
from dataclasses import dataclass

from sim.constants import CELL_SPAWN, DIR_VEC, MAX_HP, SCORE_EVAC_COIN, SCORE_EVAC_MOUSE, SCORE_KILL

GAMMA = 0.99
WALL_COST = 0.1
UNUSED_STEP_COST = 0.002
IDLE_CAP_PER_LIFE = 0.15
EXPLORATION_CAP_PER_ROUND = 5.0


@dataclass(frozen=True)
class EventWeights:
    kill_bonus: float = 0.25
    death_cost: float = 1.25
    trap_cost: float = 0.20
    discovery_bonus: float = 0.002
    collision_cost: float = 0.12
    repeat_cost: float = 3.0
    first_return_cost: float = 0.0
    pursuit_scale: float = 0.8


def route_proximity(distance):
    return 1.0 / (1.0 + distance / 32.0) if distance >= 0 else 0.0


def inventory_state(eng, team):
    values = dict(coin_cargo=0., cheese=0., equipment=0., health=0.)
    carriers = {}
    if not eng.finished:
        for m in team.mice:
            if not m.alive:
                continue
            d = eng.maze.dist_to_exit[m.y, m.x]
            price = 1 + 3 * route_proximity(d)
            carriers[m.id] = (m.coins, price)
            values["coin_cargo"] += m.coins * price
            values["cheese"] += 0.1 * m.cheese
            values["equipment"] += 0.2 * sum(bool(v) for v in (m.boots, m.belt, m.armor, m.cap))
            values["health"] += 0.004 * m.hp
    return values, carriers


def visible_distances(start, speed, cells, blocked, grid, in_spawn):
    """Shortest walking distances on known cells. Re-entering spawn is forbidden."""
    distances = {start: 0}
    queue = deque([start])
    while queue:
        x, y = queue.popleft()
        distance = distances[x, y]
        if distance >= speed:
            continue
        for dx, dy in DIR_VEC:
            pos = x + dx, y + dy
            if pos not in cells or pos in distances or pos in blocked:
                continue
            if grid[pos[1], pos[0]] == CELL_SPAWN and (not in_spawn or grid[y, x] != CELL_SPAWN):
                continue
            distances[pos] = distance + 1
            queue.append(pos)
    return distances


def pursuit_value(eng, team, obs):
    """Bounded potential for a reachable, vulnerable opponent near the exit route."""
    enemies = [e for e in obs.get("enemy", ()) if not e.get("immunityTurns")]
    if not enemies or eng.finished:
        return 0.
    cells = {tuple(p) for p in obs["cells"]}
    exits = eng.maze.dist_to_exit
    best = 0.
    for m in team.mice:
        if not m.alive:
            continue
        start = m.x, m.y
        distances = visible_distances(start, 13, cells, set(), eng.maze.grid, m.in_spawn)
        for e in enemies:
            x, y = e["position"]
            distance = distances.get((x, y))
            if distance is None or min(exits[y, x], exits[m.y, m.x]) < 0:
                continue
            detour = max(0, distance + int(exits[y, x]) - int(exits[m.y, m.x]))
            gear = e.get("equipment") or {}
            effective_hp = max(1, e.get("hp", 100)) + 50 * bool(gear.get("armor"))
            strength = min(1., m.hp / effective_hp)
            best = max(best, strength / (1 + distance / 4 + detour / 4 + m.dash_cooldown))
    return best


class EventReward:
    def __init__(self, eng, tid, weights=EventWeights()):
        self.weights = weights
        self.tid = tid
        self.team = eng.teams[tid]
        self.previous, self.carriers = inventory_state(eng, self.team)
        self.known_cells = set()
        self.visited = {}
        self.recent_positions = {}
        self.idle_cost = Counter()
        self.totals = Counter()

    def before_step(self, eng, obs):
        self.known_cells.update(tuple(p) for p in obs.get("cells", []))
        self.pursuit = pursuit_value(eng, self.team, obs)
        self.recent_positions = {m.id: self.recent_positions.get(m.id, deque(maxlen=9))
                                 for m in self.team.mice if m.alive}
        self.had_mice = bool(obs.get("mice"))
        cells = self.known_cells
        occupied = {tuple(m["position"]) for m in (*obs.get("mice", []), *obs.get("enemy", []))}
        occupied.update(pos for pos, trap in eng.stationary_traps.items() if eng.turn_no >= trap.active_from_turn)
        balls = [t["position"] for t in obs.get("traps", []) if t["type"] == "ball" and t["active"]]
        threats = [e["position"] for e in obs.get("enemy", [])]
        goals = eng.maze.dist_to_exit
        self.opportunities = {}
        for m in self.team.mice:
            if not m.alive:
                continue
            start = m.x, m.y
            self.recent_positions[m.id].append(start)
            seen = self.visited.setdefault(m.id, set())
            seen.add(start)
            if m.hp != MAX_HP or any(abs(x - m.x) + abs(y - m.y) <= 13 for x, y in threats + balls):
                continue
            if self.idle_cost[m.id] >= IDLE_CAP_PER_LIFE:
                continue
            distances = visible_distances(start, m.speed, cells, occupied, eng.maze.grid, m.in_spawn)
            useful = {p: d for p, d in distances.items() if p not in seen or
                      (m.coins and 0 <= goals[p[1], p[0]] < goals[m.y, m.x])}
            if useful:
                self.opportunities[m.id] = (useful, m.coins, m.cheese, (m.boots, m.belt, m.armor, m.cap))

    def after_step(self, eng, commands):
        team = self.team
        # Team sight is already merged by the engine. Seed the map for free at respawn.
        observation = eng.get_observation(self.tid)
        visible = {tuple(p) for p in observation["cells"]}
        discovered = len(visible - self.known_cells) if self.had_mice else 0
        self.known_cells.update(visible)
        exploration = min(discovered * self.weights.discovery_bonus,
                          max(0., EXPLORATION_CAP_PER_ROUND - self.totals["exploration"]))
        current, carriers = inventory_state(eng, team)
        parts = {k: GAMMA * value - self.previous[k] for k, value in current.items()}
        self.previous = current
        parts.update(
            kills=(SCORE_KILL + self.weights.kill_bonus) * team.step_kills,
            delivered_coins=SCORE_EVAC_COIN * team.step_evac_coins,
            evacuated_mice=SCORE_EVAC_MOUSE * team.step_evac_mice,
            expedition_penalty=-team.step_penalty,
            deaths=-self.weights.death_cost * team.step_deaths,
            recalls=-self.weights.death_cost * team.step_recalls,
            traps=-self.weights.trap_cost * len(team.last_trap_events),
            collisions=-self.weights.collision_cost * sum(
                m["reason"] == "collision" for m in team.last_moves),
            walls=-WALL_COST * sum(m["reason"] == "wall" for m in team.last_moves),
            exploration=exploration,
            repeats=-self.weights.repeat_cost * sum(
                self.recent_positions[m.id].count((m.x, m.y)) >= 2 for m in team.mice
                if m.alive and m.id in self.recent_positions),
            pursuit=self.weights.pursuit_scale * (GAMMA * pursuit_value(eng, team, observation) - self.pursuit),
            unused_steps=0.,
        )
        moves = {m["mouseId"]: m for m in team.last_moves}
        if self.weights.first_return_cost:
            first_returns = 0
            for mouse in team.mice:
                if not mouse.alive or mouse.id not in self.recent_positions:
                    continue
                history = self.recent_positions[mouse.id]
                end = mouse.x, mouse.y
                move = moves.get(mouse.id, {})
                tactical = move.get("completed") and move.get("action") in ("dash", "heal")
                if not tactical and history.count(end) == 1 and end in list(history)[-4:]:
                    first_returns += 1
            parts["first_returns"] = -self.weights.first_return_cost * first_returns
        paths = {m["id"]: m.get("path", []) for m in commands.get("mice", [])}
        trapped = {e["mouseId"] for e in team.last_trap_events}
        for m in team.mice:
            if not m.alive:
                self.visited.pop(m.id, None)
                self.idle_cost.pop(m.id, None)
                continue
            move = moves.get(m.id, {})
            opportunity = self.opportunities.get(m.id)
            if opportunity and m.id not in trapped and move.get("reason") not in ("wall", "collision"):
                useful, coins, cheese, gear = opportunity
                picked = m.coins > coins or m.cheese > cheese or any(
                    a > b for a, b in zip((m.boots, m.belt, m.armor, m.cap), gear))
                if not picked:
                    unused = max(0, max(useful.values()) - useful.get((m.x, m.y), 0))
                    # The first missed step costs 0.002. Further misses approach the
                    # lifetime cap smoothly, so spending the budget early buys no free turn.
                    remaining = IDLE_CAP_PER_LIFE - self.idle_cost[m.id]
                    cost = remaining * (1 - (1 - UNUSED_STEP_COST / IDLE_CAP_PER_LIFE) ** unused)
                    self.idle_cost[m.id] += cost
                    parts["unused_steps"] -= cost
            seen = self.visited.setdefault(m.id, set())
            seen.update(tuple(p) for p in paths.get(m.id, [])[:move.get("steps", 0)])
            seen.add((m.x, m.y))
        self.delivery = (parts["delivered_coins"] + parts["evacuated_mice"]) / 100.0
        reward = sum(parts.values()) / 100
        # Attribute repricing of coins already held to motion. A fresh pickup earns
        # its value at the destination; both entries sum to the original cargo term.
        progress = sum(GAMMA * self.carriers[mid][0] * (price - self.carriers[mid][1])
                       for mid, (_, price) in carriers.items() if mid in self.carriers)
        self.carriers = carriers
        parts["route_progress"] = progress
        parts["coin_cargo"] -= progress
        self.totals.update(parts)
        return reward
