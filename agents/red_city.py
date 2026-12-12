"""Red City Protocol: pure high-survival coin-delivery convoy agent.

Built directly on CenterConvoyAgent after analyzing live Top-1..5 winners on 823x823:
1. Immediate cheese heal whenever HP <= threshold (even on freshly triggered hatches; only rolling balls block standing).
2. Emergency ball-corridor escape BEFORE heal/combat + configurable multi-turn ball lookahead & memory.
3. Armor-train looting: high priority on belt, cap, boots, loot bags, and 3-4 spare cheeses.
4. Strict express_mode at >= express_coins (or full belt): zero fights, avoid threat_cells, ignore non-cheese loot, sprint to exit.
5. Faster anti-stall reset (no_progress_reset_turns=14) & clean forced recall when stuck.
"""
from __future__ import annotations

from collections import deque
from itertools import combinations
import heapq
import math
from typing import Any, Dict, List, Optional, Set, Tuple

from agents.center_convoy import (
    CenterConvoyAgent,
    CELL_EXIT,
    CELL_FLOOR,
    CELL_SPAWN,
    CELL_VOID,
    CELL_WALL,
    DIR_NAMES,
    DIR_VEC,
    NAME_TO_DIR,
    OPPOSITE_DIR,
)
from ml.v3.focus_fire import boost_worth_it
from agents.opening_groups import OpeningGroups
from agents.portal_detour import portal_detour
from sim.constants import (
    BALL_SPEED,
    BASE_CHEESE_CAP,
    BASE_COIN_CAP,
    BOOTS_BONUS,
    BELT_BONUS,
    RECALL_MAX_ALIVE,
    mouse_speed,
)


class RedCityAgent(CenterConvoyAgent):
    """High-survival delivery-first heuristic tuned by GA on 823x823."""

    name = "red_city"

    DEFAULT_PARAMS: Dict[str, Any] = {
        **CenterConvoyAgent.DEFAULT_PARAMS,
        # Navigation, Fog & Corridor Rules
        "unknown_cost": 1.10,
        "h_weight": 1.15,
        "max_expansions": 300000,
        "ally_path_penalty": 0.30,
        "fan_spread_rad": 0.0,
        "fan_inner_r": 140.0,
        "fragile_uk_cost": 1.75,
        "soft_outer_margin": 0.0,
        "fog_probe_steps": 2,
        "blocked_corridor_policy": 1,
        # Looting & Armor-Train
        "cheese_target": 3,
        "cap_priority_mult": 1.6,
        "cheese_priority_mult": 1.5,
        "belt_priority_mult": 1.3,
        "boots_priority_mult": 1.2,
        "boots_first": False,
        "caps_second": False,
        "caps_lead": False,
        "cap_frontiers_only": False,
        "group_explore_turns": 0,
        "rejoin_safe_suffix": False,
        "leave_hatch": False,
        "dead_end_teleport": False,
        "recall_rejection_allowance": 0,
        "hatch_exit_margin": None,
        "avoid_ball_impact_turns": 0,
        "avoid_recent_hit_paths": False,
        "wounded_supply_search": False,
        "bag_priority_mult": 1.4,
        "bag_detour": 36.0,
        "coin_detour": 24.0,
        "coin_detour_inner": 18.0,
        "cheese_detour_zero": 46.0,
        "cheese_detour_one": 28.0,
        "equip_detour": 32.0,
        "max_loot_dist": 55,
        "max_loot_outward_dr": 6.0,
        "failed_loot_cooldown": 8,
        # Survival & Ball Avoidance
        "heal_hp_threshold": 50,
        "carrier_heal_hp": 75,
        "surplus_cheese_heal_hp": 75,
        "ball_lookahead_turns": 2,
        "ball_memory_turns": 12,
        "known_ball_corridor_turns": 0,
        "ball_fog_turns": 0,
        "ball_lane_memory_turns": 900,
        "death_zone_turns": 45,
        "death_zone_radius": 3,
        # Express & Full Squad Combat Tactics
        "express_coins": 5,
        "express_r_inner": 180.0,
        "return_slack_turns": 45,
        "enable_combat": True,
        "focus_fire_joint": True,
        "armor_strip_2v1": True,
        "enable_intercept": True,
        "protect_carrier_fight": True,
        "escort_radius": 0,
        "counterdash_policy": 2,
        "combat_poke_50": False,
        "spawn_ring_hunt_turns": 0,
        "carrier_coin_protect": 2,
        "combat_detour": 6.0,
        "combat_min_hp": 85,
        "intercept_max_dist": 10,
        "allow_boost_kill": False,
        # Recall & Anti-stall
        "enable_recall": True,
        "recall_min_turns_left": 200,
        "recall_min_r": 220.0,
        "recall_evac_threshold": 3,
        "recall_stuck_turns": 20,
        "no_progress_reset_turns": 14,
        "delivery_stall_turns": 0,
        "first_delivery_retry_budget": 0,
        "retry_protect_healthy": False,
        "retry_pair_grace": 0,
    }

    def _reset_internal(self):
        super()._reset_internal()
        self._ball_phases = {}
        self._delivery_recovery_until = {}
        self._delivery_retry_after = {}
        self._rejected_cargo_turns = {}
        self.recall_deferrals = []
        self._portal_retry_after = {}
        self.portal_plans = []
        self._radial_gain_turn = {}
        self._few_alive_since = None
        self._ball_sightings = {}
        self._ball_tracking_turn = None
        self._groups = OpeningGroups() if self._p("group_explore_turns") else None

    def _corridor_ball_sweep(self, obs, turn, lifetime):
        """Track the phase of a ball only when both reflecting walls are known."""
        for trap in obs.get("traps") or ():
            if trap.get("type") != "ball" or trap.get("facing") not in NAME_TO_DIR:
                continue
            x, y = trap["position"]
            horizontal = trap["facing"] in ("left", "right")
            line = self._world_grid[y, :] if horizontal else self._world_grid[:, x]
            pos, fixed = (x, y) if horizontal else (y, x)
            lo = hi = pos
            while lo > 0 and line[lo-1] == CELL_FLOOR:
                lo -= 1
            while hi+1 < len(line) and line[hi+1] == CELL_FLOOR:
                hi += 1
            if (lo == hi or lo == 0 or hi+1 == len(line)
                    or line[lo-1] != CELL_WALL or line[hi+1] != CELL_WALL):
                continue
            forward = trap["facing"] in ("right", "down")
            phase = pos-lo if forward else lo-pos
            offset = (phase - BALL_SPEED * turn) % (2 * (hi-lo))
            key = horizontal, fixed, lo, hi, offset
            if trap.get("active", True):
                self._ball_phases[key] = turn
            else:
                self._ball_phases.pop(key, None)

        danger = set()
        for key, seen in list(self._ball_phases.items()):
            if turn - seen >= lifetime:
                del self._ball_phases[key]
                continue
            horizontal, fixed, lo, hi, offset = key
            period = 2 * (hi-lo)
            phase = offset + BALL_SPEED * turn
            for step in range(BALL_SPEED+1):
                p = (phase + step) % period
                coord = lo + min(p, period-p)
                danger.add((coord, fixed) if horizontal else (fixed, coord))
        return danger

    def _update_balls(self, obs: dict, turn: int) -> None:
        """Sweep balls up to ball_lookahead_turns * BALL_SPEED steps ahead."""
        g = self._world_grid
        W, H = self._W, self._H
        mem_turns = int(self._p("ball_memory_turns"))
        look_turns = max(1, int(self._p("ball_lookahead_turns")))
        elapsed = 1
        if self.cfg.get("ball_server_clock") and self._ball_tracking_turn is not None:
            elapsed = max(0, turn - self._ball_tracking_turn)
        self._ball_tracking_turn = turn
        self.ball_clock_updates = []

        advanced: Dict[Tuple[int, int], Tuple[int, int, int, int, bool]] = {}
        for _, (bx, by, fd, seen_t, act) in self._tracked_balls.items():
            if turn - seen_t >= mem_turns:
                continue
            x, y, d = bx, by, fd
            for _ in range(BALL_SPEED * elapsed):
                dx, dy = self.mem.dir_vec(d)
                nx, ny = x + dx, y + dy
                if not (0 <= nx < W and 0 <= ny < H) or g[ny, nx] == CELL_WALL:
                    d = OPPOSITE_DIR[d]
                    dx, dy = self.mem.dir_vec(d)
                    nx, ny = x + dx, y + dy
                    if not (0 <= nx < W and 0 <= ny < H) or g[ny, nx] == CELL_WALL:
                        break
                x, y = nx, ny
            if elapsed > 1:
                self.ball_clock_updates.append({"turn": turn, "elapsed": elapsed, "seen": seen_t,
                                                "start": [bx, by], "predicted": [x, y]})
            advanced[(x, y)] = (x, y, d, seen_t, act)

        for tr in obs.get("traps") or []:
            if tr.get("type") == "ball":
                bx, by = int(tr["position"][0]), int(tr["position"][1])
                fd = NAME_TO_DIR.get(tr.get("facing", "up"), 0)
                act = bool(tr.get("active", True))
                for k in list(advanced.keys()):
                    if abs(k[0] - bx) + abs(k[1] - by) <= 4:
                        del advanced[k]
                advanced[(bx, by)] = (bx, by, fd, turn, act)

        self._tracked_balls = advanced
        danger_now: Set[Tuple[int, int]] = set()
        lane_cells: Set[Tuple[int, int]] = set()
        max_steps = BALL_SPEED * look_turns + 1
        for (bx, by, fd, _, act) in advanced.values():
            if not act:
                continue
            x, y, d = bx, by, fd
            danger_now.add((x, y))
            lane_cells.add((x, y))
            for step_i in range(max_steps):
                dx, dy = self.mem.dir_vec(d)
                nx, ny = x + dx, y + dy
                if not (0 <= nx < W and 0 <= ny < H) or g[ny, nx] == CELL_WALL:
                    d = OPPOSITE_DIR[d]
                    dx, dy = self.mem.dir_vec(d)
                    nx, ny = x + dx, y + dy
                    if not (0 <= nx < W and 0 <= ny < H) or g[ny, nx] == CELL_WALL:
                        break
                x, y = nx, ny
                lane_cells.add((x, y))
                if step_i <= BALL_SPEED:
                    danger_now.add((x, y))
                    if step_i == 0 and g[y, x] == CELL_VOID:
                        rdx, rdy = self.mem.dir_vec(OPPOSITE_DIR[d])
                        for k_b in (1, 2):
                            rx, ry = bx + rdx * k_b, by + rdy * k_b
                            if 0 <= rx < W and 0 <= ry < H and g[ry, rx] != CELL_WALL:
                                danger_now.add((rx, ry))

        lifetime = int(self._p("known_ball_corridor_turns"))
        if lifetime:
            danger_now.update(self._corridor_ball_sweep(obs, turn, lifetime))
        fog_turns = int(self._p("ball_fog_turns"))
        if fog_turns:
            danger_now.update(self._fog_ball_sweep(obs, turn, fog_turns))
        self._ball_danger = danger_now
        self.mem.ball_danger_cells.update(danger_now)
        lane_exp = turn + int(self._p("ball_lane_memory_turns"))
        for cell in lane_cells:
            if lane_exp > self._ball_lane_memory.get(cell, 0):
                self._ball_lane_memory[cell] = lane_exp

    def _fog_ball_sweep(self, obs, turn, lifetime):
        """A ball can reflect at an unseen wall. Advance by arena ticks, including skipped observations."""
        for ball in obs.get("traps") or ():
            if ball.get("type") == "ball" and ball.get("facing") in NAME_TO_DIR:
                key = (*ball["position"], NAME_TO_DIR[ball["facing"]])
                if ball.get("active", True):
                    self._ball_sightings[key] = turn
                else:
                    self._ball_sightings.pop(key, None)

        danger = set()
        for (x, y, facing), seen in list(self._ball_sightings.items()):
            age = turn - seen
            if age > lifetime:
                del self._ball_sightings[x, y, facing]
                continue
            dx, dy = self.mem.dir_vec(facing)
            line = self._world_grid[y, :] if dx else self._world_grid[:, x]
            states = {(x if dx else y, dx or dy)}
            for step in range(BALL_SPEED * (age + 1) + 1):
                if step >= BALL_SPEED * age:
                    danger.update((p, y) if dx else (x, p) for p, _ in states)
                advanced = set()
                for p, direction in states:
                    ahead, back = p+direction, p-direction
                    terrain = line[ahead] if 0 <= ahead < len(line) else CELL_WALL
                    if terrain != CELL_WALL:
                        advanced.add((ahead, direction))
                    if terrain in (CELL_VOID, CELL_WALL):
                        if 0 <= back < len(line) and line[back] != CELL_WALL:
                            advanced.add((back, -direction))
                        else:
                            advanced.add((p, -direction))
                states = advanced
        return danger

    def _follow_capped_scout(self, start, path, scouts, reserved, stuck):
        """A follower uses observed floor behind a scout. Both commands execute on the same tick."""
        dx, dy = path[-1][0] - start[0], path[-1][1] - start[1]
        for lead, probe, advanced in sorted(scouts, key=lambda row: abs(row[0][0]-start[0]) + abs(row[0][1]-start[1])):
            gap_x, gap_y = lead[0] - start[0], lead[1] - start[1]
            gap = abs(gap_x) + abs(gap_y)
            forward_x, forward_y = probe[-1][0] - lead[0], probe[-1][1] - lead[1]
            if gap > 14 or dx * forward_x + dy * forward_y <= 0 or (stuck >= 2 and not advanced):
                continue
            shared = lead in path or start in probe or not set(path).isdisjoint(probe)
            if self._p("cap_frontiers_only"):
                end_gap = abs(path[-1][0] - probe[-1][0]) + abs(path[-1][1] - probe[-1][1])
                if not shared and (gap > 4 or end_gap > 2):
                    continue
                stays_behind = ((path[-1][0] - probe[-1][0]) * forward_x
                                + (path[-1][1] - probe[-1][1]) * forward_y) < 0
                if stays_behind and all(p in self.mem.proven_safe for p in path):
                    continue
            # A wall can separate two nearby parallel corridors. Require a real connection.
            approach = self._local_bfs_path(start, lead, max_steps=min(gap + 3, 16),
                                            avoid_hatches=True, avoid_teleports=True)
            if approach is None:
                continue
            ahead = gap_x * forward_x + gap_y * forward_y > 0
            if not ahead and not shared:
                continue
            if not ahead and start in probe and start not in reserved:
                return []
            if ahead and all(p in self.mem.proven_safe for p in approach):
                trail = approach[:len(path)]
            elif shared:
                trail = []
                for p in path:
                    if p not in self.mem.proven_safe or p in self._ball_danger or p in self.mem.traps:
                        break
                    trail.append(p)
            else:
                continue
            while trail and trail[-1] in reserved:
                trail.pop()
            if trail or start not in reserved:
                return trail
        return path

    def _plan_delivery_recovery(self, *args, **kwargs):
        return super()._plan_freespace(*args, **kwargs)

    def _wounded_supply_path(self, start, claimed):
        """Find observed cheese, pricing each untested floor tile a wounded carrier must enter."""
        goals = {pos for pos in self.mem.cheese if pos not in claimed and
                 0 < abs(start[0] - pos[0]) + abs(start[1] - pos[1]) <= 42}
        if not goals:
            return []
        cost = {start: 0}
        parent = {}
        queue = [(0, start)]
        while queue:
            spent, pos = heapq.heappop(queue)
            if spent != cost[pos]:
                continue
            if pos in goals:
                path = []
                while pos != start:
                    path.append(pos)
                    pos = parent[pos]
                return path[::-1]
            for dx, dy in DIR_VEC:
                nx, ny = nxt = (pos[0] + dx, pos[1] + dy)
                if not (0 <= nx < self._W and 0 <= ny < self._H):
                    continue
                if (self._world_grid[ny, nx] != CELL_FLOOR or nxt in self.mem.traps
                        or nxt in self._ball_danger or nxt in self.mem.temp_blocked):
                    continue
                value = spent + 1 + (0 if nxt in self.mem.proven_safe or nxt in self._confirmed_ball_floor else 5)
                if value <= 112 and value < cost.get(nxt, 113):
                    cost[nxt] = value
                    parent[nxt] = pos
                    heapq.heappush(queue, (value, nxt))
        return []

    def record_move_result(self, cmd, status, response):
        allowance = int(self.cfg.get("recall_rejection_allowance", 0))
        if not allowance or not cmd.get("mice"):
            return
        errors = (response.get("errors") or []) if isinstance(response, dict) else []
        if status != 429 and not any("command already submitted this turn" in str(err)
                                     or "command is for turn" in str(err) for err in errors):
            return
        issued = {order["id"] for order in cmd["mice"]}
        for mouse in self.mem.last_obs_mice:
            mid = mouse["id"]
            if mid in issued and mouse.get("pocket", {}).get("coins"):
                history = self._rejected_cargo_turns.setdefault(mid, deque(maxlen=allowance))
                if not history or history[-1] != cmd["turnNo"]:
                    history.append(cmd["turnNo"])

    def _defer_cargo_recall(self, mice, turn, patience):
        for m in mice:
            pocket = m.get("pocket", {})
            if not pocket.get("coins") or (m["hp"] < 75 and not pocket.get("cheese")):
                continue
            mid = m["id"]
            since = self._radial_gain_turn.get(mid, turn)
            rejected = sum(t >= since for t in self._rejected_cargo_turns.get(mid, ()))
            if rejected and turn - since - rejected < patience:
                self.recall_deferrals.append(dict(turn=turn, id=mid, last_gain=since,
                                                  rejected=rejected, patience=patience))
                return True
        return False

    def act(self, obs: dict) -> dict:
        self.mem.update(obs)
        self._ensure_world_grid(obs)
        self.portal_plans.clear()
        self.bag_guard_events = []
        self.navigation_choices = {}
        self.recall_deferrals = []

        round_id = obs.get("roundId", "")
        turn = int(obs.get("turnNo", 0))
        mice = obs.get("mice") or []

        if not mice:
            self._few_alive_since = None
            if self._groups:
                self._groups = OpeningGroups()
            self._evac_this_wave = 0
            self._prev_alive_count = 0
            self._prev_mice_ids.clear()
            self._path_cache.clear()
            return {"roundId": round_id, "turnNo": turn, "mice": []}

        cur_ids = {m["id"] for m in mice}
        if self._prev_alive_count == 0:
            self._evac_this_wave = 0
            self._wave_start_turn = turn
            self._path_cache.clear()
            self._recent_pos.clear()
            self._visited_bags.clear()
            self._best_r.clear()
            self._radial_gain_turn.clear()
            self._rejected_cargo_turns.clear()
            self._last_progress_turn.clear()
            self._delivery_recovery_until.clear()
            self._delivery_retry_after.clear()
            self._force_center_until.clear()
            self._loot_blacklist.clear()
        else:
            mv_by_id = {mv.get("mouseId"): mv for mv in (obs.get("moves") or [])}
            for gone_id in (self._prev_mice_ids - cur_ids):
                mv = mv_by_id.get(gone_id)
                if mv is not None and mv.get("alive") is True and mv.get("reason") not in ("dead", "recalled"):
                    self._evac_this_wave += 1
        self._prev_alive_count = len(mice)
        self._prev_mice_ids = cur_ids
        self._record_deaths_and_ball_hits(obs, cur_ids, turn)

        for m in mice:
            mid = m["id"]
            pos = (int(m["position"][0]), int(m["position"][1]))
            if pos in self.mem.bags:
                self._visited_bags.setdefault(mid, set()).add(pos)
                if int((m.get("equipment") or {}).get("belt", 0)) == 0:
                    self._bag_depleted_eq.add(pos)
        if self._bag_depleted_eq:
            self._bag_depleted_eq &= set(self.mem.bags.keys())

        self._update_balls(obs, turn)
        self._rebuild_base_penalties(turn)

        cx, cy, radius = self._get_center_radius()
        turns_left = max(1, self.mem.max_turns - turn)
        if self._groups:
            self._groups.update(self, obs, mice, (cx, cy), radius, turn, self._p("group_explore_turns"))

        delivery_stall = int(self._p("delivery_stall_turns"))
        for m in mice:
            mid = m["id"]
            mx, my = int(m["position"][0]), int(m["position"][1])
            dq = self._recent_pos.setdefault(mid, deque(maxlen=16))
            dq.append((mx, my))
            r_now = math.hypot(mx - cx, my - cy)
            prev_best = self._best_r.get(mid, 1e9)
            if r_now < prev_best - 2.0:
                self._best_r[mid] = r_now
                self._radial_gain_turn[mid] = turn
                self._last_progress_turn[mid] = turn
            elif mid not in self._last_progress_turn:
                self._last_progress_turn[mid] = turn
            pockets = m.get("pocket") or {}
            if (delivery_stall and pockets.get("coins", 0) and
                    (pockets.get("cheese", 0) or m.get("hp", 100) > 50)
                    and turn-self._last_progress_turn[mid] >= delivery_stall
                    and turn >= self._delivery_retry_after.get(mid, 0)):
                self._delivery_recovery_until[mid] = turn + delivery_stall
                self._force_center_until[mid] = turn + delivery_stall
                if self.cfg.get("frontier_recovery"):
                    self._delivery_retry_after[mid] = turn + 2 * delivery_stall

            is_looping = (len(dq) >= 10 and len(set(dq)) <= 4)
            is_hard_stuck = (self.mem.mouse_stuck_turns.get(mid, 0) >= 4)
            if (is_looping or is_hard_stuck) and turn >= self._force_center_until.get(mid, 0):
                self._force_center_until[mid] = turn + 12
                self._path_cache.pop(mid, None)
                self._last_progress_turn[mid] = turn

        # ---------- 1. RECALL ----------
        if len(mice) > RECALL_MAX_ALIVE:
            self._few_alive_since = None
        elif self._few_alive_since is None:
            self._few_alive_since = turn
        if bool(self._p("enable_recall")) and 0 < len(mice) <= RECALL_MAX_ALIVE:
            total_coins = sum(int(m.get("pocket", {}).get("coins", 0)) for m in mice)
            min_r = min(math.hypot(int(m["position"][0]) - cx, int(m["position"][1]) - cy) for m in mice)
            all_stuck = all(
                (self.mem.mouse_stuck_turns.get(m["id"], 0) >= int(self._p("recall_stuck_turns")))
                or (len(self._recent_pos.get(m["id"], ())) >= 14 and len(set(self._recent_pos[m["id"]])) <= 3)
                for m in mice
            )
            all_hard_stuck = all(
                (self.mem.mouse_stuck_turns.get(m["id"], 0) >= 24)
                or (len(self._recent_pos.get(m["id"], ())) >= 16 and len(set(self._recent_pos[m["id"]])) <= 2)
                for m in mice
            )
            recall_evac_thr = int(self._p("recall_evac_threshold"))
            retry_budget = int(self._p("first_delivery_retry_budget")) if not self.mem.delivered_cargo else 0
            if turns_left >= max(retry_budget, int(self._p("recall_min_turns_left"))) and (turn - self._wave_start_turn) >= 15:
                if retry_budget and min_r >= radius * 0.42:
                    # Preserve a viable carrier. A longer outward detour is tolerated with cargo.
                    patience = 40 if total_coins else 22
                    if self._p("retry_protect_healthy") and any(
                            m.get("hp", 100) >= 75 or m.get("pocket", {}).get("cheese") for m in mice):
                        patience = max(52, patience)
                    stalled = all(turn - self._radial_gain_turn.get(m["id"], turn) >= patience for m in mice)
                    grace = int(self._p("retry_pair_grace"))
                    if grace and stalled:
                        stalled = turn - self._few_alive_since >= grace and all(
                            math.dist(self._recent_pos[m["id"]][0], (cx, cy))
                            - math.dist(m["position"], (cx, cy)) < 8 for m in mice)
                    if stalled and not self._defer_cargo_recall(mice, turn, patience):
                        return {"roundId": round_id, "turnNo": turn, "recall": True, "mice": []}
                if (all_hard_stuck and total_coins <= 1) or (all_stuck and total_coins == 0):
                    return {"roundId": round_id, "turnNo": turn, "recall": True, "mice": []}
                if (
                    total_coins <= 1
                    and min_r >= (float(self._p("recall_min_r")) if self._evac_this_wave >= recall_evac_thr else 235.0)
                    and (self._evac_this_wave >= recall_evac_thr or (len(mice) == 1 and total_coins == 0))
                ):
                    return {"roundId": round_id, "turnNo": turn, "recall": True, "mice": []}

        threats = self.mem.build_enemy_dash_threats()
        threat_cells = set(threats.keys())
        mv_by_id_now = {mv.get("mouseId"): mv for mv in (obs.get("moves") or [])}
        zero_colliders = {
            mid for mid, mv in mv_by_id_now.items()
            if mv.get("reason") == "collision" and int(mv.get("steps", 0)) == 0
        }

        cmds_by_id: Dict[str, dict] = {}
        reserved_ends: Set[Tuple[int, int]] = set()
        decided: Set[str] = set()

        # ---------- 2. EMERGENCY BALL ESCAPE FIRST, THEN IMMEDIATE HEAL ----------
        for m in mice:
            mid = m["id"]
            mx, my = int(m["position"][0]), int(m["position"][1])
            spd = mouse_speed(m)
            if (mx, my) in self._ball_danger:
                in_spawn = self._is_in_own_spawn(mx, my, turn)
                esc = self._emergency_ball_escape((mx, my), spd, in_spawn, reserved_ends)
                if esc:
                    cmds_by_id[mid] = {"id": mid, "path": [[px, py] for px, py in esc]}
                    reserved_ends.add(esc[-1])
                    decided.add(mid)

        for m in mice:
            mid = m["id"]
            if mid in decided:
                continue
            mx, my = int(m["position"][0]), int(m["position"][1])
            hp = int(m.get("hp", 100))
            cheese = int(m.get("pocket", {}).get("cheese", 0))
            coins = int(m.get("pocket", {}).get("coins", 0))
            if coins >= 3:
                heal_thr = int(self._p("carrier_heal_hp"))
            elif cheese >= 2:
                heal_thr = int(self._p("surplus_cheese_heal_hp"))
            else:
                heal_thr = int(self._p("heal_hp_threshold"))
            # Fix: standing on a freshly triggered hatch does NOT re-trigger it! Only rolling balls block heal.
            if hp <= heal_thr and cheese >= 1 and (mx, my) not in self._ball_danger:
                qty = 2 if (hp <= 45 and cheese >= 2) else 1
                cmds_by_id[mid] = {"id": mid, "heal": qty}
                reserved_ends.add((mx, my))
                decided.add(mid)

        # ---------- 3. FULL SQUAD COMBAT: 2v1/3v1 FOCUS-FIRE, ARMOR STRIP & BODYGUARD ----------
        enemies = list(self.mem.enemies.values())
        carriers = [
            (int(cm["position"][0]), int(cm["position"][1]))
            for cm in mice if int((cm.get("pocket") or {}).get("coins", 0)) >= 3
        ]
        in_ring_hunt = (turn - self._wave_start_turn) < int(self._p("spawn_ring_hunt_turns"))
        eff_combat_detour = max(float(self._p("combat_detour")), 22.0) if in_ring_hunt else float(self._p("combat_detour"))
        protect_carriers = bool(self._p("protect_carrier_fight"))
        counterdash_pol = int(self._p("counterdash_policy"))

        if bool(self._p("enable_combat")) and enemies:
            carrier_prot = int(self._p("carrier_coin_protect"))
            min_hp_fight = int(self._p("combat_min_hp"))
            express_coins = int(self._p("express_coins"))
            allow_boost = bool(self._p("allow_boost_kill"))
            allow_joint = bool(self._p("focus_fire_joint"))
            allow_strip = bool(self._p("armor_strip_2v1"))
            allow_poke_50 = bool(self._p("combat_poke_50"))

            scored_enemies = []
            for em in enemies:
                eid = str(em["id"])
                if int(em.get("immunityTurns", 0)) > 0:
                    continue
                ex, ey = int(em["position"][0]), int(em["position"][1])
                e_hp = int(em.get("hp", 100))
                e_arm = int((em.get("equipment") or {}).get("armor", 0)) > 0
                e_cd = int(em.get("dashCooldown", 0))
                e_coins = int((em.get("pocket") or {}).get("coins", 0))
                e_eq = sum(1 for v in (em.get("equipment") or {}).values() if int(v) > 0)
                near_carrier = protect_carriers and any(abs(ex - cx0) + abs(ey - cy0) <= 10 for cx0, cy0 in carriers)

                opts = []
                for m in mice:
                    mid = m["id"]
                    if mid in decided:
                        continue
                    coins_m = int((m.get("pocket") or {}).get("coins", 0))
                    hp_m = int(m.get("hp", 100))
                    if coins_m >= min(carrier_prot, express_coins) or hp_m < min_hp_fight:
                        continue
                    mx, my = int(m["position"][0]), int(m["position"][1])
                    d_me = abs(ex - mx) + abs(ey - my)
                    if not near_carrier and d_me + (math.hypot(ex - cx, ey - cy) - math.hypot(mx - cx, my - cy)) > eff_combat_detour + 4.0:
                        continue
                    res = self._find_dash_path(m, em, allow_boost=allow_boost)
                    if res is None:
                        continue
                    dpath, used_boost, raw_dmg = res
                    stop = dpath[-2] if len(dpath) >= 2 else (mx, my)
                    if stop in reserved_ends:
                        continue
                    stop_threats = threats.get(stop, ())
                    # Always forbid landing inside another ready enemy's counter-dash range
                    if any(str(te["id"]) != eid for te, _ in stop_threats):
                        continue
                    self_threat = any(str(te["id"]) == eid for te, _ in stop_threats)
                    if self_threat and counterdash_pol <= 0:
                        continue
                    has_armor_m = int((m.get("equipment") or {}).get("armor", 0)) > 0
                    opts.append((m, dpath, used_boost, raw_dmg, stop, self_threat, has_armor_m))

                if not opts:
                    continue

                def _counter_ok(grp_list, kill_flag: bool) -> bool:
                    for _, _, _, _, _, s_thr, has_arm_m in grp_list:
                        if not s_thr:
                            continue
                        if counterdash_pol == 0:
                            return False
                        if counterdash_pol == 1 and not has_arm_m:
                            return False
                        if counterdash_pol >= 2 and not (kill_flag or has_arm_m):
                            return False
                    return True

                chosen_group = None
                is_kill = False
                is_tactical = False

                # Check 1v1, 2v1, 3v1 kills with conservative armor handling (1st hit stripped by armor)
                max_n = min(3, len(opts)) if allow_joint else 1
                for n in range(1, max_n + 1):
                    best_grp = None
                    for grp in combinations(opts, n):
                        if len({o[4] for o in grp}) < n:
                            continue
                        if any(o[2] and not boost_worth_it(o[0], em, is_kill=True) for o in grp):
                            continue
                        if not _counter_ok(grp, True):
                            continue
                        dmgs = [o[3] for o in grp]
                        eff_dmg = sum(dmgs) - (max(dmgs) if e_arm else 0)
                        if eff_dmg < e_hp:
                            continue
                        if n == 1 and e_cd <= 0 and dmgs[0] < 50 and not near_carrier and not grp[0][6]:
                            continue
                        cost = (sum(1 for o in grp if o[2]), n, -eff_dmg)
                        if best_grp is None or cost < best_grp[0]:
                            best_grp = (cost, list(grp))
                    if best_grp is not None:
                        chosen_group = best_grp[1]
                        is_kill = True
                        break

                # 2v1 Armor Strip against armored cooldown enemies
                if not is_kill and allow_strip and e_arm and e_cd > 0 and len(opts) >= 2:
                    free_opts = [o for o in opts if not o[2] and not o[5] and int(o[0].get("hp", 100)) >= 80]
                    best_strip = None
                    for a, b in combinations(free_opts, 2):
                        if a[4] != b[4] and max(a[3], b[3]) >= 50:
                            sc = -(a[3] + b[3])
                            if best_strip is None or sc < best_strip[0]:
                                best_strip = (sc, [a, b])
                    if best_strip is not None:
                        chosen_group = best_strip[1]
                        is_tactical = True

                # Safe 50-dmg backstab against unarmored cooldown enemies
                if not is_kill and not is_tactical and allow_poke_50 and not e_arm and e_cd > 0:
                    free_pokes = [o for o in opts if not o[2] and o[3] >= 50 and _counter_ok([o], False)]
                    if free_pokes:
                        chosen_group = [max(free_pokes, key=lambda o: o[3])]
                        is_tactical = True

                if is_kill or is_tactical:
                    dodge_mult = 1.0 if e_cd > 0 else 0.70
                    ev = ((45.0 + e_coins * 14.0 + e_eq * 10.0) if is_kill else (18.0 + e_coins * 4.0)) * dodge_mult
                    if near_carrier:
                        ev += 35.0
                    scored_enemies.append((ev, eid, chosen_group))

            scored_enemies.sort(key=lambda t: -t[0])
            for _, eid, grp in scored_enemies:
                if any(o[0]["id"] in decided or o[4] in reserved_ends for o in grp):
                    continue
                if len({o[4] for o in grp}) < len(grp):
                    continue
                for m, dpath, used_boost, _, stop, _, _ in grp:
                    mid = m["id"]
                    mc: Dict[str, Any] = {"id": mid, "target": eid, "path": [[px, py] for px, py in dpath]}
                    if used_boost:
                        mc["boost"] = True
                    cmds_by_id[mid] = mc
                    reserved_ends.add(stop)
                    decided.add(mid)

        # ---------- 4. ARMOR-TRAIN LOOT + EXPRESS DELIVERY TO CENTER/EXIT ----------
        rem_mice = [m for m in mice if m["id"] not in decided]
        caps_lead = self._p("caps_lead")
        party_scouts = {}
        rem_mice.sort(
            key=lambda m: (
                -int(bool(self._groups and m["id"] == self._groups.guides[self._groups.members[m["id"]]])),
                -int(bool(caps_lead and (m.get("equipment") or {}).get("cap"))),
                -int((m.get("pocket") or {}).get("coins", 0)),
                math.hypot(int(m["position"][0]) - cx, int(m["position"][1]) - cy),
            )
        )

        claimed_loot: Set[Tuple[int, int]] = set()
        claimed_search: Set[Tuple[int, int]] = set()
        ally_path_pen_w = float(self._p("ally_path_penalty"))
        known_exits = list(self.mem.exit_cells)
        express_coins = int(self._p("express_coins"))
        express_r_inner = float(self._p("express_r_inner"))
        cheese_target = int(self._p("cheese_target"))
        fan_spread = float(self._p("fan_spread_rad"))
        fan_inner_r = float(self._p("fan_inner_r"))
        cap_mult = float(self._p("cap_priority_mult"))
        cheese_mult = float(self._p("cheese_priority_mult"))
        belt_mult = float(self._p("belt_priority_mult"))
        boots_mult = float(self._p("boots_priority_mult"))
        bag_mult = float(self._p("bag_priority_mult"))
        soft_outer_margin = float(self._p("soft_outer_margin"))
        fragile_uk = float(self._p("fragile_uk_cost"))
        enable_intercept = bool(self._p("enable_intercept"))
        intercept_max_dist = int(self._p("intercept_max_dist"))
        fog_probe = int(self._p("fog_probe_steps"))
        corridor_pol = int(self._p("blocked_corridor_policy"))
        escort_rad = int(self._p("escort_radius"))
        return_slack = float(self._p("return_slack_turns"))
        loot_cd = int(self._p("failed_loot_cooldown"))
        fan_slots = {m["id"]: idx for idx, m in enumerate(rem_mice)}

        # Dedicated carrier bodyguard assignment (if escort_radius > 0)
        escort_target_by_mid: Dict[str, Tuple[int, int]] = {}
        if escort_rad > 0 and len(rem_mice) >= 2:
            rich = [m for m in rem_mice if int((m.get("pocket") or {}).get("coins", 0)) >= 3]
            if rich:
                vip = max(rich, key=lambda vm: (int((vm.get("pocket") or {}).get("coins", 0)), -math.hypot(int(vm["position"][0]) - cx, int(vm["position"][1]) - cy)))
                vx, vy = int(vip["position"][0]), int(vip["position"][1])
                free_guards = [
                    gm for gm in rem_mice
                    if gm["id"] != vip["id"] and int((gm.get("pocket") or {}).get("coins", 0)) <= 1 and int(gm.get("hp", 100)) >= 75
                ]
                if free_guards:
                    guard = min(free_guards, key=lambda gm: abs(int(gm["position"][0]) - vx) + abs(int(gm["position"][1]) - vy))
                    if abs(int(guard["position"][0]) - vx) + abs(int(guard["position"][1]) - vy) > escort_rad:
                        escort_target_by_mid[guard["id"]] = (vx, vy)

        # Clean expired per-mouse failed loot cooldowns
        for fk in [k for k, exp_t in self._loot_blacklist.items() if turn >= exp_t]:
            del self._loot_blacklist[fk]

        sweep = self._ball_danger
        impact_lifetime = int(self._p("avoid_ball_impact_turns"))
        impact_sites = {pos for pos, seen in self.mem.ball_impacts.items()
                        if turn - seen < impact_lifetime}
        unverified_bags = (self.mem.bag_sites - self.mem.checked_bag_sites - self.mem.exit_cells
                           if self.cfg.get("wounded_bag_guard") else set())
        for m in rem_mice:
            mid = m["id"]
            party = self._groups.members[mid] if self._groups else 0
            scout_routes = party_scouts.setdefault(party, [])
            mx, my = int(m["position"][0]), int(m["position"][1])
            hp = int(m.get("hp", 100))
            spd = mouse_speed(m)
            pk = m.get("pocket") or {}
            eq = m.get("equipment") or {}
            coins = int(pk.get("coins", 0))
            cheese = int(pk.get("cheese", 0))
            has_boots = int(eq.get("boots", 0)) > 0
            has_belt = int(eq.get("belt", 0)) > 0
            has_armor = int(eq.get("armor", 0)) > 0
            has_cap = int(eq.get("cap", 0)) > 0
            blocked_for_mouse = impact_sites - {(mx, my)} if coins and hp <= 75 and not has_cap else set()
            if self._p("avoid_recent_hit_paths") and coins and hp <= 75 and not has_cap:
                blocked_for_mouse.update(self.mem.carrier_return_risk(
                    (mx, my), self.cfg.get("localize_ball_crossing")))
            if unverified_bags and not has_cap and (hp <= 50 or coins and hp <= 75):
                blocked_for_mouse.update(unverified_bags - {(mx, my)})
                nearby = [p for p in unverified_bags
                          if 0 < abs(p[0]-mx) + abs(p[1]-my) <= spd]
                if nearby:
                    self.bag_guard_events.append({"turn": turn, "id": mid, "nearby": nearby})
            self._ball_danger = sweep | blocked_for_mouse if blocked_for_mouse else sweep
            coin_cap = BASE_COIN_CAP + (BELT_BONUS if has_belt else 0)
            cheese_cap = BASE_CHEESE_CAP + (BELT_BONUS if has_belt else 0)

            in_spawn = self._is_in_own_spawn(mx, my, turn)
            if self._p("dead_end_teleport") and not in_spawn:
                follower = bool(self._groups and mid != self._groups.guides[party])
                if not follower or mid in self._groups.stranded:
                    occupied = {tuple(a["position"]) for a in mice if a["id"] != mid}
                    occupied.update(tuple(e["position"]) for e in enemies)
                    goal = min(known_exits, key=lambda p: math.dist((mx,my),p)) if known_exits else (cx,cy)
                    shortcut = portal_detour(self, m, goal, reserved_ends, occupied, follower)
                    if shortcut:
                        cmds_by_id[mid] = {"id": mid, "path": [list(q) for q in shortcut]}
                        reserved_ends.add(shortcut[-1])
                        continue
            if self._groups and mid != self._groups.guides[party]:
                trail = self._groups.follow(self, party, mid, (mx, my), spd, reserved_ends, cheese < cheese_cap)
                self.navigation_choices[mid] = {"turn": turn, "reason": "follow", "guide": self._groups.guides[party],
                                                "goal": trail[-1] if trail else None}
                for i, cell in enumerate(trail):
                    if cell in self.mem.exit_cells or (not has_boots and cell in self.mem.boots
                            or not has_cap and cell in self.mem.caps) and cell not in reserved_ends and cell not in self.mem.traps:
                        trail = trail[:i+1]
                        break
                if trail:
                    cmds_by_id[mid] = {"id": mid, "path": [list(p) for p in trail]}
                reserved_ends.add(trail[-1] if trail else (mx, my))
                continue
            hp_low_no_cap = (hp <= 50 and not has_cap)
            r_me = math.hypot(mx - cx, my - cy)

            force_center = turn < self._force_center_until.get(mid, 0)
            if known_exits:
                nearest_exit = min(known_exits, key=lambda p: abs(p[0] - mx) + abs(p[1] - my))
                est_turns_to_exit = (abs(nearest_exit[0] - mx) + abs(nearest_exit[1] - my)) * 1.35 / max(4.0, float(spd))
            else:
                nearest_exit = None
                est_turns_to_exit = (r_me * 1.75) / max(4.0, float(spd))
            express_mode = (
                force_center
                or coins >= express_coins
                or coins >= coin_cap
                or (coins >= 4 and r_me < express_r_inner)
                or (coins >= 1 and turns_left <= est_turns_to_exit + return_slack)
            )
            if nearest_exit is not None:
                target_goal = nearest_exit
                if r_me < 35.0 and (coins >= 2 or turns_left <= return_slack + 30.0):
                    express_mode = True
            elif mid in escort_target_by_mid and not express_mode:
                target_goal = escort_target_by_mid[mid]
            elif 0 <= cx < self._W and 0 <= cy < self._H and self._world_grid[cy, cx] in (CELL_FLOOR, CELL_WALL):
                target_goal = self._find_center_search_target(mx, my, cx, cy, radius, claimed_search)
            elif fan_spread > 0.02 and not express_mode and r_me > fan_inner_r and len(rem_mice) >= 2:
                base_ang = math.atan2(cy - my, cx - mx)
                offset = (fan_slots[mid] - 0.5 * (len(rem_mice) - 1)) * fan_spread
                ang = base_ang + offset
                r_tgt = max(60.0, r_me - 90.0)
                gx = max(2, min(self._W - 3, int(round(cx - math.cos(ang) * r_tgt))))
                gy = max(2, min(self._H - 3, int(round(cy - math.sin(ang) * r_tgt))))
                if self._world_grid[gy, gx] not in (CELL_WALL, CELL_SPAWN):
                    target_goal = (gx, gy)
                else:
                    target_goal = (cx, cy)
            else:
                target_goal = (cx, cy)

            loot_candidates: List[Tuple[int, float, Tuple[int, int]]] = []
            max_ld = int(self._p("max_loot_dist"))
            vis_bags_m = self._visited_bags.get(mid, set())
            rec_m = set(self._recent_pos.get(mid, ()))

            def _consider(
                tx: int,
                ty: int,
                base_val: float,
                max_detour: float,
                allow_recent: bool = False,
                allow_death_zone: bool = False,
                allow_ball_lane: bool = False,
                gear_priority: int = 0,
            ) -> None:
                if force_center or (tx, ty) in claimed_loot or (tx, ty) in self._ball_danger:
                    return
                if loot_cd > 0 and self._loot_blacklist.get((mid, (tx, ty)), 0) > turn:
                    return
                if not allow_death_zone and self._is_death_zone(tx, ty, turn):
                    return
                if not allow_ball_lane and self._ball_lane_memory.get((tx, ty), 0) > turn:
                    return
                if not allow_recent and (tx, ty) in rec_m:
                    return
                if (tx, ty) in self.mem.traps:
                    tk, af = self.mem.traps[(tx, ty)]
                    if tk == "hatch" and turn >= af - 1 and hp_low_no_cap:
                        return
                d = abs(tx - mx) + abs(ty - my)
                if d == 0 or d > max_ld:
                    return
                r_it = math.hypot(tx - cx, ty - cy)
                max_out = 10.0 if (hp_low_no_cap and cheese == 0) else float(self._p("max_loot_outward_dr"))
                if r_it > r_me + max_out:
                    return
                detour = d + (r_it - r_me)
                if detour > max_detour:
                    return
                sc = base_val / max(2.5, d + max(0.0, detour) * 0.7)
                loot_candidates.append((gear_priority, sc, (tx, ty)))

            bag_need = (coins < coin_cap) or (not has_belt) or (not has_boots) or (not has_cap)
            if hp_low_no_cap and cheese == 0:
                bag_det = 28.0 if express_mode else 38.0
            elif express_mode:
                bag_det = 8.0 if (not has_belt and coins >= express_coins) else 0.0
            else:
                bag_det = float(self._p("bag_detour")) if bag_need else 0.0

            boots_first = (self._p("boots_first") and not has_boots and
                           not (hp <= 50 and cheese == 0) and r_me > 15)
            if boots_first:
                # Extra walking that can pay for itself before reaching the exit.
                gain = min(r_me * 1.4, turns_left * spd) * BOOTS_BONUS / (spd + BOOTS_BONUS)
                for bx, by in self.mem.boots:
                    _consider(bx, by, 96.0 * boots_mult, gain, gear_priority=4)
                for bp in self.mem.bags:
                    stock = self.mem.bag_boot_stock.get(bp)
                    if stock == 0 or (bp in vis_bags_m and not stock):
                        continue
                    # Closed bags hide their contents. An earlier open bag can confirm boots.
                    chance = 1.0 if stock else 0.2
                    _consider(*bp, 96.0 * boots_mult, gain * chance, gear_priority=4 if stock else 2)

            if (self._p("caps_second") and not has_cap and not (hp <= 50 and not cheese)
                    and r_me > spd):
                for pos in self.mem.caps:
                    _consider(*pos, 94.0 * cap_mult, 24.0, gear_priority=3)
                for pos in self.mem.bags:
                    stock = self.mem.bag_cap_stock.get(pos)
                    if stock == 0 or (pos in vis_bags_m and not stock):
                        continue
                    if (self._p("cap_frontiers_only") and not stock and coins
                            and abs(pos[0] - mx) + abs(pos[1] - my) > spd):
                        continue
                    _consider(*pos, 94.0 * cap_mult, 24.0 if stock else 7.0,
                              allow_recent=bool(stock), gear_priority=3 if stock else 1)

            if bag_det > 0.0:
                for (bx, by) in self.mem.bags:
                    if (bx, by) in vis_bags_m:
                        continue
                    if express_mode and not (hp_low_no_cap and cheese == 0) and (bx, by) in self._bag_depleted_eq:
                        continue
                    _consider(bx, by, (96.0 if (not has_cap or not has_belt or not has_boots) else 65.0) * bag_mult, bag_det)

            if coins < coin_cap:
                if express_mode:
                    c_det = 4.0  # Only nearly on-path coins during express delivery
                else:
                    c_det = float(self._p("coin_detour")) if r_me > 130.0 else float(self._p("coin_detour_inner"))
                    if coins == 0 and r_me < 140.0 and turns_left > 240:
                        c_det = 38.0
                for (kx, ky), amt in self.mem.coins.items():
                    _consider(kx, ky, 48.0 * min(amt, coin_cap - coins), c_det)

            if cheese < cheese_cap and (cheese < cheese_target or (hp <= 50 and cheese == 0)):
                if cheese == 0:
                    ch_det = 28.0 if express_mode and hp <= 50 else (10.0 if express_mode else (45.0 if hp_low_no_cap else float(self._p("cheese_detour_zero"))))
                    ch_val = 110.0 if hp_low_no_cap else 64.0
                elif cheese < 2:
                    ch_det = 10.0 if express_mode else float(self._p("cheese_detour_one"))
                    ch_val = 36.0
                else:
                    ch_det = 0.0 if express_mode else max(6.0, float(self._p("cheese_detour_one")) * 0.5)
                    ch_val = 22.0
                if ch_det > 0.0:
                    for (kx, ky) in self.mem.cheese:
                        _consider(kx, ky, ch_val * cheese_mult, ch_det, allow_death_zone=(hp_low_no_cap and cheese == 0))

            if not express_mode:
                eq_det = float(self._p("equip_detour"))
                if not has_cap:
                    for (kx, ky) in self.mem.caps:
                        _consider(kx, ky, 92.0 * cap_mult, eq_det)
                if not has_belt:
                    for (kx, ky) in self.mem.belts:
                        _consider(kx, ky, 88.0 * belt_mult, eq_det)
                if not has_boots:
                    for (kx, ky) in self.mem.boots:
                        _consider(kx, ky, 76.0 * boots_mult, eq_det)
                if not has_armor:
                    for (kx, ky) in self.mem.armors:
                        _consider(kx, ky, 36.0, eq_det * 0.7)

            if self._groups and r_me > spd and not force_center:
                free_pocket = any(
                    self._groups.members[a["id"]] == party
                    and a.get("pocket", {}).get("cheese", 0) < BASE_CHEESE_CAP + BELT_BONUS * bool(a.get("equipment", {}).get("belt"))
                    for a in mice)
                if free_pocket:
                    for pos, amount in (self.mem.bag_cheese_stock | self.mem.cheese).items():
                        dist = abs(mx-pos[0]) + abs(my-pos[1])
                        # The follower with room will stop on this confirmed trail.
                        if cheese >= cheese_cap and pos in self._groups.trails[mid]:
                            continue
                        branch = self._groups.goals.get(party)
                        destination = branch[-1] if branch and not express_mode else target_goal
                        extra = (dist + abs(pos[0]-destination[0]) + abs(pos[1]-destination[1])
                                 - abs(mx-destination[0]) - abs(my-destination[1]))
                        if cheese and extra > (4 if express_mode else spd):
                            continue
                        if (0 < dist <= max_ld and amount > 0 and pos not in claimed_loot
                                and pos not in self.mem.traps and pos not in self._ball_danger
                                and self._loot_blacklist.get((mid, pos), 0) <= turn):
                            loot_candidates.append((2, (120.0 + min(amount, 4)) / dist, pos))

            # En-route escort backstab intercept (bodyguard & spawn-ring pressure)
            if (
                bool(self._p("enable_combat"))
                and enable_intercept
                and not express_mode
                and coins < int(self._p("carrier_coin_protect"))
                and hp >= int(self._p("combat_min_hp"))
                and int(m.get("dashCooldown", 0)) <= 1
            ):
                for em in enemies:
                    if int(em.get("immunityTurns", 0)) > 0:
                        continue
                    ex, ey = int(em["position"][0]), int(em["position"][1])
                    d = abs(ex - mx) + abs(ey - my)
                    if d > intercept_max_dist or d <= 1:
                        continue
                    r_e = math.hypot(ex - cx, ey - cy)
                    near_carrier = protect_carriers and any(abs(ex - cx0) + abs(ey - cy0) <= 10 for cx0, cy0 in carriers)
                    if not near_carrier and d + (r_e - r_me) > eff_combat_detour:
                        continue
                    e_hp = int(em.get("hp", 100))
                    e_coins = int((em.get("pocket") or {}).get("coins", 0))
                    allies_near = sum(
                        1 for al in mice
                        if abs(int(al["position"][0]) - ex) + abs(int(al["position"][1]) - ey) <= 13
                    )
                    if e_hp <= 75 or e_coins >= 2 or allies_near >= 2 or near_carrier or in_ring_hunt:
                        ef = NAME_TO_DIR.get(em.get("facing", "up"), 0)
                        efx, efy = self.mem.dir_vec(ef)
                        for step_b in (2, 1, 3):
                            bx, by = ex - efx * step_b, ey - efy * step_b
                            if 0 <= bx < self._W and 0 <= by < self._H and self._world_grid[by, bx] == CELL_FLOOR:
                                bonus = 35.0 if near_carrier else 0.0
                                _consider(bx, by, 68.0 + e_coins * 14.0 + bonus, eff_combat_detour, allow_recent=True, allow_death_zone=True, allow_ball_lane=True)
                                break

            full_path: List[Tuple[int, int]] = []
            route_reason = "supply"
            if (self._p("wounded_supply_search") and coins and hp_low_no_cap and not cheese
                    and not (self.mem.exit_cells and min(
                        abs(mx - x) + abs(my - y) for x, y in self.mem.exit_cells) <= spd)):
                full_path = self._wounded_supply_path((mx, my), claimed_loot | reserved_ends)
                if full_path:
                    claimed_loot.add(full_path[-1])
            if not full_path and self._groups and r_me > 20 and not hp_low_no_cap:
                full_path = self._groups.reconnect(self, party, (mx, my), in_spawn, turn)
                route_reason = "reconnect"
            if not full_path and loot_candidates:
                loot_candidates.sort(key=lambda item: (-item[0], -item[1]))
                seen_lt: Set[Tuple[int, int]] = set()
                tried = 0
                max_tries = 3 if loot_cd > 0 else 1
                for _, _, lt in loot_candidates:
                    if lt in seen_lt:
                        continue
                    seen_lt.add(lt)
                    tried += 1
                    p_loot = self._local_bfs_path(
                        (mx, my), lt, max_steps=max_ld + 18,
                        allow_own_spawn=in_spawn, avoid_danger=True,
                        avoid_hatches=True, allow_unknown=True,
                    )
                    if p_loot:
                        route_reason = "loot"
                        full_path = p_loot
                        claimed_loot.add(lt)
                        break
                    if loot_cd > 0:
                        self._loot_blacklist[(mid, lt)] = turn + loot_cd
                    if tried >= max_tries:
                        break

            reroute_temp_pen: List[Tuple[int, int, float]] = []
            if corridor_pol == 2 and (mid in zero_colliders or self.mem.mouse_stuck_turns.get(mid, 0) >= 2):
                self._path_cache.pop(mid, None)
                for rx, ry in reserved_ends:
                    if 0 <= rx < self._W and 0 <= ry < self._H and (rx, ry) != (mx, my):
                        reroute_temp_pen.append((rx, ry, float(self._world_pen[ry, rx])))
                        self._world_pen[ry, rx] += 60.0
            for rx, ry in blocked_for_mouse:
                if 0 <= rx < self._W and 0 <= ry < self._H:
                    reroute_temp_pen.append((rx, ry, float(self._world_pen[ry, rx])))
                    self._world_pen[ry, rx] = 1e6

            marching = not full_path
            if (not full_path and self._groups and not express_mode and r_me > 20
                    and not any(abs(mx-x)+abs(my-y) <= spd for x, y in known_exits)):
                full_path = self._groups.path(self, m, in_spawn)
                route_reason = "group_frontier"
            if marching and not full_path:
                uk_ovr = max(1.75, fragile_uk) if (hp_low_no_cap and cheese == 0) else 0.0
                planner = self._plan_freespace
                route_reason = "toward_exit"
                if (turn < self._delivery_recovery_until.get(mid, 0) and coins and not (hp_low_no_cap and not cheese)
                        and not self.cfg.get("branch_escape")
                        and not (self.cfg.get("ring_passages") and (self._W, self._H) == (823, 823)
                                 and 192 < r_me <= 230 and math.dist(target_goal, (cx, cy)) <= 8)):
                    planner = self._plan_delivery_recovery
                    route_reason = "delivery_recovery"
                full_path = planner(
                    mid, (mx, my), target_goal,
                    allow_own_spawn=in_spawn,
                    center=(float(cx), float(cy)),
                    radius=radius,
                    hp_low_no_cap=hp_low_no_cap,
                    soft_outer_r=0.0,
                    unknown_cost_override=uk_ovr,
                )

            self.navigation_choices[mid] = {"turn": turn, "reason": route_reason,
                                            "goal": full_path[-1] if full_path else None}
            for rx, ry, old_pen in reversed(reroute_temp_pen):
                self._world_pen[ry, rx] = old_pen

            pref_vec: Optional[Tuple[int, int]] = None
            if enemies:
                near_e = min(enemies, key=lambda e: abs(int(e["position"][0]) - mx) + abs(int(e["position"][1]) - my))
                ned = abs(int(near_e["position"][0]) - mx) + abs(int(near_e["position"][1]) - my)
                if ned <= 12:
                    dx_e = int(near_e["position"][0]) - mx
                    dy_e = int(near_e["position"][1]) - my
                    pref_vec = ((1 if dx_e > 0 else -1), 0) if abs(dx_e) >= abs(dy_e) else (0, (1 if dy_e > 0 else -1))

            carrier_avoid = threat_cells if (express_mode or coins >= int(self._p("carrier_coin_protect"))) else None
            step_path = self._step_from_path(
                (mx, my), full_path, spd,
                allow_own_spawn=in_spawn,
                reserved_ends=reserved_ends,
                carrier_threat_cells=carrier_avoid,
                prefer_facing_vec=pref_vec,
            )

            # Guaranteed spawn exit & blocked_corridor_policy == 1 sidestep
            if not step_path and ((corridor_pol >= 1 and full_path and (mx, my) in reserved_ends) or (in_spawn and turn - self._wave_start_turn >= 2)):
                best_side = None
                for dx, dy in DIR_VEC:
                    nx, ny = mx + dx, my + dy
                    if not (0 <= nx < self._W and 0 <= ny < self._H):
                        continue
                    c_g = self._world_grid[ny, nx]
                    if c_g == CELL_WALL or (c_g == CELL_SPAWN and not in_spawn):
                        continue
                    if (nx, ny) in reserved_ends or (nx, ny) in self._ball_danger:
                        continue
                    tr = self.mem.traps.get((nx, ny))
                    if tr and tr[0] == "hatch" and turn >= tr[1] - 1:
                        continue
                    prio = 0 if (in_spawn and c_g != CELL_SPAWN) else 1
                    d_c = abs(nx - cx) + abs(ny - cy)
                    cand = (prio, d_c, [(nx, ny)])
                    if best_side is None or cand < best_side:
                        best_side = cand
                if best_side is not None:
                    step_path = best_side[2]

            # fog_probe_steps > 0: limit blind fog intrusion to N unknown cells per turn (keep full speed on explored floor)
            if fog_probe > 0 and step_path:
                unk_in_step = 0
                cut_idx = len(step_path)
                for s_i, (sx_i, sy_i) in enumerate(step_path):
                    if 0 <= sx_i < self._W and 0 <= sy_i < self._H and self._world_grid[sy_i, sx_i] == CELL_VOID:
                        unk_in_step += 1
                        if unk_in_step > fog_probe:
                            cut_idx = max(1, s_i)
                            break
                step_path = step_path[:cut_idx]

            collecting_now = bool(not marching and step_path and step_path[-1] == full_path[-1])
            needs_cheese = hp_low_no_cap and not cheese and not marching
            if (caps_lead and not has_cap and step_path and scout_routes and not needs_cheese and not collecting_now
                    and (marching or not self._p("cap_frontiers_only"))
                    and not any(p in self.mem.exit_cells for p in step_path)):
                step_path = self._follow_capped_scout((mx, my), step_path, scout_routes, reserved_ends,
                                                     self.mem.mouse_stuck_turns.get(mid, 0))
            if step_path:
                if caps_lead and has_cap:
                    recent = self._recent_pos.get(mid, ())
                    advanced = len(recent) < 2 or recent[-2] != (mx, my)
                    scout_routes.append(((mx, my), step_path, advanced))
                cmds_by_id[mid] = {"id": mid, "path": [[px, py] for px, py in step_path]}
                reserved_ends.add(step_path[-1])
                if ally_path_pen_w > 0.0:
                    for px, py in full_path[:20]:
                        if 0 <= px < self._W and 0 <= py < self._H and self._world_pen[py, px] < 10.0:
                            if self._world_pen[py, px] <= self._untested_pen[py, px]:
                                self._dirty_pen.append((px, py))
                            add_p = ally_path_pen_w * 0.08 if (px, py) in self.mem.proven_safe else ally_path_pen_w
                            self._world_pen[py, px] += add_p
            elif pref_vec is not None:
                for d_idx, dv in enumerate(DIR_VEC):
                    if dv == pref_vec:
                        cmds_by_id[mid] = {"id": mid, "facing": DIR_NAMES[d_idx]}
                        break
                reserved_ends.add((mx, my))
            else:
                reserved_ends.add((mx, my))

        self._ball_danger = sweep
        if self._p("leave_hatch"):
            for m in mice:
                mid, start = m["id"], tuple(m["position"])
                trap = self.mem.traps.get(start)
                if not trap or trap[0] != "hatch":
                    continue
                margin = self._p("hatch_exit_margin")
                if margin is not None and turn + margin < trap[1]:
                    continue
                cmd = cmds_by_id.get(mid, {})
                path = cmd.get("path", ())
                if cmd.get("target"):
                    path = path[:-1]
                if path and tuple(path[-1]) != start:
                    continue
                if cmd.get("heal") and turn + 1 < trap[1]:
                    continue
                occupied = {tuple(a["position"]) for a in mice if a["id"] != mid}
                occupied.update(tuple(e["position"]) for e in enemies)
                options = []
                for dx, dy in DIR_VEC:
                    x, y = pos = start[0]+dx, start[1]+dy
                    if not (0 <= x < self._W and 0 <= y < self._H):
                        continue
                    if (self._world_grid[y, x] not in (CELL_FLOOR, CELL_EXIT) or pos in reserved_ends
                            or pos in occupied or pos in sweep or pos in self.mem.traps
                            or pos in self.mem.temp_blocked or pos in self.mem.forbidden_cells or pos in self.mem.wall_cells):
                        continue
                    options.append((pos not in self.mem.exit_cells, pos not in self.mem.proven_safe,
                                    pos in threat_cells, math.hypot(x-cx, y-cy), pos))
                if options:
                    end = min(options)[-1]
                    cmds_by_id[mid] = {"id": mid, "path": [list(end)]}
                    reserved_ends.add(end)
        self.mem.last_cmd_paths = {
            mid: [(int(p[0]), int(p[1])) for p in mc["path"]]
            for mid, mc in cmds_by_id.items()
            if mc.get("path")
        }
        return {"roundId": round_id, "turnNo": turn, "mice": list(cmds_by_id.values())}
