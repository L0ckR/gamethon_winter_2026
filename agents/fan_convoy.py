"""exp_047_fan_convoy: 3-Phase Directed Radial Fan + Corner-Peeking FOV + Team Focus-Fire Convoy.

Upgrades over exp_046_center_convoy:
1. Unified Squad Ray-Fan Controller ("Снежинка-веер к центру"):
   - Phase 1 (r > 0.78*R, crossing crowded outer ring): tight combat formation (±4.6 deg, mutual dash range)
     so 2-3 mice instantly focus-kill nearby rivals and cannot be picked off solo.
   - Phase 2 (0.22*R < r <= 0.78*R, deep labyrinth): 5-ray fan (±20.6 deg around spawn->center vector)
     sweeping parallel corridors synchronously -> 4x map/bag/coin discovery & fast shared-memory bypass of dead ends!
   - Phase 3 (r <= 0.22*R): all rays converge onto evacuationCells; squad ambushes rival 5-7 coin carriers
     right outside the exit (denying -106 pts, putting rival on respawn CD, looting their full bag!).
2. Corner-Peeking & Blind-Ball Scan Facing Optimizer (PDF Fig. 2):
   - Scores arrival facing (via free L-corner swap or spare-step pivot) for:
     (a) facing threatening enemies within 13 cells (prevents 50-dmg backstabs & aligns dash),
     (b) corner-peek bonus (standing next to a wall facing parallel to it -> peeks 1 cell ahead into perpendicular corridors!),
     (c) maximum unknown-fog cells illuminated (spots blind rolling balls early!).
3. Zero-Suicide Focus-Fire Combat:
   - Never wanders solo off-route for coin-flip trades; intercepts ONLY with 2-on-1 focus support, wounded (<=50 HP),
     or high-value rival carriers (coins >= 4), while taking all free 1-turn lethal/backstab dashes.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Any, Dict, List, Optional, Set, Tuple

from agents.center_convoy import CenterConvoyAgent
from sim.constants import (
    BASE_CHEESE_CAP,
    BASE_COIN_CAP,
    BELT_BONUS,
    CELL_FLOOR,
    CELL_SPAWN,
    CELL_VOID,
    CELL_WALL,
    DIR_NAMES,
    DIR_VEC,
    NAME_TO_DIR,
    RECALL_MAX_ALIVE,
    mouse_speed,
)


class FanConvoyAgent(CenterConvoyAgent):
    """Unified squad controller: 3-phase directed radial fan + corner-peeking + focus-fire."""

    name = "fan_convoy"

    DEFAULT_PARAMS: Dict[str, Any] = {
        **CenterConvoyAgent.DEFAULT_PARAMS,
        # 3-phase directed fan geometry
        "fan_ring_frac": 0.78,          # r > 0.78*R -> tight formation crossing outer ring
        "fan_converge_frac": 0.22,      # r <= 0.22*R -> converge onto exit hub
        "fan_ring_half_rad": 0.08,      # +-4.6 deg tight mutual-dash pack on ring
        "fan_mid_half_rad": 0.36,       # +-20.6 deg wide 5-ray exploration fan in mid-maze
        "fan_lookahead": 68.0,          # radial slide distance for ray guide point
        "ally_path_penalty": 0.65,      # stronger parallel-corridor spread
        # Corner-peeking FOV
        "enable_corner_peek": True,
        # Tighter, zero-suicide en-route combat
        "combat_detour": 11.0,
        "intercept_max_dist": 10,
        "center_ambush_r": 95.0,
    }

    def _reset_internal(self) -> None:
        super()._reset_internal()
        self._wave_base_angle: Optional[float] = None
        self._mouse_ray_slot: Dict[str, float] = {}

    # ------------------------------------------------------------------ ray-fan assignment
    def _assign_ray_slots(self, mice: List[dict], cx: float, cy: float) -> None:
        """Assign persistent symmetric ray slots [-1..+1] across the current wave's mice."""
        if not mice:
            return
        if self._wave_base_angle is None:
            avg_x = sum(float(m["position"][0]) for m in mice) / len(mice)
            avg_y = sum(float(m["position"][1]) for m in mice) / len(mice)
            self._wave_base_angle = math.atan2(avg_y - cy, avg_x - cx)

        missing = [m for m in mice if m["id"] not in self._mouse_ray_slot]
        if missing:
            def _rel_ang(m: dict) -> float:
                a = math.atan2(float(m["position"][1]) - cy, float(m["position"][0]) - cx) - self._wave_base_angle
                return math.atan2(math.sin(a), math.cos(a))

            ordered = sorted(mice, key=_rel_ang)
            n = len(ordered)
            if n == 1:
                self._mouse_ray_slot[ordered[0]["id"]] = 0.0
            else:
                for i, m in enumerate(ordered):
                    self._mouse_ray_slot[m["id"]] = -1.0 + 2.0 * (i / (n - 1))

    def _ray_waypoint(
        self,
        mid: str,
        mx: int,
        my: int,
        cx: int,
        cy: int,
        radius: float,
        r_me: float,
    ) -> Optional[Tuple[int, int]]:
        """Compute a guaranteed non-wall guide point along this mouse's directed radial ray."""
        if self._wave_base_angle is None:
            return None
        conv_r = radius * float(self._p("fan_converge_frac"))
        if r_me <= conv_r:
            return None

        ring_r = radius * float(self._p("fan_ring_frac"))
        slot = self._mouse_ray_slot.get(mid, 0.0)
        if abs(slot) < 1e-4:
            return None

        if r_me > ring_r:
            half_rad = float(self._p("fan_ring_half_rad"))
        else:
            t_in = (r_me - conv_r) / max(1.0, ring_r - conv_r)
            bell = math.sin(math.pi * min(1.0, max(0.0, t_in)))
            half_rad = float(self._p("fan_ring_half_rad")) + (
                float(self._p("fan_mid_half_rad")) - float(self._p("fan_ring_half_rad"))
            ) * max(0.35, bell)

        ang = self._wave_base_angle + slot * half_rad
        r_tgt = max(conv_r * 0.5, r_me - float(self._p("fan_lookahead")))
        gx = int(round(cx + math.cos(ang) * r_tgt))
        gy = int(round(cy + math.sin(ang) * r_tgt))

        W, H = self._W, self._H
        g = self._world_grid
        gx = max(2, min(W - 3, gx))
        gy = max(2, min(H - 3, gy))

        if g[gy, gx] not in (CELL_WALL, CELL_SPAWN):
            return (gx, gy)
        for rad in range(1, 9):
            for dy in range(-rad, rad + 1):
                for dx in (-rad, rad) if abs(dy) < rad else range(-rad, rad + 1):
                    nx, ny = gx + dx, gy + dy
                    if 1 <= nx < W - 1 and 1 <= ny < H - 1 and g[ny, nx] not in (CELL_WALL, CELL_SPAWN):
                        return (nx, ny)
        return None

    # ------------------------------------------------------------------ Corner-Peeking FOV optimizer
    def _choose_peek_facing(
        self,
        ex: int,
        ey: int,
        cx: int,
        cy: int,
        enemies: List[dict],
    ) -> Optional[Tuple[int, int]]:
        """Choose best arrival facing (dx, dy) for enemy defense/dash alignment or PDF Fig. 2 corner-peeking."""
        if enemies:
            near_e = min(enemies, key=lambda e: abs(int(e["position"][0]) - ex) + abs(int(e["position"][1]) - ey))
            ned = abs(int(near_e["position"][0]) - ex) + abs(int(near_e["position"][1]) - ey)
            if ned <= 13:
                dx_e = int(near_e["position"][0]) - ex
                dy_e = int(near_e["position"][1]) - ey
                if abs(dx_e) >= abs(dy_e):
                    return (1, 0) if dx_e > 0 else (-1, 0)
                return (0, 1) if dy_e > 0 else (0, -1)

        if not bool(self._p("enable_corner_peek")):
            return None

        g = self._world_grid
        W, H = self._W, self._H
        to_cx, to_cy = float(cx - ex), float(cy - ey)
        norm_c = max(1.0, math.hypot(to_cx, to_cy))
        to_cx /= norm_c
        to_cy /= norm_c

        best_score = -1e9
        best_vec: Optional[Tuple[int, int]] = None

        for fdx, fdy in DIR_VEC:
            ldx, ldy = -fdy, fdx
            rdx, rdy = fdy, -fdx

            sc = 3.5 * (fdx * to_cx + fdy * to_cy)

            nx1, ny1 = ex + fdx, ey + fdy
            if 0 <= nx1 < W and 0 <= ny1 < H and g[ny1, nx1] != CELL_WALL:
                lx, ly = ex + ldx, ey + ldy
                rx, ry = ex + rdx, ey + rdy
                wall_left = (0 <= lx < W and 0 <= ly < H and g[ly, lx] == CELL_WALL)
                wall_right = (0 <= rx < W and 0 <= ry < H and g[ry, rx] == CELL_WALL)
                if wall_left or wall_right:
                    side_unk = 0
                    for sdx, sdy in ((ldx, ldy), (rdx, rdy)):
                        for k in (1, 2, 3, 4, 6):
                            px, py = nx1 + sdx * k, ny1 + sdy * k
                            if not (0 <= px < W and 0 <= py < H):
                                break
                            c = g[py, px]
                            if c == CELL_WALL:
                                break
                            if c == CELL_VOID:
                                side_unk += 1
                    if side_unk > 0:
                        sc += 10.0 + 2.5 * side_unk

            fog_hits = 0
            for k in (2, 4, 6, 8):
                for lat in (-2, 0, 2):
                    px = ex + fdx * k + ldx * lat
                    py = ey + fdy * k + ldy * lat
                    if 0 <= px < W and 0 <= py < H and g[py, px] == CELL_VOID:
                        fog_hits += 1
            sc += 1.4 * fog_hits

            if sc > best_score:
                best_score = sc
                best_vec = (fdx, fdy)

        return best_vec

    def _apply_free_l_corner_swap(
        self,
        start: Tuple[int, int],
        step_path: List[Tuple[int, int]],
        prefer_vec: Optional[Tuple[int, int]],
        allow_own_spawn: bool,
    ) -> List[Tuple[int, int]]:
        """If the final 2 steps form an L-corner, swap order to end facing `prefer_vec` at 0 step cost."""
        if prefer_vec is None or len(step_path) < 2:
            return step_path
        ex, ey = step_path[-1]
        p1 = step_path[-2]
        if (ex - p1[0], ey - p1[1]) == prefer_vec:
            return step_path
        p0 = step_path[-3] if len(step_path) >= 3 else start
        dx_tot, dy_tot = ex - p0[0], ey - p0[1]
        if abs(dx_tot) != 1 or abs(dy_tot) != 1:
            return step_path
        alt = (p0[0] + dx_tot, p0[1]) if p1[0] == p0[0] else (p0[0], p0[1] + dy_tot)
        if (ex - alt[0], ey - alt[1]) != prefer_vec:
            return step_path
        ax, ay = alt
        if not (0 <= ax < self._W and 0 <= ay < self._H):
            return step_path
        c = self._world_grid[ay, ax]
        if c == CELL_WALL or (c == CELL_SPAWN and not allow_own_spawn):
            return step_path
        if (ax, ay) in self._ball_danger:
            return step_path
        if (ax, ay) in self.mem.traps and self.mem.turn_no >= self.mem.traps[(ax, ay)][1] - 1:
            return step_path
        swapped = list(step_path)
        swapped[-2] = alt
        return swapped

    # ------------------------------------------------------------------ main turn loop
    def act(self, obs: dict) -> dict:
        self.mem.update(obs)
        self._ensure_world_grid(obs)

        round_id = obs.get("roundId", "")
        turn = int(obs.get("turnNo", 0))
        mice = obs.get("mice") or []

        if not mice:
            self._evac_this_wave = 0
            self._prev_alive_count = 0
            self._prev_mice_ids.clear()
            self._path_cache.clear()
            self._wave_base_angle = None
            self._mouse_ray_slot.clear()
            return {"roundId": round_id, "turnNo": turn, "mice": []}

        cur_ids = {m["id"] for m in mice}
        if self._prev_alive_count == 0:
            self._evac_this_wave = 0
            self._wave_start_turn = turn
            self._path_cache.clear()
            self._recent_pos.clear()
            self._visited_bags.clear()
            self._best_r.clear()
            self._last_progress_turn.clear()
            self._force_center_until.clear()
            self._loot_blacklist.clear()
            self._wave_base_angle = None
            self._mouse_ray_slot.clear()
        else:
            mv_by_id = {mv.get("mouseId"): mv for mv in (obs.get("moves") or [])}
            for gone_id in (self._prev_mice_ids - cur_ids):
                mv = mv_by_id.get(gone_id)
                if mv is not None and mv.get("alive") is True and mv.get("reason") not in ("dead", "recalled"):
                    self._evac_this_wave += 1
        self._prev_alive_count = len(mice)
        self._prev_mice_ids = cur_ids

        # Visited-bag anti-oscillation tracking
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
        self._assign_ray_slots(mice, float(cx), float(cy))
        turns_left = max(1, self.mem.max_turns - turn)

        # Progress & loop detection
        no_prog_lim = int(self._p("no_progress_reset_turns"))
        for m in mice:
            mid = m["id"]
            mx, my = int(m["position"][0]), int(m["position"][1])
            dq = self._recent_pos.setdefault(mid, deque(maxlen=16))
            dq.append((mx, my))
            r_now = math.hypot(mx - cx, my - cy)
            if r_now < self._best_r.get(mid, 1e9) - 2.0:
                self._best_r[mid] = r_now
                self._last_progress_turn[mid] = turn
            elif mid not in self._last_progress_turn:
                self._last_progress_turn[mid] = turn

            is_looping = (len(dq) >= 12 and len(set(dq)) <= 4)
            is_stalled = (turn - self._last_progress_turn[mid] >= no_prog_lim)
            if (is_looping or is_stalled) and turn >= self._force_center_until.get(mid, 0):
                self._force_center_until[mid] = turn + 18
                self._path_cache.pop(mid, None)
                self._last_progress_turn[mid] = turn - no_prog_lim // 2

        # ---------- 1. MULTI-WAVE RECALL CHECK ----------
        if bool(self._p("enable_recall")) and 0 < len(mice) <= RECALL_MAX_ALIVE:
            total_coins = sum(int(m.get("pocket", {}).get("coins", 0)) for m in mice)
            min_r = min(math.hypot(int(m["position"][0]) - cx, int(m["position"][1]) - cy) for m in mice)
            all_stuck = all(
                (self.mem.mouse_stuck_turns.get(m["id"], 0) >= int(self._p("recall_stuck_turns")))
                or (len(self._recent_pos.get(m["id"], ())) >= 16 and len(set(self._recent_pos[m["id"]])) <= 3)
                for m in mice
            )
            all_hard_stuck = all(
                (self.mem.mouse_stuck_turns.get(m["id"], 0) >= 32)
                or (len(self._recent_pos.get(m["id"], ())) >= 16 and len(set(self._recent_pos[m["id"]])) <= 2)
                for m in mice
            )
            if turns_left >= int(self._p("recall_min_turns_left")) and (turn - self._wave_start_turn) >= 15:
                if all_hard_stuck or (all_stuck and total_coins <= 2):
                    return {"roundId": round_id, "turnNo": turn, "recall": True, "mice": []}
                if (
                    total_coins <= 1
                    and min_r >= (float(self._p("recall_min_r")) if self._evac_this_wave >= 2 else 225.0)
                    and (self._evac_this_wave >= 2 or (len(mice) == 1 and total_coins == 0))
                ):
                    return {"roundId": round_id, "turnNo": turn, "recall": True, "mice": []}
                if self._evac_this_wave >= 3 and len(mice) == 1 and min_r >= 240.0 and total_coins <= 3 and turns_left >= 250:
                    return {"roundId": round_id, "turnNo": turn, "recall": True, "mice": []}

        threats = self.mem.build_enemy_dash_threats()
        threat_cells = set(threats.keys())
        cmds_by_id: Dict[str, dict] = {}
        reserved_ends: Set[Tuple[int, int]] = set()
        decided: Set[str] = set()

        # ---------- 2. PRIORITY HP = 100 CHEESE SHIELD ----------
        for m in mice:
            mid = m["id"]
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

            on_ball = (mx, my) in self._ball_danger
            on_hatch = (mx, my) in self.mem.traps and self.mem.traps[(mx, my)][0] == "hatch" and turn >= self.mem.traps[(mx, my)][1]
            if hp <= heal_thr and cheese >= 1 and not on_ball and not on_hatch:
                qty = 2 if (hp <= 45 and cheese >= 2) else 1
                cmds_by_id[mid] = {"id": mid, "heal": qty}
                reserved_ends.add((mx, my))
                decided.add(mid)

        # ---------- 3. ZERO-SUICIDE FOCUS-FIRE & RIVAL CARRIER TAKEDOWN ----------
        enemies = list(self.mem.enemies.values())
        if bool(self._p("enable_combat")) and enemies:
            carrier_prot = int(self._p("carrier_coin_protect"))
            min_hp_fight = int(self._p("combat_min_hp"))
            allow_boost = bool(self._p("allow_boost_kill"))
            combat_detour = float(self._p("combat_detour"))
            ambush_r = float(self._p("center_ambush_r"))

            enemy_options: Dict[str, List[Tuple[dict, List[Tuple[int, int]], bool, int]]] = {}
            for em in enemies:
                eid = str(em["id"])
                if int(em.get("immunityTurns", 0)) > 0:
                    continue
                ex, ey = int(em["position"][0]), int(em["position"][1])
                r_e = math.hypot(ex - cx, ey - cy)
                opts = []
                for m in mice:
                    mid = m["id"]
                    if mid in decided:
                        continue
                    mx, my = int(m["position"][0]), int(m["position"][1])
                    r_m = math.hypot(mx - cx, my - cy)
                    d_me = abs(ex - mx) + abs(ey - my)
                    if d_me + (r_e - r_m) > combat_detour + 6.0 and d_me > 10:
                        continue
                    res = self._find_dash_path(m, em, allow_boost=allow_boost)
                    if res is not None:
                        opts.append((m, res[0], res[1], res[2]))
                if opts:
                    enemy_options[eid] = opts

            scored_enemies = []
            for eid, opts in enemy_options.items():
                em = self.mem.enemies[eid]
                ex, ey = int(em["position"][0]), int(em["position"][1])
                r_e = math.hypot(ex - cx, ey - cy)
                e_hp = int(em.get("hp", 100))
                e_arm = int(em.get("equipment", {}).get("armor", 0)) > 0
                e_cd = int(em.get("dashCooldown", 0))
                e_coins = int(em.get("pocket", {}).get("coins", 0))
                e_eq = sum(1 for k in ("boots", "belt", "armor", "cap") if int(em.get("equipment", {}).get(k, 0)) > 0)
                is_rival_carrier = (e_coins >= 4) or (r_e <= ambush_r and e_coins >= 2)

                escort_opts = [
                    o for o in opts
                    if (int(o[0].get("pocket", {}).get("coins", 0)) < carrier_prot or is_rival_carrier)
                    and int(o[0].get("hp", 100)) >= min_hp_fight
                ]
                escort_opts.sort(key=lambda o: (int(o[0].get("pocket", {}).get("coins", 0)), -o[3], len(o[1])))

                chosen_group = []
                tot_dmg = 0
                arm_left = 1 if e_arm else 0
                used_stops: Set[Tuple[int, int]] = set()
                for o in escort_opts:
                    stop_c = o[1][-2] if len(o[1]) >= 2 else (int(o[0]["position"][0]), int(o[0]["position"][1]))
                    if stop_c in reserved_ends or stop_c in used_stops:
                        continue
                    if int(o[0].get("pocket", {}).get("coins", 0)) >= carrier_prot and stop_c in threat_cells:
                        continue
                    chosen_group.append(o)
                    used_stops.add(stop_c)
                    if arm_left > 0:
                        arm_left = 0
                    else:
                        tot_dmg += o[3]
                    if tot_dmg >= e_hp:
                        break

                is_kill = tot_dmg >= e_hp
                is_good_poke = False
                if not is_kill and escort_opts:
                    pure_esc = [o for o in escort_opts if int(o[0].get("pocket", {}).get("coins", 0)) < carrier_prot]
                    if pure_esc:
                        o0 = pure_esc[0]
                        stop0 = o0[1][-2] if len(o0[1]) >= 2 else (int(o0[0]["position"][0]), int(o0[0]["position"][1]))
                        if not o0[2] and o0[3] >= 50 and not e_arm and e_cd > 0 and stop0 not in reserved_ends and stop0 not in threat_cells:
                            chosen_group = [o0]
                            is_good_poke = True

                if is_kill or is_good_poke:
                    dodge_mult = 1.0 if e_cd > 0 else 0.55
                    ev = ((45.0 + e_coins * 18.0 + e_eq * 14.0 + (40.0 if is_rival_carrier else 0.0)) if is_kill else 14.0) * dodge_mult
                    scored_enemies.append((ev, eid, is_kill, chosen_group))

            scored_enemies.sort(key=lambda t: -t[0])
            for _, eid, _, grp in scored_enemies:
                if any(o[0]["id"] in decided for o in grp):
                    continue
                for m, dpath, used_boost, _ in grp:
                    mid = m["id"]
                    stop_c = dpath[-2] if len(dpath) >= 2 else (int(m["position"][0]), int(m["position"][1]))
                    if stop_c in reserved_ends:
                        continue
                    mc: Dict[str, Any] = {"id": mid, "target": eid, "path": [[px, py] for px, py in dpath]}
                    if used_boost:
                        mc["boost"] = True
                    cmds_by_id[mid] = mc
                    reserved_ends.add(stop_c)
                    decided.add(mid)

        # ---------- 4. 3-PHASE RAY FAN + CORRIDOR LOOT + CORNER-PEEKING ----------
        rem_mice = [m for m in mice if m["id"] not in decided]
        rem_mice.sort(
            key=lambda m: (
                -int(m.get("pocket", {}).get("coins", 0)),
                math.hypot(int(m["position"][0]) - cx, int(m["position"][1]) - cy),
            )
        )

        claimed_loot: Set[Tuple[int, int]] = set()
        ally_path_pen_w = float(self._p("ally_path_penalty"))
        known_exits = list(self.mem.exit_cells)

        for m in rem_mice:
            mid = m["id"]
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
            coin_cap = BASE_COIN_CAP + (BELT_BONUS if has_belt else 0)
            cheese_cap = BASE_CHEESE_CAP + (BELT_BONUS if has_belt else 0)

            in_spawn = self._is_in_own_spawn(mx, my, turn)
            hp_low_no_cap = (hp <= 50 and not has_cap)
            r_me = math.hypot(mx - cx, my - cy)

            force_center = turn < self._force_center_until.get(mid, 0)
            est_turns_to_center = (r_me * 1.75) / max(4.0, float(spd))
            express_mode = (
                force_center
                or coins >= coin_cap
                or (coins >= 4 and r_me < 165.0)
                or (coins >= 1 and turns_left <= est_turns_to_center + 45.0)
            )
            if known_exits:
                target_goal = min(known_exits, key=lambda p: abs(p[0] - mx) + abs(p[1] - my))
                if r_me < 30.0 and (coins >= 2 or turns_left <= 70):
                    express_mode = True
            else:
                target_goal = (cx, cy)

            ray_goal = None if express_mode else self._ray_waypoint(mid, mx, my, cx, cy, radius, r_me)
            nav_goal = ray_goal if ray_goal is not None else target_goal

            best_loot: Optional[Tuple[float, Tuple[int, int]]] = None
            max_ld = int(self._p("max_loot_dist"))
            vis_bags_m = self._visited_bags.get(mid, set())
            rec_m = set(self._recent_pos.get(mid, ()))

            def _consider(tx: int, ty: int, base_val: float, max_detour: float, allow_recent: bool = False) -> None:
                nonlocal best_loot
                if force_center:
                    return
                if (tx, ty) in claimed_loot or (tx, ty) in self._ball_danger:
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
                detour = d + (r_it - r_me)
                if detour > max_detour:
                    return
                sc = base_val / max(2.5, d + max(0.0, detour) * 0.7)
                if best_loot is None or sc > best_loot[0]:
                    best_loot = (sc, (tx, ty))

            bag_need = (coins < coin_cap) or (not has_belt) or (not has_boots) or (not has_cap)
            bag_det = 36.0 if (hp_low_no_cap and cheese == 0) else (float(self._p("bag_detour")) if (bag_need and not express_mode) else (10.0 if (not has_belt and coins >= 5) else 0.0))
            if bag_det > 0.0:
                for (bx, by) in self.mem.bags:
                    if (bx, by) in vis_bags_m:
                        continue
                    if express_mode and (bx, by) in self._bag_depleted_eq:
                        continue
                    _consider(bx, by, 72.0 if bag_need else 22.0, bag_det)

            if coins < coin_cap and not express_mode:
                c_det = float(self._p("coin_detour")) if r_me > 130.0 else float(self._p("coin_detour_inner"))
                if coins == 0 and r_me < 140.0 and turns_left > 240:
                    c_det = 38.0
                for (kx, ky), amt in self.mem.coins.items():
                    _consider(kx, ky, 45.0 * min(amt, coin_cap - coins), c_det)

            if cheese < cheese_cap:
                if cheese == 0:
                    ch_det = 45.0 if hp_low_no_cap else float(self._p("cheese_detour_zero"))
                    if express_mode and hp > 50:
                        ch_det = 8.0
                    ch_val = 95.0 if hp_low_no_cap else 58.0
                else:
                    ch_det = float(self._p("cheese_detour_one")) if not express_mode else 4.0
                    ch_val = 24.0
                for (kx, ky) in self.mem.cheese:
                    _consider(kx, ky, ch_val, ch_det)

            if not express_mode:
                eq_det = float(self._p("equip_detour"))
                if not has_boots:
                    for (kx, ky) in self.mem.boots:
                        _consider(kx, ky, 55.0, eq_det)
                if not has_belt:
                    for (kx, ky) in self.mem.belts:
                        _consider(kx, ky, 52.0, eq_det)
                if not has_cap:
                    for (kx, ky) in self.mem.caps:
                        _consider(kx, ky, 40.0, eq_det)
                if not has_armor:
                    for (kx, ky) in self.mem.armors:
                        _consider(kx, ky, 34.0, eq_det)

            if (
                bool(self._p("enable_combat"))
                and not express_mode
                and coins < int(self._p("carrier_coin_protect"))
                and hp >= int(self._p("combat_min_hp"))
                and int(m.get("dashCooldown", 0)) <= 1
            ):
                max_idist = int(self._p("intercept_max_dist"))
                c_det = float(self._p("combat_detour"))
                for em in enemies:
                    if int(em.get("immunityTurns", 0)) > 0:
                        continue
                    ex, ey = int(em["position"][0]), int(em["position"][1])
                    d = abs(ex - mx) + abs(ey - my)
                    if d > max_idist or d <= 1:
                        continue
                    r_e = math.hypot(ex - cx, ey - cy)
                    if d + (r_e - r_me) > c_det:
                        continue
                    e_hp = int(em.get("hp", 100))
                    e_coins = int(em.get("pocket", {}).get("coins", 0))
                    e_cd = int(em.get("dashCooldown", 0))
                    allies_near = sum(
                        1 for al in mice
                        if abs(int(al["position"][0]) - ex) + abs(int(al["position"][1]) - ey) <= 12
                    )
                    if allies_near >= 2 or (e_hp <= 50 and e_cd > 0) or (e_coins >= 4 and e_cd > 0):
                        ef = NAME_TO_DIR.get(em.get("facing", "up"), 0)
                        efx, efy = self.mem.dir_vec(ef)
                        for step_b in (2, 1, 3):
                            bx, by = ex - efx * step_b, ey - efy * step_b
                            if 0 <= bx < self._W and 0 <= by < self._H and self._world_grid[by, bx] == CELL_FLOOR:
                                _consider(bx, by, 70.0 + e_coins * 16.0, c_det, allow_recent=True)
                                break

            full_path: List[Tuple[int, int]] = []
            if best_loot is not None:
                lt = best_loot[1]
                p_loot = self._local_bfs_path(
                    (mx, my), lt, max_steps=max_ld + 18,
                    allow_own_spawn=in_spawn, avoid_danger=True,
                    avoid_hatches=hp_low_no_cap, allow_unknown=True,
                )
                if p_loot:
                    full_path = p_loot
                    claimed_loot.add(lt)

            if not full_path:
                full_path = self._plan_freespace(
                    mid, (mx, my), nav_goal,
                    allow_own_spawn=in_spawn,
                    center=(float(cx), float(cy)),
                    radius=radius,
                    hp_low_no_cap=hp_low_no_cap,
                )
                if not full_path and nav_goal != target_goal:
                    full_path = self._plan_freespace(
                        mid, (mx, my), target_goal,
                        allow_own_spawn=in_spawn,
                        center=(float(cx), float(cy)),
                        radius=radius,
                        hp_low_no_cap=hp_low_no_cap,
                    )

            est_end = full_path[min(len(full_path), spd) - 1] if full_path else (mx, my)
            pref_vec = self._choose_peek_facing(est_end[0], est_end[1], cx, cy, enemies)

            carrier_avoid = threat_cells if coins >= int(self._p("carrier_coin_protect")) else None
            step_path = self._step_from_path(
                (mx, my), full_path, spd,
                allow_own_spawn=in_spawn,
                reserved_ends=reserved_ends,
                carrier_threat_cells=carrier_avoid,
                prefer_facing_vec=pref_vec,
            )

            if step_path and pref_vec is not None:
                step_path = self._apply_free_l_corner_swap((mx, my), step_path, pref_vec, in_spawn)

            if step_path:
                cmds_by_id[mid] = {"id": mid, "path": [[px, py] for px, py in step_path]}
                reserved_ends.add(step_path[-1])
                if ally_path_pen_w > 0.0:
                    for px, py in full_path[:22]:
                        if 0 <= px < self._W and 0 <= py < self._H and self._world_pen[py, px] < 10.0:
                            if self._world_pen[py, px] == 0.0:
                                self._dirty_pen.append((px, py))
                            self._world_pen[py, px] += ally_path_pen_w
            elif pref_vec is not None:
                for d_idx, dv in enumerate(DIR_VEC):
                    if dv == pref_vec:
                        cmds_by_id[mid] = {"id": mid, "facing": DIR_NAMES[d_idx]}
                        break
                reserved_ends.add((mx, my))
            else:
                reserved_ends.add((mx, my))

        return {
            "roundId": round_id,
            "turnNo": turn,
            "mice": list(cmds_by_id.values()),
        }
