"""exp_048_peek_convoy: Direct Freespace-A* Convoy + Corner-Peeking L-Swap + Walked-Predicted Pincer Combat.

Combines the proven stability of exp_046_center_convoy (no polar ray waypoint stalls)
with the -17% ball-hit reduction from exp_047's PDF Fig. 2 Corner-Peeking + L-corner swap,
and upgrades en-route combat with:
1. `enemy.walked` motion-vector prediction (projects 1-2 walkable cells ahead along enemy's last step).
2. Coordinated 2-escort Pincer Intercept (1st escort behind predicted back, 2nd on perpendicular flank,
   never colliding on the same intercept square) + instant facing alignment toward predicted target.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Any, Dict, List, Optional, Set, Tuple

from agents.fan_convoy import FanConvoyAgent
from sim.constants import (
    BASE_CHEESE_CAP,
    BASE_COIN_CAP,
    BELT_BONUS,
    CELL_FLOOR,
    CELL_SPAWN,
    CELL_WALL,
    DIR_NAMES,
    DIR_VEC,
    NAME_TO_DIR,
    RECALL_MAX_ALIVE,
    mouse_speed,
)


class PeekConvoyAgent(FanConvoyAgent):
    """exp_048: Zero-stall Freespace A* + Corner-Peeking FOV + Walked-Predicted Pincer Combat."""

    name = "peek_convoy"

    DEFAULT_PARAMS: Dict[str, Any] = {
        **FanConvoyAgent.DEFAULT_PARAMS,
        "ally_path_penalty": 0.12,
        "enable_corner_peek": True,
        "combat_detour": 13.0,
        "intercept_max_dist": 10,
        "center_ambush_r": 95.0,
    }

    def _assign_convoy_roles(self, mice: List[dict], target_xy: Tuple[int, int]) -> Dict[str, str]:
        """Assign 5-mouse echeloned tactical roles: scout, 2 vanguard, central carrier, rearguard."""
        if not mice:
            return {}
        tx, ty = target_xy
        if len(mice) == 1:
            c0 = int((mice[0].get("pocket") or {}).get("coins", 0))
            return {mice[0]["id"]: ("carrier" if c0 > 0 else "scout")}

        roles: Dict[str, str] = {}
        rem = list(mice)
        max_coins = max(int((m.get("pocket") or {}).get("coins", 0)) for m in rem)
        if max_coins > 0:
            carrier = max(
                rem,
                key=lambda m: (
                    int((m.get("pocket") or {}).get("coins", 0)),
                    int((m.get("equipment") or {}).get("belt", 0)) > 0,
                    -math.hypot(int(m["position"][0]) - tx, int(m["position"][1]) - ty),
                ),
            )
            roles[carrier["id"]] = "carrier"
            rem.remove(carrier)

        if rem:
            scout = min(
                rem,
                key=lambda m: (
                    int((m.get("pocket") or {}).get("coins", 0)),
                    -(int((m.get("equipment") or {}).get("boots", 0)) > 0),
                    -(int((m.get("equipment") or {}).get("cap", 0)) > 0),
                    math.hypot(int(m["position"][0]) - tx, int(m["position"][1]) - ty),
                ),
            )
            roles[scout["id"]] = "scout"
            rem.remove(scout)

        def _eq_cnt(m: dict) -> int:
            eq = m.get("equipment") or {}
            return sum(1 for k in ("boots", "belt", "armor", "cap") if int(eq.get(k, 0)) > 0)

        rem.sort(
            key=lambda m: (
                -_eq_cnt(m),
                -int(m.get("hp", 100)),
                int((m.get("pocket") or {}).get("coins", 0)),
            )
        )
        for m in rem[:2]:
            roles[m["id"]] = "vanguard"
        for m in rem[2:]:
            roles[m["id"]] = "rearguard" if "carrier" in roles.values() else "vanguard"
        return roles

    # Eliminate polar ray waypoints so mice never stall in outer-flank pockets on dense maps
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
        return None

    def _predict_enemy_pos(self, enemy: dict) -> Tuple[int, int]:
        """Project 1-2 walkable cells ahead using enemy.walked history, falling back to current cell."""
        ex, ey = int(enemy["position"][0]), int(enemy["position"][1])
        walked = enemy.get("walked") or []
        if len(walked) < 2:
            return (ex, ey)
        dx = int(walked[-1][0]) - int(walked[-2][0])
        dy = int(walked[-1][1]) - int(walked[-2][1])
        if dx == 0 and dy == 0:
            return (ex, ey)
        if abs(dx) >= abs(dy):
            ux, uy = (1 if dx > 0 else -1), 0
        else:
            ux, uy = 0, (1 if dy > 0 else -1)

        px, py = ex, ey
        g = self._world_grid
        W, H = self._W, self._H
        for _ in range(2):
            nx, ny = px + ux, py + uy
            if not (0 <= nx < W and 0 <= ny < H):
                break
            c = g[ny, nx]
            if c == CELL_WALL or c == CELL_SPAWN:
                break
            px, py = nx, ny
        return (px, py)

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
        self._record_deaths_and_ball_hits(obs, cur_ids, turn)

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

        # ---------- 4. DIRECT FREESPACE-A* + WALKED PINCER + CORNER-PEEKING ----------
        rem_mice = [m for m in mice if m["id"] not in decided]
        rem_mice.sort(
            key=lambda m: (
                -int(m.get("pocket", {}).get("coins", 0)),
                math.hypot(int(m["position"][0]) - cx, int(m["position"][1]) - cy),
            )
        )

        claimed_loot: Set[Tuple[int, int]] = set()
        claimed_intercept_cells: Set[Tuple[int, int]] = set()
        claimed_search: Set[Tuple[int, int]] = set()
        ally_path_pen_w = float(self._p("ally_path_penalty"))
        known_exits = list(self.mem.exit_cells)
        roles = self._assign_convoy_roles(mice, (cx, cy))
        carrier_pos: Optional[Tuple[int, int]] = None
        for mm in mice:
            if roles.get(mm["id"]) == "carrier":
                carrier_pos = (int(mm["position"][0]), int(mm["position"][1]))
                break

        # Precompute predicted positions for enemies (used for pincer & facing)
        predicted_enemies: List[dict] = []
        for em in enemies:
            px_e, py_e = self._predict_enemy_pos(em)
            em_copy = dict(em)
            em_copy["position"] = [px_e, py_e]
            predicted_enemies.append(em_copy)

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
                target_goal = min(
                    known_exits,
                    key=lambda p: (abs(p[0] - mx) + abs(p[1] - my), math.hypot(p[0] - mx, p[1] - my)),
                )
                if r_me < 30.0 and (coins >= 2 or turns_left <= 70):
                    express_mode = True
            elif r_me <= 28.0 or (0 <= cx < self._W and 0 <= cy < self._H and self._world_grid[cy, cx] in (CELL_FLOOR, CELL_WALL)):
                target_goal = self._find_center_search_target(mx, my, cx, cy, radius, claimed_search)
            else:
                target_goal = (cx, cy)

            role = roles.get(mid, "vanguard")
            best_loot: Optional[Tuple[float, Tuple[int, int], bool]] = None
            max_ld = 16 if (role == "scout" and not (hp_low_no_cap and cheese == 0)) else int(self._p("max_loot_dist"))
            vis_bags_m = self._visited_bags.get(mid, set())
            rec_m = set(self._recent_pos.get(mid, ()))

            def _consider(
                tx: int,
                ty: int,
                base_val: float,
                max_detour: float,
                allow_recent: bool = False,
                is_pincer: bool = False,
                allow_death_zone: bool = False,
                allow_ball_lane: bool = False,
            ) -> None:
                nonlocal best_loot
                if force_center:
                    return
                if (tx, ty) in claimed_loot or (tx, ty) in self._ball_danger:
                    return
                if not is_pincer and not allow_death_zone and self._is_death_zone(tx, ty, turn):
                    return
                if not is_pincer and not allow_ball_lane and self._ball_lane_memory.get((tx, ty), 0) > turn:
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
                if not is_pincer:
                    max_out = 10.0 if (hp_low_no_cap and cheese == 0) else float(self._p("max_loot_outward_dr"))
                    if r_it > r_me + max_out:
                        return
                detour = d + (r_it - r_me)
                if detour > max_detour:
                    return
                sc = base_val / max(2.5, d + max(0.0, detour) * 0.7)
                if best_loot is None or sc > best_loot[0]:
                    best_loot = (sc, (tx, ty), is_pincer)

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
                    _consider(kx, ky, ch_val, ch_det, allow_death_zone=(hp_low_no_cap and cheese == 0))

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

            # Coordinated Pincer + walked prediction intercept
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
                        px_e, py_e = self._predict_enemy_pos(em)
                        ef = NAME_TO_DIR.get(em.get("facing", "up"), 0)
                        efx, efy = self.mem.dir_vec(ef)
                        lfx, lfy = -efy, efx
                        rfx, rfy = efy, -efx
                        pincer_cands = [
                            (px_e - efx * 2, py_e - efy * 2),
                            (px_e - efx, py_e - efy),
                            (px_e - efx * 3, py_e - efy * 3),
                            (px_e + lfx * 2, py_e + lfy * 2),
                            (px_e + rfx * 2, py_e + rfy * 2),
                        ]
                        for bx, by in pincer_cands:
                            if (bx, by) in claimed_intercept_cells or (bx, by) in self._ball_danger:
                                continue
                            if 0 <= bx < self._W and 0 <= by < self._H and self._world_grid[by, bx] == CELL_FLOOR:
                                _consider(bx, by, 74.0 + e_coins * 16.0, c_det, allow_recent=True, is_pincer=True)
                                break

            full_path: List[Tuple[int, int]] = []
            if best_loot is not None:
                lt = best_loot[1]
                p_loot = self._local_bfs_path(
                    (mx, my), lt, max_steps=max_ld + 18,
                    allow_own_spawn=in_spawn, avoid_danger=True,
                    avoid_hatches=True, allow_unknown=True,
                )
                if p_loot:
                    full_path = p_loot
                    claimed_loot.add(lt)
                    if best_loot[2]:
                        claimed_intercept_cells.add(lt)

            if not full_path:
                nav_goal = target_goal
                if role == "rearguard" and carrier_pos is not None and not known_exits:
                    rc = math.hypot(carrier_pos[0] - cx, carrier_pos[1] - cy)
                    if abs(mx - carrier_pos[0]) + abs(my - carrier_pos[1]) > 10 and r_me > rc + 4.0:
                        nav_goal = carrier_pos
                soft_outer_r = min(radius - 18.0, self._best_r.get(mid, r_me) + 22.0) if r_me < radius - 22.0 else 0.0
                uk_override = 1.65 if (role == "carrier" and coins >= 2) else 0.0
                full_path = self._plan_freespace(
                    mid, (mx, my), nav_goal,
                    allow_own_spawn=in_spawn,
                    center=(float(cx), float(cy)),
                    radius=radius,
                    hp_low_no_cap=hp_low_no_cap,
                    soft_outer_r=soft_outer_r,
                    unknown_cost_override=uk_override,
                )

            est_end = full_path[min(len(full_path), spd) - 1] if full_path else (mx, my)
            pref_vec = self._choose_peek_facing(est_end[0], est_end[1], cx, cy, predicted_enemies)

            spawn_phase = in_spawn or (turn - self._wave_start_turn) <= 20
            carrier_avoid = threat_cells if (coins >= int(self._p("carrier_coin_protect")) or (role == "carrier" and coins >= 2) or spawn_phase) else None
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
