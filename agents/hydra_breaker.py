"""HydraBreakerAgent: Top-1 live-calibrated strategy combining:
1. ZERO-TRAP OUTER-RING PACK HUNTING (exploits PDF p.2: traps/balls never spawn within ~19 cells of spawns!)
   - Keeps the entire squad tightly grouped (pack cohesion radius <= 6) sweeping the safe outer ring
   - Simultaneous 2-to-5 mouse Focus-Fire dashes (guaranteed 1-turn kills even through armor!)
   - Predictive pre-positioning of `facing` using `enemy.walked`
   - Instant Phase-3 healing at HP <= 55 and face-turning against lethal threats (minimizes deaths & ceil-penalties!)
   - Smart anti-ceil-penalty recall (NEVER spams recall when S is small and pack still has fighters!)
2. OPTIONAL ARMORED CENTER BREAKTHROUGH:
   - Once enough pack mice hold coins + boots/cap/cheese (or exit is close on smaller maps),
     commits the pack together along the shortest path to exact center `(cx, cy)` to evacuate +76..+400 pts!
"""
from __future__ import annotations
import math
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np

from agents.beam_agent import MacroCandidate, WaveSyncBeamAgent, _dash_dmg
from sim.constants import (
    BASE_COIN_CAP,
    BELT_BONUS,
    CELL_SPAWN,
    CELL_WALL,
    DASH_BOOST_BONUS,
    NAME_TO_DIR,
    RECALL_MAX_ALIVE,
    mouse_speed,
    mouse_dash_range,
)
from sim.pathfinder import build_safe_step_with_facing, find_path


class HydraBreakerAgent(WaveSyncBeamAgent):
    """Pack-Cohesion Outer-Ring Killer + Optional Armored Center Breakthrough."""

    name = "hydra_breaker"

    HYDRA_DEFAULTS: Dict[str, Any] = {
        "ring_patrol_dir": 1,              # +1 CW, -1 CCW around outer ring
        "safe_ring_depth": 15.0,           # HARD Zero-Trap barrier: never enter r < R_spawn - 15 during ring hunt!
        "pack_cohesion_radius": 6,         # tight wolfpack so 3-5 mice share seenBy & 1-turn kill!
        "breakthrough_mode": True,         # allow armored center rush when loaded
        "breakthrough_min_coins": 5,       # full 5-coin pockets before risking inner trap maze on huge map
        "breakthrough_min_mice_loaded": 2, # >= 2 full armored mice to rush center on R=440 map
        "heal_hp_threshold": 65,           # heal aggressively to keep deaths near 0 (avoid ceil penalties!)
        "enable_recall": True,
        "combat_aggression": 2.8,
        "combat_min_ev": 0.5,              # kill EVERY vulnerable enemy in reach!
        "enable_combat": True,
        "enable_defense": True,
        "enable_facing_pivot": True,
        "danger_penalty": 24.0,
        "safety_mult": 1.5,
    }

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        merged = dict(self.DEFAULT_PARAMS)
        merged.update(self.HYDRA_DEFAULTS)
        if params:
            merged.update(params)
        super().__init__(merged)
        self._patrol_dir = int(self.params["ring_patrol_dir"])
        self._target_angle: Optional[float] = None
        self._breakthrough_active: bool = False
        self._stuck_anchor_turns: int = 0
        self._last_anchor: Optional[Tuple[int, int]] = None

    def reset(self) -> None:
        super().reset()
        self._target_angle = None
        self._breakthrough_active = False
        self._stuck_anchor_turns = 0
        self._last_anchor = None

    def _pack_focus_combat(
        self,
        mice: List[dict],
        walkable: np.ndarray,
        avoid: np.ndarray,
    ) -> Tuple[Dict[str, dict], Set[str]]:
        """Aggressive 1-to-5 mouse pack focus-fire: kills ANY vulnerable enemy in range and backstabs rich foes."""
        if not self.mem.enemies:
            return {}, set()

        mouse_by_id = {m["id"]: m for m in mice}
        committed: Set[str] = set()
        cmds: Dict[str, dict] = {}
        used_stops: Set[Tuple[int, int]] = set()

        # Sort enemies: prioritize cd > 0 (cannot Phase-4 Dash-Dodge!), then lowest effective HP, then coins!
        enemies = [e for e in self.mem.enemies.values() if int(e.get("immunityTurns", 0)) == 0]
        enemies.sort(
            key=lambda e: (
                0 if int(e.get("dashCooldown", 0)) > 0 else 1,
                int(e.get("hp", 100)) + (40 if int(e.get("equipment", {}).get("armor", 0)) > 0 else 0),
                -int(e.get("pocket", {}).get("coins", 0)),
            )
        )

        for em in enemies:
            eid = str(em["id"])
            ex, ey = int(em["position"][0]), int(em["position"][1])
            e_hp = int(em.get("hp", 100))
            e_armor = int(em.get("equipment", {}).get("armor", 0))
            e_facing = NAME_TO_DIR.get(em.get("facing", "up"), 0)

            seen_by = [mid for mid in (em.get("seenBy") or []) if mid in mouse_by_id and mid not in committed]
            if not seen_by:
                continue

            options = []
            for mid in seen_by:
                m = mouse_by_id[mid]
                if int(m.get("dashCooldown", 0)) > 0:
                    continue
                mx, my = int(m["position"][0]), int(m["position"][1])
                mf = NAME_TO_DIR.get(m.get("facing", "up"), 0)
                fdx, fdy = self.mem.dir_vec(mf)
                sx, sy = ex - fdx, ey - fdy
                if (sx, sy) in used_stops or not self.mem.in_bounds(sx, sy):
                    continue
                if walkable[sy - self.mem.oy, sx - self.mem.ox] == 0:
                    continue

                cheese = int(m.get("pocket", {}).get("cheese", 0))
                base_r = mouse_dash_range(m)
                max_r = base_r + (DASH_BOOST_BONUS if cheese > 0 else 0)
                if abs(sx - mx) + abs(sy - my) > max_r:
                    continue
                path_stop = find_path(
                    walkable, avoid,
                    (mx - self.mem.ox, my - self.mem.oy),
                    (sx - self.mem.ox, sy - self.mem.oy),
                    max_steps=max_r,
                )
                if path_stop is None:
                    continue
                wpath = [(px + self.mem.ox, py + self.mem.oy) for px, py in path_stop]
                need_boost = len(wpath) > base_r
                dmg = _dash_dmg(mf, e_facing)
                # Prefer high damage and no cheese spend
                options.append((dmg, 0 if not need_boost else -1, mid, wpath, need_boost, (sx, sy)))

            if not options:
                continue

            options.sort(key=lambda o: (-o[0], -o[1]))

            # 1. Try minimal subset for a guaranteed 1-turn KILL!
            chosen = []
            chosen_stops: Set[Tuple[int, int]] = set()
            eff_dmg = 0
            arm = e_armor
            for opt in options:
                dmg, _, mid, wpath, need_boost, stop_c = opt
                if stop_c in chosen_stops:
                    continue
                chosen.append(opt)
                chosen_stops.add(stop_c)
                if arm > 0:
                    arm -= 1
                else:
                    eff_dmg += dmg
                if eff_dmg >= e_hp:
                    break

            if eff_dmg >= e_hp:
                for dmg, _, mid, wpath, need_boost, stop_c in chosen:
                    committed.add(mid)
                    used_stops.add(stop_c)
                    cmd = {"id": mid, "target": eid, "path": [[px, py] for px, py in wpath] + [[ex, ey]]}
                    if need_boost:
                        cmd["boost"] = True
                    cmds[mid] = cmd
                continue

            # 2. Coordinated heavy strike (2+ mice dealing >= 50 total dmg, or 1 healthy mouse dealing 30-50 without boost)
            if eff_dmg >= 50 and len(chosen) >= 2:
                for dmg, _, mid, wpath, need_boost, stop_c in chosen:
                    if not need_boost or int(mouse_by_id[mid].get("pocket", {}).get("cheese", 0)) >= 2:
                        committed.add(mid)
                        used_stops.add(stop_c)
                        cmd = {"id": mid, "target": eid, "path": [[px, py] for px, py in wpath] + [[ex, ey]]}
                        if need_boost:
                            cmd["boost"] = True
                        cmds[mid] = cmd
            elif options[0][0] >= 30 and not options[0][4]:
                dmg, _, mid, wpath, _, stop_c = options[0]
                m_hp = int(mouse_by_id[mid].get("hp", 100))
                if (dmg >= 50 and m_hp >= 60) or (dmg >= 30 and m_hp >= 80 and (e_hp <= 70 or e_armor == 0)):
                    # Outnumbered Survival Filter: don't dive solo if >= 2 enemy dashers surround the target and we lack armor!
                    nearby_threats = sum(
                        1 for oe in enemies
                        if oe["id"] != eid
                        and int(oe.get("dashCooldown", 0)) == 0
                        and abs(int(oe["position"][0]) - stop_c[0]) + abs(int(oe["position"][1]) - stop_c[1]) <= 9
                    )
                    has_arm = int(mouse_by_id[mid].get("equipment", {}).get("armor", 0)) > 0
                    if nearby_threats >= 2 and m_hp <= 75 and not has_arm:
                        continue
                    committed.add(mid)
                    used_stops.add(stop_c)
                    cmds[mid] = {"id": mid, "target": eid, "path": [[px, py] for px, py in wpath] + [[ex, ey]]}

        return cmds, committed

    def _compute_ring_waypoint(self, ax: int, ay: int) -> Tuple[int, int]:
        """Compute next waypoint strictly on the OPEN 5-WIDE TRAP-FREE OUTER RING HIGHWAY (r = R_spawn - 4 -> r in [436..439]!)."""
        cx, cy = self.mem.center_est if self.mem.center_est else (455, 455)
        r_spawn = max(30.0, self.mem.radius_est)
        # Analyst-verified highway: r_spawn ~ 442, inner wall at r = 434, 0%-wall highway at r = 436..439 (r_spawn - 4)!
        target_r = max(12.0, r_spawn - (4.0 if r_spawn > 140 else min(8.0, r_spawn * 0.14)))

        cur_ang = math.atan2(ay - cy, ax - cx)
        d_theta = self._patrol_dir * min(0.42, 32.0 / max(15.0, target_r))
        next_ang = cur_ang + d_theta
        wx = int(round(cx + math.cos(next_ang) * target_r))
        wy = int(round(cy + math.sin(next_ang) * target_r))
        return (wx, wy)

    def _should_breakthrough(self, mice: List[dict], turns_left: int) -> bool:
        if not self._p("breakthrough_mode"):
            return False
        # On smaller sim maps (R <= 110) where exit is known and fast (~12-25 turns), evacuate once pack carries coins!
        if self.mem.exit_cells and self.mem.radius_est <= 110:
            avg_coins = sum(int(m.get("pocket", {}).get("coins", 0)) for m in mice) / max(1, len(mice))
            return avg_coins >= 2.8

        # On huge live server maps (R ~ 440): breakthrough ONLY if enough mice are loaded & protected AND time allows!
        min_c = int(self._p("breakthrough_min_coins"))
        loaded = 0
        for m in mice:
            coins = int(m.get("pocket", {}).get("coins", 0))
            eq = m.get("equipment") or {}
            cheese = int(m.get("pocket", {}).get("cheese", 0))
            protected = (int(eq.get("cap", 0)) > 0 or cheese >= 2 or int(eq.get("armor", 0)) > 0)
            if coins >= min_c and (protected or int(eq.get("boots", 0)) > 0):
                loaded += 1
        if loaded >= int(self._p("breakthrough_min_mice_loaded")):
            # Check time feasibility to reach center (~R / 5.5 * 1.35)
            need_t = int(self.mem.radius_est / 5.0 * 1.35) + 15
            if turns_left >= need_t:
                return True
        return False

    def act(self, obs: dict) -> dict:
        self.mem.update(obs)
        round_id = obs.get("roundId", "")
        turn_no = int(obs.get("turnNo", 0))
        mice = obs.get("mice") or []
        if not mice:
            self._breakthrough_active = False
            return {"roundId": round_id, "turnNo": turn_no, "mice": []}

        turns_left = max(1, self.mem.max_turns - turn_no)

        # Anti-ceil-penalty recall: ONLY recall if down to 1 empty wounded mouse (or <=2 empty far from action)
        # Never waste our kills to repeated ceil(S*0.005*L) >= 1 penalties!
        if (
            self._p("enable_recall")
            and 1 <= len(mice) <= RECALL_MAX_ALIVE
            and turns_left > 75
        ):
            total_coins = sum(int(m.get("pocket", {}).get("coins", 0)) for m in mice)
            avg_hp = sum(int(m.get("hp", 100)) for m in mice) / len(mice)
            # Recall only if 1 straggler left with < 2 coins & low HP (or no enemies around to kill)
            if len(mice) == 1 and total_coins <= 1 and (avg_hp <= 55 or not self.mem.enemies):
                return {"roundId": round_id, "turnNo": turn_no, "recall": True, "mice": []}

        walkable_no_spawn = self.mem.get_walkable_mask(allow_unknown=True, allow_spawn=False)
        walkable_with_spawn = self.mem.get_walkable_mask(allow_unknown=True, allow_spawn=True)
        for (fx, fy) in self.mem.forbidden_cells:
            if self.mem.in_bounds(fx, fy):
                walkable_no_spawn[fy - self.mem.oy, fx - self.mem.ox] = 0
                walkable_with_spawn[fy - self.mem.oy, fx - self.mem.ox] = 0

        avoid = self.mem.get_active_trap_avoid_mask()
        threats = self.mem.build_enemy_dash_threats()

        # HARD ZERO-TRAP BARRIER during outer-ring pack hunting on huge maps (R > 140)!
        # Keep BFS strictly on the 0%-wall, 0-trap highway r >= R_spawn - 7.5 (r >= 434.5)!
        ring_avoid = avoid
        if not self._breakthrough_active and self.mem.radius_est > 140 and self.mem.center_est is not None and self.mem.W > 0:
            cx_e, cy_e = self.mem.center_est
            r_cut_sq = max(0.0, self.mem.radius_est - 7.5) ** 2
            yy, xx = np.ogrid[:self.mem.H, :self.mem.W]
            inner_zone = ((xx + self.mem.ox - cx_e) ** 2 + (yy + self.mem.oy - cy_e) ** 2) < r_cut_sq
            ring_avoid = np.where(inner_zone, 1, avoid).astype(np.uint8)

        # 1. Pack Focus-Fire Combat (Phase 4)
        cmds_by_id, committed = self._pack_focus_combat(mice, walkable_no_spawn, avoid)

        # 2. Proactive Phase-3 Defense & Survival Healing (keep every mouse alive -> 0 penalties!)
        heal_thr = int(self._p("heal_hp_threshold"))
        cx_h, cy_h = self.mem.center_est or (455, 455)
        for m in mice:
            mid = m["id"]
            if mid in committed:
                continue
            hp = int(m.get("hp", 100))
            cheese = int(m.get("pocket", {}).get("cheese", 0))
            has_cap = int((m.get("equipment") or {}).get("cap", 0)) > 0
            r_m = math.hypot(int(m["position"][0]) - cx_h, int(m["position"][1]) - cy_h)
            in_trap_zone = (self.mem.radius_est > 140 and r_m < self.mem.radius_est - 8.0)
            eff_thr = 75 if (in_trap_zone and not has_cap) else heal_thr
            if hp <= eff_thr and cheese > 0:
                cmds_by_id[mid] = {"id": mid, "heal": 1}
                committed.add(mid)

        def_cmds, def_mids = self._plan_defense(mice, committed, threats)
        cmds_by_id.update(def_cmds)
        committed |= def_mids

        remaining = [m for m in mice if m["id"] not in committed]
        if not remaining:
            self.mem.last_cmd_paths = {mid: [(int(p[0]), int(p[1])) for p in mc["path"]] for mid, mc in cmds_by_id.items() if mc.get("path")}
            return {"roundId": round_id, "turnNo": turn_no, "mice": list(cmds_by_id.values())}

        # 3. Determine Pack Mode: Outer-Ring Pack Hunt vs Armored Center Breakthrough!
        if self._should_breakthrough(mice, turns_left):
            self._breakthrough_active = True

        # Compute pack centroid anchor
        ax = int(round(sum(int(m["position"][0]) for m in mice) / len(mice)))
        ay = int(round(sum(int(m["position"][1]) for m in mice) / len(mice)))
        if self._last_anchor is not None and abs(ax - self._last_anchor[0]) + abs(ay - self._last_anchor[1]) <= 2:
            self._stuck_anchor_turns += 1
            if self._stuck_anchor_turns >= 6:
                self._patrol_dir = -self._patrol_dir  # reverse ring direction if blocked!
                self._stuck_anchor_turns = 0
        else:
            self._stuck_anchor_turns = 0
        self._last_anchor = (ax, ay)

        # Pack macro destination
        hunt_enemy = None
        hunt_enemy_dir = None
        if self._breakthrough_active:
            if self.mem.exit_cells:
                pack_goal = min(self.mem.exit_cells, key=lambda e: abs(e[0] - ax) + abs(e[1] - ay))
            else:
                pack_goal = self.mem.center_est or (455, 455)
        else:
            # Check for nearby visible vulnerable enemies to swarm & set up inevitable next-turn backstabs!
            best_eh = 1e9
            cx_e, cy_e = self.mem.center_est or (455, 455)
            r_min_safe = max(0.0, self.mem.radius_est - float(self._p("safe_ring_depth")) - 3.0)
            for em in self.mem.enemies.values():
                if int(em.get("immunityTurns", 0)) > 0:
                    continue
                ex, ey = int(em["position"][0]), int(em["position"][1])
                if self.mem.radius_est > 140 and math.hypot(ex - cx_e, ey - cy_e) < r_min_safe:
                    continue
                d = abs(ex - ax) + abs(ey - ay)
                if d <= 30:
                    # Lead-intercept: predict 3 steps forward along enemy's walked vector!
                    w = em.get("walked") or []
                    pred_x, pred_y = ex, ey
                    if len(w) >= 2:
                        vx = int(w[-1][0]) - int(w[-2][0])
                        vy = int(w[-1][1]) - int(w[-2][1])
                        pred_x += vx * 3
                        pred_y += vy * 3
                    sc = d - int(em.get("pocket", {}).get("coins", 0)) * 3.0 - (100 - int(em.get("hp", 100))) * 0.2
                    if sc < best_eh:
                        best_eh = sc
                        hunt_enemy = (pred_x, pred_y)
                        hunt_enemy_dir = None  # compute exact mouse->enemy facing per mouse!

            if hunt_enemy is not None:
                pack_goal = hunt_enemy
            else:
                pack_goal = self._compute_ring_waypoint(ax, ay)

        # Reserve end cells of committed mice AND visible standing enemies (eliminates AFK collisions!)
        reserved_ends: Set[Tuple[int, int]] = set()
        for em in self.mem.enemies.values():
            reserved_ends.add((int(em["position"][0]), int(em["position"][1])))
        for mid in committed:
            mc = cmds_by_id.get(mid, {})
            if mc.get("target") and mc.get("path") and len(mc["path"]) >= 2:
                reserved_ends.add((int(mc["path"][-2][0]), int(mc["path"][-2][1])))
            else:
                mo = next((x for x in mice if x["id"] == mid), None)
                if mo:
                    reserved_ends.add((int(mo["position"][0]), int(mo["position"][1])))

        # Local opportunistic loot right near the pack (within 10 cells, never breaking pack cohesion!)
        claimed_loot: Set[Tuple[int, int]] = set()
        cohesion_r = int(self._p("pack_cohesion_radius"))

        # Order remaining: closest to pack_goal moves first so pack flows cleanly without collisions
        remaining.sort(key=lambda m: abs(int(m["position"][0]) - pack_goal[0]) + abs(int(m["position"][1]) - pack_goal[1]))

        for m in remaining:
            mid = m["id"]
            mx, my = int(m["position"][0]), int(m["position"][1])
            spd = mouse_speed(m)
            in_spawn = (
                (mx, my) in self.mem.current_spawn_zone
                or (mx, my) in self.mem.spawn_cells
                or self.mem.get_cell(mx, my) == CELL_SPAWN
            )
            w_mask = (walkable_with_spawn if in_spawn else walkable_no_spawn).copy()
            # P0 Fix #2: NEVER freeze inside own spawn — mark entire current_spawn_zone walkable while leaving!
            if in_spawn:
                for (sx, sy) in self.mem.current_spawn_zone:
                    if self.mem.in_bounds(sx, sy) and self.mem.grid[sy - self.mem.oy, sx - self.mem.ox] != CELL_WALL:
                        w_mask[sy - self.mem.oy, sx - self.mem.ox] = 1
            if self.mem.in_bounds(mx, my):
                w_mask[my - self.mem.oy, mx - self.mem.ox] = 1

            # Check if this mouse drifted too far from pack centroid -> regroup first!
            d_anchor = abs(mx - ax) + abs(my - ay)
            goal_xy = pack_goal
            if d_anchor > cohesion_r + 5 and not self._breakthrough_active:
                goal_xy = (ax, ay)
            elif not self._breakthrough_active:
                # Grab immediate bags / boots / armor / cap / cheese / coins within 9 cells of mouse!
                eq = m.get("equipment") or {}
                pk = m.get("pocket") or {}
                c_cap = BASE_COIN_CAP + (BELT_BONUS if int(eq.get("belt", 0)) > 0 else 0)
                best_l = None
                best_lv = 0.0
                # Grab immediate bags (HIGHEST EV: 100% of boots/belt/armor/cap + up to 5 coins come from bags!)
                for (bx, by) in self.mem.bags:
                    if (bx, by) not in claimed_loot and abs(bx - mx) + abs(by - my) <= 14:
                        v = 120.0 / max(1, abs(bx - mx) + abs(by - my))
                        if v > best_lv:
                            best_lv, best_l = v, (bx, by)
                for attr, gset, base_v in (("boots", self.mem.boots, 42.0), ("armor", self.mem.armors, 36.0), ("cap", self.mem.caps, 30.0), ("belt", self.mem.belts, 28.0)):
                    if int(eq.get(attr, 0)) == 0:
                        for (ix, iy) in gset:
                            if (ix, iy) not in claimed_loot and abs(ix - mx) + abs(iy - my) <= 9:
                                v = base_v / max(1, abs(ix - mx) + abs(iy - my))
                                if v > best_lv:
                                    best_lv, best_l = v, (ix, iy)
                if int(pk.get("cheese", 0)) < 2:
                    for (cx, cy) in self.mem.cheese:
                        if (cx, cy) not in claimed_loot and abs(cx - mx) + abs(cy - my) <= 8:
                            v = 26.0 / max(1, abs(cx - mx) + abs(cy - my))
                            if v > best_lv:
                                best_lv, best_l = v, (cx, cy)
                if int(pk.get("coins", 0)) < c_cap:
                    for (cx, cy), amt in self.mem.coins.items():
                        if (cx, cy) not in claimed_loot and abs(cx - mx) + abs(cy - my) <= 9:
                            v = (amt * 24.0) / max(1, abs(cx - mx) + abs(cy - my))
                            if v > best_lv:
                                best_lv, best_l = v, (cx, cy)
                if best_l is not None:
                    goal_xy = best_l
                    claimed_loot.add(best_l)

            tx, ty = self.mem.pick_subgoal_towards(mx, my, goal_xy[0], goal_xy[1], max_dist=85)
            # Use ring_avoid (zero-trap barrier) first, fallback to normal avoid, then zero avoid
            raw = find_path(w_mask, ring_avoid, (mx - self.mem.ox, my - self.mem.oy), (tx - self.mem.ox, ty - self.mem.oy), max_steps=150)
            if raw is None:
                raw = find_path(w_mask, avoid, (mx - self.mem.ox, my - self.mem.oy), (tx - self.mem.ox, ty - self.mem.oy), max_steps=150)
            if raw is None:
                raw = find_path(w_mask, np.zeros_like(avoid), (mx - self.mem.ox, my - self.mem.oy), (tx - self.mem.ox, ty - self.mem.oy), max_steps=150)

            if raw:
                world_path = [(px + self.mem.ox, py + self.mem.oy) for px, py in raw]
                end_c = world_path[min(len(world_path), spd) - 1]
                if not self._breakthrough_active and hunt_enemy is not None:
                    # Point facing straight at predicted enemy cell so we have LOS + dash alignment next turn!
                    ddx = hunt_enemy[0] - end_c[0]
                    ddy = hunt_enemy[1] - end_c[1]
                    if ddx != 0 or ddy != 0:
                        pref_f = ((1, 0) if ddx > 0 else (-1, 0)) if abs(ddx) >= abs(ddy) else ((0, 1) if ddy > 0 else (0, -1))
                    else:
                        pref_f = self._choose_preferred_facing(end_c[0], end_c[1], threats)
                else:
                    pref_f = self._choose_preferred_facing(end_c[0], end_c[1], threats)
                step_l = build_safe_step_with_facing(
                    (mx - self.mem.ox, my - self.mem.oy),
                    [(px - self.mem.ox, py - self.mem.oy) for px, py in world_path],
                    spd, w_mask,
                    {(bx - self.mem.ox, by - self.mem.oy) for bx, by in self.mem.ball_danger_cells},
                    {(rx - self.mem.ox, ry - self.mem.oy) for rx, ry in reserved_ends},
                    prefer_facing_vec=pref_f,
                )
                step_pts = [[px + self.mem.ox, py + self.mem.oy] for px, py in step_l]
                if step_pts:
                    reserved_ends.add((step_pts[-1][0], step_pts[-1][1]))
                    cmds_by_id[mid] = {"id": mid, "path": step_pts}
                else:
                    reserved_ends.add((mx, my))
            else:
                reserved_ends.add((mx, my))

        self.mem.last_cmd_paths = {
            mid: [(int(p[0]), int(p[1])) for p in mc["path"]]
            for mid, mc in cmds_by_id.items()
            if mc.get("path")
        }
        self.last_debug = {
            "mode": "BREAKTHROUGH" if self._breakthrough_active else "OUTER_RING_PACK",
            "pack_goal": list(pack_goal),
            "anchor": [ax, ay],
        }
        return {"roundId": round_id, "turnNo": turn_no, "mice": list(cmds_by_id.values())}
