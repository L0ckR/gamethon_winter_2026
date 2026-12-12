"""Champion Singleton Agent: Wide Individual Macro-Action Beam Search + Wave Sync + EV-Recall + Combat + MAPF."""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np

from agents.base import BaseAgent
from agents.seppuku import SeppukuController
from sim.constants import (
    BASE_CHEESE_CAP,
    BASE_COIN_CAP,
    BELT_BONUS,
    BOOTS_BONUS,
    CELL_SPAWN,
    CELL_WALL,
    DASH_BOOST_BONUS,
    DIR_NAMES,
    DIR_VEC,
    DMG_BACK,
    DMG_FRONT,
    DMG_SIDE,
    LOSS_PENALTY_RATE,
    MAX_HP,
    NAME_TO_DIR,
    OPPOSITE_DIR,
    RECALL_MAX_ALIVE,
    SCORE_EVAC_COIN,
    SCORE_EVAC_MOUSE,
    SPAWN_FREE_TURNS,
    mouse_speed,
    mouse_dash_range,
)
from sim.pathfinder import build_safe_step_with_facing, find_path


@dataclass(frozen=True)
class MacroCandidate:
    x: int
    y: int
    kind: str  # "coin" | "bag" | "boots" | "belt" | "armor" | "cap" | "cheese" | "frontier" | "exit"
    amount: int = 1
    extra_val: float = 0.0


def _dash_dmg(atk_f: int, tgt_f: int) -> int:
    if atk_f == tgt_f:
        return DMG_BACK
    if atk_f == OPPOSITE_DIR[tgt_f]:
        return DMG_FRONT
    return DMG_SIDE


class WaveSyncBeamAgent(BaseAgent):
    """Strongest singleton solver combining:
    1. Wide per-mouse Macro-Action Beam Search (depth 3, width 28+) over multi-turn collection chains
    2. Squad-level Wave Sync (unified expedition closing horizon T_close)
    3. Exact mathematical EV-Recall controller
    4. Cooperative 2-on-1 Focus-Fire Dash + Phase-3 Self-Defense (Heal / Face-Turn)
    5. Free Facing-Pivot (Wall-Shield / Threat-Facing / Corridor Peek) + Priority MAPF Collision Avoidance
    """

    name = "wave_sync_beam"

    DEFAULT_PARAMS: Dict[str, Any] = {
        "beam_width": 28,
        "beam_depth": 3,
        "max_candidates": 26,
        "wave_sync_weight": 1.0,       # 0.0 = independent mice, 1.0+ = synchronized wave evac
        "expected_squad_rate": 18.0,   # expected pts/turn for full 10-mouse expedition
        "recall_margin": 1.15,         # require Gain > Cost * recall_margin
        "enable_recall": True,
        "enable_combat": True,
        "enable_defense": True,
        "enable_facing_pivot": True,
        "combat_min_ev": 28.0,         # min EV to commit dash attack
        "combat_aggression": 1.0,      # multiplier for combat EV
        "boots_roi": 22.0,
        "belt_roi": 18.0,
        "armor_base_roi": 10.0,
        "cap_base_roi": 8.0,
        "cheese_roi": 7.0,
        "explore_weight": 14.0,        # decays as map gets explored
        "danger_penalty": 28.0,
        "endgame_buffer": 4,           # safety turns before turn 900
        "evac_coin_threshold": 5,      # base threshold to head to exit
        "ring_bias": 0.0,              # >0 biases toward rings (for ring_sweeper archetype)
        "center_camp_weight": 0.0,     # >0 biases toward camping near center (for center_camper)
        "safety_mult": 1.0,            # >1 for tank_survivor
    }

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        merged = dict(self.DEFAULT_PARAMS)
        if params:
            merged.update(params)
        super().__init__(merged)

    def _p(self, key: str) -> Any:
        return self.params[key]

    def _compute_wave_horizon(self, mice: List[dict], turns_left: int) -> int:
        """Compute target closing turns for current expedition (Wave Sync H1)."""
        if not mice:
            return 30
        etas = []
        full_count = 0
        for m in mice:
            mx, my = int(m["position"][0]), int(m["position"][1])
            spd = max(1, mouse_speed(m))
            d_exit = self.mem.exit_distance(mx, my)
            eta = math.ceil(d_exit / spd)
            etas.append(eta)
            coins = int(m.get("pocket", {}).get("coins", 0))
            belt = int(m.get("equipment", {}).get("belt", 0))
            cap = BASE_COIN_CAP + (BELT_BONUS if belt > 0 else 0)
            if coins >= cap:
                full_count += 1

        etas.sort()
        n = len(mice)
        # When most of the squad already evacuated or is full, tighten the wave window!
        if n <= 3:
            horizon = min(etas[-1] + 4, turns_left - self._p("endgame_buffer"))
        elif full_count >= max(3, n // 2):
            q_idx = min(n - 1, int(n * 0.75))
            horizon = min(etas[q_idx] + 6, turns_left - self._p("endgame_buffer"))
        else:
            med = etas[n // 2]
            horizon = min(med + 16, turns_left - self._p("endgame_buffer"))
        return max(3, horizon)

    def _should_recall(self, mice: List[dict], turns_left: int) -> bool:
        """Exact mathematical EV-Recall decision (H2 & H6)."""
        if not self._p("enable_recall"):
            return False
        k = len(mice)
        if k == 0 or k > RECALL_MAX_ALIVE:
            return False
        # Endgame check (H6): never recall if new expedition wouldn't have enough time to pay off
        min_new_exp_turns = max(25, int(self.mem.radius_est * 0.65))
        if turns_left <= min_new_exp_turns:
            return False

        # Never recall if remaining mice are already carrying solid coin haul!
        total_coins = sum(int(m.get("pocket", {}).get("coins", 0)) for m in mice)
        if total_coins >= 4:
            return False
        # Compute max ETA of remaining mice to exit
        max_eta = 0
        lost_loot_val = 0.0
        for m in mice:
            mx, my = int(m["position"][0]), int(m["position"][1])
            spd = max(1, mouse_speed(m))
            eta = math.ceil(self.mem.exit_distance(mx, my) / spd)
            if eta > max_eta:
                max_eta = eta
            coins = int(m.get("pocket", {}).get("coins", 0))
            lost_loot_val += SCORE_EVAC_MOUSE + coins * SCORE_EVAC_COIN

        if max_eta <= 6:
            return False

        S = self.mem.est_score
        L_cur = self.mem.exp_losses
        pen_now = math.ceil(S * LOSS_PENALTY_RATE * L_cur) if (S > 0 and L_cur > 0) else 0
        pen_rec = math.ceil(S * LOSS_PENALTY_RATE * (L_cur + k)) if S > 0 else 0
        delta_pen = pen_rec - pen_now

        cost = lost_loot_val + delta_pen
        gain = max_eta * float(self._p("expected_squad_rate"))
        return gain > cost * float(self._p("recall_margin"))

    def _plan_combat(
        self,
        mice: List[dict],
        walkable: np.ndarray,
        avoid: np.ndarray,
    ) -> Tuple[Dict[str, dict], Set[str]]:
        """Plan cooperative focus-fire dash attacks (H4). Returns (commands_by_mid, committed_mids)."""
        if not self._p("enable_combat") or not self.mem.enemies:
            return {}, set()

        mouse_by_id = {m["id"]: m for m in mice}
        committed: Set[str] = set()
        cmds: Dict[str, dict] = {}
        used_stop_cells: Set[Tuple[int, int]] = set()

        # Rank visible enemies by loot value + low HP
        enemy_list = list(self.mem.enemies.values())
        enemy_list.sort(
            key=lambda e: (
                int(e.get("immunityTurns", 0)) > 0,
                -(int(e.get("pocket", {}).get("coins", 0)) * 15 + (100 - int(e.get("hp", 100))) * 0.5),
            )
        )

        loss_cost = max(2.0, self.mem.est_score * LOSS_PENALTY_RATE) * float(self._p("safety_mult"))
        agg = float(self._p("combat_aggression"))

        for em in enemy_list:
            if int(em.get("immunityTurns", 0)) > 0:
                continue
            eid = str(em["id"])
            ex, ey = int(em["position"][0]), int(em["position"][1])
            e_hp = int(em.get("hp", 100))
            e_armor = int(em.get("equipment", {}).get("armor", 0))
            e_facing = NAME_TO_DIR.get(em.get("facing", "up"), 0)
            e_coins = int(em.get("pocket", {}).get("coins", 0))
            e_boots = int(em.get("equipment", {}).get("boots", 0))
            e_belt = int(em.get("equipment", {}).get("belt", 0))

            seen_by = [mid for mid in (em.get("seenBy") or []) if mid in mouse_by_id and mid not in committed]
            if not seen_by:
                continue

            # Find all attackers that can legally reach their required facing-aligned strike cell
            options: List[Tuple[int, float, str, List[Tuple[int, int]], bool, Tuple[int, int]]] = []
            for mid in seen_by:
                m = mouse_by_id[mid]
                if int(m.get("dashCooldown", 0)) > 0:
                    continue
                mx, my = int(m["position"][0]), int(m["position"][1])
                mf = NAME_TO_DIR.get(m.get("facing", "up"), 0)
                fdx, fdy = self.mem.dir_vec(mf)
                stop_x, stop_y = ex - fdx, ey - fdy
                if (stop_x, stop_y) in used_stop_cells:
                    continue
                if not self.mem.in_bounds(stop_x, stop_y):
                    continue
                if walkable[stop_y - self.mem.oy, stop_x - self.mem.ox] == 0:
                    continue

                cheese = int(m.get("pocket", {}).get("cheese", 0))
                base_r = mouse_dash_range(m)
                max_r = base_r + (DASH_BOOST_BONUS if cheese > 0 else 0)

                if abs(stop_x - mx) + abs(stop_y - my) > max_r:
                    continue
                path_to_stop = find_path(
                    walkable, avoid,
                    (mx - self.mem.ox, my - self.mem.oy),
                    (stop_x - self.mem.ox, stop_y - self.mem.oy),
                    max_steps=max_r,
                )
                if path_to_stop is None:
                    continue
                world_path = [(px + self.mem.ox, py + self.mem.oy) for px, py in path_to_stop]
                need_boost = len(world_path) > base_r
                dmg = _dash_dmg(mf, e_facing)
                # Prefer high damage, no boost, lower own coin risk
                own_coins = int(m.get("pocket", {}).get("coins", 0))
                priority = dmg - (8.0 if need_boost else 0.0) - own_coins * 1.5
                options.append((dmg, priority, mid, world_path, need_boost, (stop_x, stop_y)))

            if not options:
                continue

            # Greedily pick smallest team of distinct-stop-cell attackers to guarantee a kill
            options.sort(key=lambda o: (-o[0], -o[1]))
            chosen = []
            chosen_stops: Set[Tuple[int, int]] = set()
            effective_dmg = 0
            armor_left = e_armor
            for opt in options:
                dmg, _, mid, wpath, need_boost, stop_cell = opt
                if stop_cell in chosen_stops:
                    continue
                chosen.append(opt)
                chosen_stops.add(stop_cell)
                if armor_left > 0:
                    armor_left -= 1
                else:
                    effective_dmg += dmg
                if effective_dmg >= e_hp:
                    break

            can_kill = effective_dmg >= e_hp
            loot_val = (1.0 + e_coins * 15.0 + e_boots * 10.0 + e_belt * 8.0) * agg
            # Growth Point #1: on huge maps / dense lobbies, kills + hidden bags are massive points!
            risk_cost = sum(
                (loss_cost * 0.20 if int(mouse_by_id[o[2]]["hp"]) <= 50 else 1.5)
                + (5.0 if o[4] else 0.0)
                for o in chosen
            )
            ev = (loot_val + 10.0 if can_kill else (effective_dmg * 0.30 * agg)) - risk_cost

            if can_kill and ev >= min(8.0, float(self._p("combat_min_ev"))):
                for dmg, _, mid, wpath, need_boost, stop_cell in chosen:
                    committed.add(mid)
                    used_stop_cells.add(stop_cell)
                    cmd = {
                        "id": mid,
                        "target": eid,
                        "path": [[px, py] for px, py in wpath] + [[ex, ey]],
                    }
                    if need_boost:
                        cmd["boost"] = True
                    cmds[mid] = cmd
            elif not can_kill and len(chosen) >= 1:
                # Aggressive 50-HP backstab / 30-HP wounded poke (sets up next-turn kill or finishes off weakened foes!)
                dmg0, _, mid0, wpath0, need_boost0, stop_cell0 = chosen[0]
                m0 = mouse_by_id[mid0]
                m0_hp = int(m0.get("hp", 100))
                m0_safe = m0_hp >= 70 or int(m0.get("equipment", {}).get("armor", 0)) > 0
                if m0_safe and not need_boost0 and (
                    (dmg0 >= 50 and agg >= 0.9)
                    or (dmg0 >= 30 and (e_hp <= 60 or e_coins >= 2) and agg >= 1.2)
                ):
                    committed.add(mid0)
                    used_stop_cells.add(stop_cell0)
                    cmds[mid0] = {
                        "id": mid0,
                        "target": eid,
                        "path": [[px, py] for px, py in wpath0] + [[ex, ey]],
                    }

        return cmds, committed

    def _plan_defense(
        self,
        mice: List[dict],
        committed: Set[str],
        threats: Dict[Tuple[int, int], List[Tuple[dict, int]]],
    ) -> Tuple[Dict[str, dict], Set[str]]:
        """Phase-3 defense: heal or face-turn against lethal / heavy enemy dash threats."""
        if not self._p("enable_defense"):
            return {}, set()

        cmds: Dict[str, dict] = {}
        def_mids: Set[str] = set()
        loss_cost = max(2.0, self.mem.est_score * LOSS_PENALTY_RATE) * float(self._p("safety_mult"))

        for m in mice:
            mid = m["id"]
            if mid in committed:
                continue
            if int(m.get("immunityTurns", 0)) > 0:
                continue
            pos = (int(m["position"][0]), int(m["position"][1]))
            hp = int(m.get("hp", 100))
            cheese = int(m.get("pocket", {}).get("cheese", 0))
            coins = int(m.get("pocket", {}).get("coins", 0))
            armor = int(m.get("equipment", {}).get("armor", 0))
            mf = NAME_TO_DIR.get(m.get("facing", "up"), 0)

            threat_list = threats.get(pos) or []
            if not threat_list:
                # Opportunistic heal if badly wounded (<= 50 HP) and carrying loot or high S
                if hp <= 50 and cheese > 0 and (coins >= 2 or loss_cost >= 12.0):
                    cmds[mid] = {"id": mid, "heal": 1}
                    def_mids.add(mid)
                continue

            # Compute worst-case incoming damage if we don't turn vs best facing
            def calc_dmg(test_f: int) -> int:
                dmgs = sorted((_dash_dmg(ef, test_f) for _, ef in threat_list), reverse=True)
                if armor > 0 and dmgs:
                    dmgs = dmgs[1:]
                return sum(dmgs)

            cur_dmg = calc_dmg(mf)
            if cur_dmg == 0:
                continue

            # 1. If lethal right now, check if heal saves us!
            if cur_dmg >= hp and cheese > 0:
                if hp + 50 > cur_dmg:
                    cmds[mid] = {"id": mid, "heal": 1}
                    def_mids.add(mid)
                    continue
                elif cheese >= 2 and min(MAX_HP, hp + 100) > cur_dmg:
                    cmds[mid] = {"id": mid, "heal": 2}
                    def_mids.add(mid)
                    continue

            # 2. Check if turning in place significantly reduces damage (e.g. 50 -> 20)
            best_f = min(range(4), key=calc_dmg)
            best_dmg = calc_dmg(best_f)
            saved = cur_dmg - best_dmg
            mouse_val = 1.0 + coins * 15.0 + loss_cost
            if (cur_dmg >= hp and best_dmg < hp) or (saved >= 30 and mouse_val >= 45.0):
                cmds[mid] = {"id": mid, "facing": DIR_NAMES[best_f]}
                def_mids.add(mid)

        return cmds, def_mids

    def _gather_candidates_for_mouse(
        self,
        m: dict,
        claimed_targets: Set[Tuple[int, int]],
        frontiers: List[Tuple[int, int, int]],
    ) -> List[MacroCandidate]:
        mx, my = int(m["position"][0]), int(m["position"][1])
        coins = int(m.get("pocket", {}).get("coins", 0))
        cheese = int(m.get("pocket", {}).get("cheese", 0))
        eq = m.get("equipment", {})
        has_boots = int(eq.get("boots", 0)) > 0
        has_belt = int(eq.get("belt", 0)) > 0
        has_armor = int(eq.get("armor", 0)) > 0
        has_cap = int(eq.get("cap", 0)) > 0
        coin_cap = BASE_COIN_CAP + (BELT_BONUS if has_belt else 0)
        cheese_cap = BASE_CHEESE_CAP + (BELT_BONUS if has_belt else 0)

        scored: List[Tuple[float, MacroCandidate]] = []

        # 1. Loot bags (highest priority!)
        for (bx, by), b in self.mem.bags.items():
            if (bx, by) in claimed_targets:
                continue
            d = abs(bx - mx) + abs(by - my)
            b_coins = int(b.get("coins", 2))
            b_eq = int(b.get("boots", 0)) + int(b.get("belt", 0)) + int(b.get("armor", 0))
            val = (min(coin_cap - coins, max(1, b_coins)) * 15.0 + b_eq * 12.0) / max(3.0, d)
            scored.append((val, MacroCandidate(bx, by, "bag", max(1, b_coins), b_eq * 10.0)))

        # 2. Coins
        if coins < coin_cap:
            for (cx, cy), amt in self.mem.coins.items():
                if (cx, cy) in claimed_targets:
                    continue
                d = abs(cx - mx) + abs(cy - my)
                if d > 55:
                    continue
                take = min(coin_cap - coins, amt)
                # Bonus if along the way toward exit
                d_exit_here = self.mem.exit_distance(mx, my)
                d_exit_coin = self.mem.exit_distance(cx, cy)
                progress_bonus = max(0, d_exit_here - d_exit_coin) * 0.45
                val = (take * 15.0 + progress_bonus) / max(2.5, d)
                scored.append((val, MacroCandidate(cx, cy, "coin", amt)))

        # 3. Equipment
        if not has_boots:
            for bx, by in self.mem.boots:
                if (bx, by) in claimed_targets:
                    continue
                d = abs(bx - mx) + abs(by - my)
                if d <= 45:
                    scored.append((float(self._p("boots_roi")) / max(2.5, d), MacroCandidate(bx, by, "boots", 1)))
        if not has_belt:
            for bx, by in self.mem.belts:
                if (bx, by) in claimed_targets:
                    continue
                d = abs(bx - mx) + abs(by - my)
                if d <= 40:
                    scored.append((float(self._p("belt_roi")) / max(2.5, d), MacroCandidate(bx, by, "belt", 1)))
        if not has_armor:
            aroi = float(self._p("armor_base_roi")) + 0.0025 * self.mem.est_score * float(self._p("safety_mult"))
            for bx, by in self.mem.armors:
                if (bx, by) in claimed_targets:
                    continue
                d = abs(bx - mx) + abs(by - my)
                if d <= 35:
                    scored.append((aroi / max(3.0, d), MacroCandidate(bx, by, "armor", 1)))
        if not has_cap:
            croi = float(self._p("cap_base_roi")) + 0.0018 * self.mem.est_score * float(self._p("safety_mult"))
            for bx, by in self.mem.caps:
                if (bx, by) in claimed_targets:
                    continue
                d = abs(bx - mx) + abs(by - my)
                if d <= 35:
                    scored.append((croi / max(3.0, d), MacroCandidate(bx, by, "cap", 1)))
        if cheese < cheese_cap:
            for bx, by in self.mem.cheese:
                if (bx, by) in claimed_targets:
                    continue
                d = abs(bx - mx) + abs(by - my)
                if d <= 28:
                    scored.append((float(self._p("cheese_roi")) / max(3.0, d), MacroCandidate(bx, by, "cheese", self.mem.cheese[(bx, by)])))

        # 4. Frontiers (exploration)
        explored_ratio = min(1.0, self.mem.explored_count() / max(1000.0, math.pi * self.mem.radius_est ** 2))
        exp_w = float(self._p("explore_weight")) * (1.2 - 0.85 * explored_ratio)
        if exp_w > 1.0:
            for fx, fy, unk_cnt in frontiers:
                if (fx, fy) in claimed_targets:
                    continue
                d = abs(fx - mx) + abs(fy - my)
                if d > 65:
                    continue
                # Slight pull toward center so exploration discovers inner routes first
                d_exit = self.mem.exit_distance(fx, fy)
                center_pull = 1.0 + 0.35 * (1.0 - min(1.0, d_exit / max(10.0, self.mem.radius_est * 1.3)))
                val = (exp_w * (0.6 + 0.25 * unk_cnt) * center_pull) / max(4.0, d)
                scored.append((val, MacroCandidate(fx, fy, "frontier", unk_cnt)))

        scored.sort(key=lambda t: -t[0])
        top = [c for _, c in scored[: int(self._p("max_candidates"))]]

        # Only add real exit when exit_cells discovered; otherwise add inward frontier fallback!
        if self.mem.exit_cells:
            best_exit = min(self.mem.exit_cells, key=lambda e: abs(e[0] - mx) + abs(e[1] - my))
            top.append(MacroCandidate(best_exit[0], best_exit[1], "exit", 1))
        elif self.mem.center_est is not None:
            top.append(MacroCandidate(self.mem.center_est[0], self.mem.center_est[1], "frontier", 4))
        elif not top:
            top.append(MacroCandidate(mx, my, "frontier", 1))

        return top

    def _beam_search_mouse(
        self,
        m: dict,
        candidates: List[MacroCandidate],
        wave_horizon: int,
        turns_left: int,
        threats: Dict[Tuple[int, int], List[Tuple[dict, int]]],
    ) -> MacroCandidate:
        """Wide individual Macro-Action Beam Search (depth 3, width 28+) over multi-turn target chains."""
        mx, my = int(m["position"][0]), int(m["position"][1])
        coins0 = int(m.get("pocket", {}).get("coins", 0))
        cheese0 = int(m.get("pocket", {}).get("cheese", 0))
        eq = m.get("equipment", {})
        boots0 = int(eq.get("boots", 0)) > 0
        belt0 = int(eq.get("belt", 0)) > 0
        armor0 = int(eq.get("armor", 0)) > 0
        cap0 = int(eq.get("cap", 0)) > 0
        spd0 = mouse_speed(m)

        endgame_limit = max(1, turns_left - int(self._p("endgame_buffer")))
        loss_cost = max(2.0, self.mem.est_score * LOSS_PENALTY_RATE) * float(self._p("safety_mult"))
        sync_w = float(self._p("wave_sync_weight"))
        rate_ref = float(self._p("expected_squad_rate")) / 10.0  # per-mouse opportunity cost per turn
        explored_ratio = min(1.0, self.mem.explored_count() / max(1000.0, math.pi * self.mem.radius_est ** 2))
        exp_w = float(self._p("explore_weight")) * (1.2 - 0.85 * explored_ratio)

        # Exit candidate fallback (only if real exit is known!)
        has_known_exit = bool(self.mem.exit_cells)
        exit_cand = candidates[-1]
        d_exit_now = self.mem.exit_distance(mx, my)
        eta_exit_now = math.ceil(d_exit_now / max(1, spd0))

        # Hard endgame rule: if carrying coins and barely enough turns left to evacuate, go straight to exit!
        if has_known_exit and coins0 > 0 and eta_exit_now + 2 >= endgame_limit:
            return exit_cand

        # Precompute exit distances for all candidates (O(M))
        n_c = len(candidates)
        cand_d_exit = [self.mem.exit_distance(c.x, c.y) for c in candidates]
        cand_danger = [
            (float(self._p("danger_penalty")) if (c.x, c.y) in threats else 0.0)
            + (90.0 if (c.x, c.y) in self.mem.ball_danger_cells else 0.0)
            for c in candidates
        ]

        ring_bias = float(self._p("ring_bias"))
        center_bonus = float(self._p("center_camp_weight"))
        target_bonuses = []
        for i, cand in enumerate(candidates):
            ring = 0.
            if ring_bias > 0 and self.mem.center_est is not None:
                radius = math.hypot(cand.x - self.mem.center_est[0], cand.y - self.mem.center_est[1])
                if abs(radius - self.mem.radius_est * .85) < 4 or abs(radius - self.mem.radius_est * .5) < 4:
                    ring = ring_bias
            target_bonuses.append((ring, center_bonus if cand_d_exit[i] <= 14 and center_bonus > 0 else 0.))

        # Beam state tuple:
        # (eval_score, x, y, turns_used, coins, cheese, boots, belt, armor, cap, visited_mask, first_idx, bonus_acc, evacuated)
        beam = [(
            -1e9, mx, my, 0, coins0, cheese0, boots0, belt0, armor0, cap0, 0, -1, 0.0, False
        )]

        best_val = -1e18
        best_first = n_c - 1  # default: exit

        beam_width = int(self._p("beam_width"))
        beam_depth = int(self._p("beam_depth"))

        # Helper to evaluate terminal evacuation value of a partial beam state
        def eval_state(
            d_ex: int, t_used: int, coins: int, boots: bool,
            bonus_acc: float, evacuated: bool,
        ) -> float:
            spd = 5 + (BOOTS_BONUS if boots else 0)
            if evacuated:
                total_t = max(1, t_used)
                evac_pts = SCORE_EVAC_MOUSE + coins * SCORE_EVAC_COIN
            else:
                rem_t = math.ceil(d_ex / spd)
                total_t = max(1, t_used + rem_t)
                if total_t > endgame_limit:
                    # Cannot evacuate coins before round ends!
                    evac_pts = -coins * 8.0
                else:
                    evac_pts = SCORE_EVAC_MOUSE + coins * SCORE_EVAC_COIN

            # Wave sync penalty for exceeding the squad's wave closing horizon
            over_wave = max(0, total_t - wave_horizon)
            sync_pen = sync_w * over_wave * (rate_ref * 1.8)

            # Effective points-per-turn blended with raw expedition gain
            rate_score = (evac_pts + bonus_acc) / (total_t + 4.0) * 28.0
            raw_score = evac_pts * 0.55 + bonus_acc - total_t * rate_ref * 0.75 - sync_pen
            return rate_score + raw_score

        # Also consider going straight to exit immediately (only if exit known and carrying coins)
        if has_known_exit and coins0 > 0:
            val0 = eval_state(d_exit_now, eta_exit_now, coins0, boots0, 0.0, True)
            best_val = val0
            best_first = n_c - 1

        for depth in range(beam_depth):
            next_beam = []
            for state in beam:
                _, sx, sy, t_used, coins, cheese, boots, belt, armor, cap, vmask, first_idx, bonus_acc, evac = state
                if evac:
                    next_beam.append(state)
                    continue
                spd = 5 + (BOOTS_BONUS if boots else 0)
                c_cap = BASE_COIN_CAP + (BELT_BONUS if belt else 0)
                ch_cap = BASE_CHEESE_CAP + (BELT_BONUS if belt else 0)

                for i in range(n_c):
                    if vmask & (1 << i):
                        continue
                    cand = candidates[i]
                    f_idx = i if first_idx == -1 else first_idx

                    # Estimate travel turns (accounting for detour factor ~1.18 in maze + mandatory end-of-turn stop!)
                    if cand.kind == "exit":
                        dist = self.mem.exit_distance(sx, sy)
                    else:
                        manh = abs(cand.x - sx) + abs(cand.y - sy)
                        dist = int(manh * 1.15) if manh > 6 else manh
                    step_turns = max(1, math.ceil(dist / spd))
                    nt = t_used + step_turns

                    if nt > endgame_limit:
                        continue

                    ncoins = coins
                    ncheese = cheese
                    nboots = boots
                    nbelt = belt
                    narmor = armor
                    ncap = cap
                    nbonus = bonus_acc - cand_danger[i] * (0.35 if depth > 0 else 1.0)
                    nevac = False

                    if cand.kind == "exit":
                        nevac = True
                    elif cand.kind == "coin":
                        if coins >= c_cap:
                            continue
                        take = min(c_cap - coins, cand.amount)
                        ncoins += take
                    elif cand.kind == "bag":
                        take = min(c_cap - coins, cand.amount)
                        ncoins += take
                        nbonus += cand.extra_val
                    elif cand.kind == "boots":
                        if boots:
                            continue
                        nboots = True
                        # Explicit ROI scaled by remaining distance to exit
                        nbonus += float(self._p("boots_roi")) * min(1.4, cand_d_exit[i] / 25.0)
                    elif cand.kind == "belt":
                        if belt:
                            continue
                        nbelt = True
                        nbonus += float(self._p("belt_roi")) * (1.0 if nt + 8 < wave_horizon else 0.25)
                    elif cand.kind == "armor":
                        if armor:
                            continue
                        narmor = True
                        nbonus += float(self._p("armor_base_roi")) + 0.0025 * self.mem.est_score * float(self._p("safety_mult"))
                    elif cand.kind == "cap":
                        if cap:
                            continue
                        ncap = True
                        nbonus += float(self._p("cap_base_roi")) + 0.0018 * self.mem.est_score * float(self._p("safety_mult"))
                    elif cand.kind == "cheese":
                        if cheese >= ch_cap:
                            continue
                        ncheese = min(ch_cap, cheese + cand.amount)
                        nbonus += float(self._p("cheese_roi"))
                    elif cand.kind == "frontier":
                        nbonus += exp_w * (0.65 + 0.25 * cand.amount)

                    ring, center = target_bonuses[i]
                    nbonus += ring
                    nbonus += center

                    sc = eval_state(cand_d_exit[i], nt, ncoins, nboots, nbonus, nevac)
                    if sc > best_val:
                        best_val = sc
                        best_first = f_idx

                    next_beam.append((
                        sc, cand.x, cand.y, nt, ncoins, ncheese, nboots, nbelt, narmor, ncap,
                        vmask | (1 << i), f_idx, nbonus, nevac
                    ))

            if not next_beam:
                break
            next_beam.sort(key=lambda s: -s[0])
            beam = next_beam[:beam_width]

        return candidates[best_first]

    def _choose_preferred_facing(
        self,
        ex: int,
        ey: int,
        threats: Dict[Tuple[int, int], List[Tuple[dict, int]]],
    ) -> Optional[Tuple[int, int]]:
        """Growth Point #1 + H5: Pre-position facing toward predicted enemy position (using `walked`!)
        to unlock next-turn backstabs & cut incoming damage 50->20, OR peek into unknown corridors."""
        if not self._p("enable_facing_pivot"):
            return None
        # 1. Pre-position facing toward nearest vulnerable enemy (predicting 2 steps ahead via `walked`)
        best_e = None
        best_score = -1e9
        for em in self.mem.enemies.values():
            px, py = int(em["position"][0]), int(em["position"][1])
            walked = em.get("walked") or []
            if len(walked) >= 2:
                vx = int(walked[-1][0]) - int(walked[-2][0])
                vy = int(walked[-1][1]) - int(walked[-2][1])
                px += vx * 2
                py += vy * 2
            dx, dy = px - ex, py - ey
            d = abs(dx) + abs(dy)
            if 1 <= d <= 13:
                vuln = (100 - int(em.get("hp", 100))) * 0.4 + int(em.get("pocket", {}).get("coins", 0)) * 10.0
                if int(em.get("immunityTurns", 0)) > 0:
                    vuln -= 30.0
                sc = vuln + (14 - d) * 3.0
                if sc > best_score:
                    best_score = sc
                    best_e = (dx, dy)
        if best_e is not None:
            dx, dy = best_e
            if abs(dx) >= abs(dy):
                return (1, 0) if dx > 0 else (-1, 0)
            return (0, 1) if dy > 0 else (0, -1)

        # 2. Otherwise face toward the side with most unknown cells (or peek out of doorway!)
        best_dir = None
        best_score = 0
        for d_idx, (fdx, fdy) in enumerate(DIR_VEC):
            nx, ny = ex + fdx, ey + fdy
            if not self.mem.in_bounds(nx, ny):
                continue
            if self.mem.grid[ny - self.mem.oy, nx - self.mem.ox] == CELL_WALL:
                continue
            sc = 0
            # Check unknown cells ahead
            for step in (1, 2, 3, 5):
                px, py = ex + fdx * step, ey + fdy * step
                if self.mem.in_bounds(px, py):
                    c = self.mem.grid[py - self.mem.oy, px - self.mem.ox]
                    if c == 0:
                        sc += 2
                    elif c == CELL_WALL:
                        break
            # Corner-peek bonus: side wall at (ex, ey) and open ahead
            ldx, ldy = DIR_VEC[(d_idx - 1) % 4]
            rdx, rdy = DIR_VEC[(d_idx + 1) % 4]
            if (
                (self.mem.in_bounds(ex + ldx, ey + ldy) and self.mem.grid[ey + ldy - self.mem.oy, ex + ldx - self.mem.ox] == CELL_WALL)
                or (self.mem.in_bounds(ex + rdx, ey + rdy) and self.mem.grid[ey + rdy - self.mem.oy, ex + rdx - self.mem.ox] == CELL_WALL)
            ):
                sc += 2
            if sc > best_score:
                best_score = sc
                best_dir = (fdx, fdy)
        return best_dir

    def act(self, obs: dict) -> dict:
        self.mem.update(obs)
        round_id = obs.get("roundId", "")
        turn_no = int(obs.get("turnNo", 0))
        mice = obs.get("mice") or []

        if not mice:
            return {"roundId": round_id, "turnNo": turn_no, "mice": []}

        turns_left = max(1, self.mem.max_turns - turn_no)

        # 1. Squad-level Seppuku / Recall check (EV-based recall or fallback trap-suicide)
        seppuku_ctrl = SeppukuController(
            expected_squad_rate=float(self._p("expected_squad_rate")),
            seppuku_margin=float(self._p("recall_margin")),
        )
        sep_mode, sep_targets = ("none", None)
        if self._p("enable_recall"):
            sep_mode, sep_targets = seppuku_ctrl.evaluate(
                self.mem, mice, turns_left, initial_squad_size=self.mem.initial_squad_size
            )
        if sep_mode == "recall":
            self.last_debug = {"decision": "seppuku_recall", "alive": len(mice), "score": self.mem.est_score}
            return {"roundId": round_id, "turnNo": turn_no, "recall": True, "mice": []}

        walkable_no_spawn = self.mem.get_walkable_mask(allow_unknown=True, allow_spawn=False)
        walkable_with_spawn = self.mem.get_walkable_mask(allow_unknown=True, allow_spawn=True)
        avoid = self.mem.get_active_trap_avoid_mask()
        threats = self.mem.build_enemy_dash_threats()
        wave_horizon = self._compute_wave_horizon(mice, turns_left)

        # 2. Cooperative Combat Layer (Phase 4 dashes)
        cmds_by_id, committed = self._plan_combat(mice, walkable_no_spawn, avoid)

        # 3. Phase-3 Self-Defense Layer (heal / face-turn)
        def_cmds, def_mids = self._plan_defense(mice, committed, threats)
        cmds_by_id.update(def_cmds)
        committed |= def_mids

        # 4. Priority ordering for remaining mice (loaded/near-exit/leaving-spawn first for MAPF)
        remaining = [m for m in mice if m["id"] not in committed]
        remaining.sort(
            key=lambda m: (
                -(int(m.get("pocket", {}).get("coins", 0)) * 15),
                self.mem.exit_distance(int(m["position"][0]), int(m["position"][1])),
            )
        )

        # Reserve end cells of standing/combat/defense mice
        reserved_ends: Set[Tuple[int, int]] = set()
        for mid in committed:
            mc = cmds_by_id.get(mid, {})
            if mc.get("target") and mc.get("path") and len(mc["path"]) >= 2:
                p = mc["path"][-2]
                reserved_ends.add((int(p[0]), int(p[1])))
            else:
                m_obj = next((x for x in mice if x["id"] == mid), None)
                if m_obj:
                    reserved_ends.add((int(m_obj["position"][0]), int(m_obj["position"][1])))

        # Ensure our own cell is walkable in mask, and foreign forbidden cells are NEVER walkable
        for (fx, fy) in self.mem.forbidden_cells:
            if self.mem.in_bounds(fx, fy):
                walkable_no_spawn[fy - self.mem.oy, fx - self.mem.ox] = 0
                walkable_with_spawn[fy - self.mem.oy, fx - self.mem.ox] = 0

        claimed_targets: Set[Tuple[int, int]] = set()
        frontiers = self.mem.get_frontiers(max_count=48)
        debug_targets: Dict[str, dict] = {}
        turns_in_exp = turn_no - self.mem.expedition_start_turn

        for m_idx, m in enumerate(remaining):
            mid = m["id"]
            mx, my = int(m["position"][0]), int(m["position"][1])
            spd = mouse_speed(m)
            in_spawn = (mx, my) in self.mem.spawn_cells or self.mem.get_cell(mx, my) == CELL_SPAWN
            w_mask = walkable_with_spawn if in_spawn else walkable_no_spawn

            # Ensure our own cell is walkable in mask
            if self.mem.in_bounds(mx, my):
                w_mask = w_mask.copy()
                w_mask[my - self.mem.oy, mx - self.mem.ox] = 1

            # Spread exploration across distinct frontiers so mice don't queue behind one bottleneck
            stuck = self.mem.mouse_stuck_turns.get(mid, 0)
            candidates = self._gather_candidates_for_mouse(m, claimed_targets, frontiers)
            if stuck >= 2 and frontiers:
                # Pick a distant unvisited frontier in a different direction to break jams immediately!
                f_alt = [f for f in frontiers if (f[0], f[1]) not in claimed_targets]
                if f_alt:
                    pick = f_alt[(m_idx * 7 + turn_no) % len(f_alt)]
                    chosen = MacroCandidate(pick[0], pick[1], "frontier", pick[2])
                else:
                    chosen = self._beam_search_mouse(m, candidates, wave_horizon, turns_left, threats)
            else:
                chosen = self._beam_search_mouse(m, candidates, wave_horizon, turns_left, threats)

            # Force leaving spawn before turn 9 to avoid 10% delay damage
            if in_spawn and turns_in_exp >= SPAWN_FREE_TURNS - 3 and chosen.x == mx and chosen.y == my:
                if self.mem.exit_cells:
                    ex, ey = next(iter(self.mem.exit_cells))
                    chosen = MacroCandidate(ex, ey, "exit", 1)

            if chosen.kind != "exit":
                claimed_targets.add((chosen.x, chosen.y))

            # Override with fallback trap-suicide target if SeppukuController ordered trap_suicide
            if sep_mode == "trap_suicide" and sep_targets and mid in sep_targets:
                tx, ty = sep_targets[mid]
            else:
                # Subgoal navigation for huge 1000x1000 maps: project distant target (e.g. [500,500]) onto reachable frontier!
                tx, ty = self.mem.pick_subgoal_towards(mx, my, chosen.x, chosen.y, max_dist=95)

            # Build exact path via Numba BFS
            raw_path = find_path(
                w_mask, avoid,
                (mx - self.mem.ox, my - self.mem.oy),
                (tx - self.mem.ox, ty - self.mem.oy),
                max_steps=160,
            )
            if raw_path is None:
                # Retry without avoiding traps (e.g. only passage is through a trap/ball)
                zero_avoid = np.zeros_like(avoid)
                raw_path = find_path(
                    w_mask, zero_avoid,
                    (mx - self.mem.ox, my - self.mem.oy),
                    (tx - self.mem.ox, ty - self.mem.oy),
                    max_steps=160,
                )
            if raw_path is None:
                # Last resort: step toward (tx, ty) using any open neighbor (never freeze!)
                best_nb = None
                best_d = 10**9
                for dx, dy in DIR_VEC:
                    nx, ny = mx + dx, my + dy
                    if self.mem.in_bounds(nx, ny) and w_mask[ny - self.mem.oy, nx - self.mem.ox] != 0:
                        if (nx, ny) not in self.mem.temp_blocked and (nx, ny) not in reserved_ends:
                            dd = abs(nx - tx) + abs(ny - ty)
                            if dd < best_d:
                                best_d = dd
                                best_nb = (nx - self.mem.ox, ny - self.mem.oy)
                if best_nb is not None:
                    raw_path = [best_nb]

            if raw_path:
                world_path = [(px + self.mem.ox, py + self.mem.oy) for px, py in raw_path]
                # Compute preferred facing at destination if spare steps exist
                end_cand = world_path[min(len(world_path), spd) - 1]
                pref_f = self._choose_preferred_facing(end_cand[0], end_cand[1], threats)
                # Convert reserved/danger to local coordinates for helper
                step_world = build_safe_step_with_facing(
                    (mx - self.mem.ox, my - self.mem.oy),
                    [(px - self.mem.ox, py - self.mem.oy) for px, py in world_path],
                    spd,
                    w_mask,
                    {(bx - self.mem.ox, by - self.mem.oy) for bx, by in self.mem.ball_danger_cells},
                    {(rx - self.mem.ox, ry - self.mem.oy) for rx, ry in reserved_ends},
                    prefer_facing_vec=pref_f,
                )
                step_pts = [[px + self.mem.ox, py + self.mem.oy] for px, py in step_world]
                if step_pts:
                    reserved_ends.add((step_pts[-1][0], step_pts[-1][1]))
                    cmds_by_id[mid] = {"id": mid, "path": step_pts}
                else:
                    reserved_ends.add((mx, my))
            else:
                reserved_ends.add((mx, my))

            debug_targets[mid] = {
                "kind": chosen.kind,
                "target": [chosen.x, chosen.y],
                "wave_horizon": wave_horizon,
            }

        self.last_debug = {
            "wave_horizon": wave_horizon,
            "score": self.mem.est_score,
            "explored": self.mem.explored_count(),
            "targets": debug_targets,
        }

        # Remember commanded paths in memory so next turn can learn exact blocked cells (spawn/wall)
        self.mem.last_cmd_paths = {}
        for mid, mc in cmds_by_id.items():
            if mc.get("path"):
                self.mem.last_cmd_paths[mid] = [(int(p[0]), int(p[1])) for p in mc["path"]]

        return {
            "roundId": round_id,
            "turnNo": turn_no,
            "mice": list(cmds_by_id.values()),
        }
