"""SeppukuController: mathematically optimal squad sacrifice / recall to maximize points-per-turn.

Covers two mechanisms:
1. Instant legal recall (`recall: true`) when `1 <= alive <= RECALL_MAX_ALIVE` and EV(seppuku) > EV(continue).
2. Fallback active seppuku (when recall is unavailable, e.g. alive == 4 or server rejected recall):
   routes hopeless/empty stranded mice into the nearest known active ball or hatch (NEVER an enemy,
   so opponents get 0 kill points and 0 loot!) to trigger full 10-mouse squad respawn in 5 turns.
Hard safety guards:
- NEVER seppuku in endgame when a fresh squad cannot complete an expedition before max_turns.
- NEVER sacrifice mice whose carried coin value outweighs expected respawn time-gain.
"""
from __future__ import annotations
import math
from typing import Dict, List, Optional, Tuple

from agents.memory import WorldMemory
from sim.constants import (
    LOSS_PENALTY_RATE,
    RECALL_MAX_ALIVE,
    RESPAWN_WAIT_TURNS,
    SCORE_EVAC_COIN,
    SCORE_EVAC_MOUSE,
    mouse_speed,
)


class SeppukuController:
    """Computes exact EV of seppuku (recall or trap-suicide) vs continuing the current expedition."""

    def __init__(
        self,
        expected_squad_rate: float = 16.0,
        seppuku_margin: float = 1.15,
        enable_fallback_suicide: bool = True,
        min_endgame_turns_factor: float = 0.75,
    ) -> None:
        self.expected_squad_rate = expected_squad_rate
        self.seppuku_margin = seppuku_margin
        self.enable_fallback_suicide = enable_fallback_suicide
        self.min_endgame_turns_factor = min_endgame_turns_factor

    def estimate_survival_prob(self, m: dict, eta_turns: int) -> float:
        hp = int(m.get("hp", 100))
        cheese = int(m.get("pocket", {}).get("cheese", 0))
        eq = m.get("equipment") or {}
        eff_hp = hp + cheese * 50 + (50 if int(eq.get("armor", 0)) > 0 else 0) + (50 if int(eq.get("cap", 0)) > 0 else 0)
        # Per-turn hazard decays slowly; low HP without cheese/equip has much lower survival over long runs
        hazard = 0.008 if eff_hp >= 150 else (0.016 if eff_hp >= 100 else 0.035)
        return max(0.15, math.exp(-hazard * max(1, eta_turns)))

    def evaluate(
        self,
        mem: WorldMemory,
        mice: List[dict],
        turns_left: int,
        initial_squad_size: int = 10,
    ) -> Tuple[str, Optional[Dict[str, Tuple[int, int]]]]:
        """Return decision:
        - ("none", None): keep playing normally
        - ("recall", None): emit `recall: true` immediately
        - ("trap_suicide", {mouse_id: (tx, ty)}): send hopeless mice into nearest known ball/hatch
        """
        k = len(mice)
        if k == 0:
            return "none", None

        # Only consider seppuku when squad is depleted (<= 3, or <= 40% of initial squad)
        max_k_consider = max(RECALL_MAX_ALIVE, int(initial_squad_size * 0.4))
        if k > max_k_consider:
            return "none", None

        # Endgame iron guard: never seppuku if a fresh respawn cannot pay back before round end!
        min_new_trip = max(25, int(mem.radius_est * self.min_endgame_turns_factor / 5.5) + RESPAWN_WAIT_TURNS + 8)
        if turns_left <= min_new_trip:
            return "none", None

        # Compute max ETA to exit and expected value of continuing
        max_eta = 0
        expected_keep_val = 0.0
        total_coins = 0
        for m in mice:
            mx, my = int(m["position"][0]), int(m["position"][1])
            spd = max(1, mouse_speed(m))
            d_ex = mem.exit_distance(mx, my)
            eta = math.ceil(d_ex / spd)
            if eta > max_eta:
                max_eta = eta
            coins = int(m.get("pocket", {}).get("coins", 0))
            total_coins += coins
            p_surv = self.estimate_survival_prob(m, eta)
            expected_keep_val += p_surv * (SCORE_EVAC_MOUSE + coins * SCORE_EVAC_COIN)

        if max_eta <= 6:
            return "none", None

        # Never throw away a rich coin haul unless it is hopelessly far on an empty early score
        S = mem.est_score
        L_cur = mem.exp_losses
        pen_now = math.ceil(S * LOSS_PENALTY_RATE * L_cur) if (S > 0 and L_cur > 0) else 0
        pen_sep = math.ceil(S * LOSS_PENALTY_RATE * (L_cur + k)) if S > 0 else 0
        delta_pen = pen_sep - pen_now

        # P0 Fix: On huge live maps (R > 150), NEVER recall mice carrying ANY coin, equipment, healthy HP, or deep in maze!
        if mem.radius_est > 150:
            for m in mice:
                if int(m.get("pocket", {}).get("coins", 0)) >= 1:
                    return "none", None
                eq = m.get("equipment") or {}
                if any(int(eq.get(k, 0)) > 0 for k in ("boots", "belt", "armor", "cap")):
                    return "none", None
                if int(m.get("hp", 100)) >= 50:
                    return "none", None
                if mem.center_est is not None:
                    r_here = math.hypot(int(m["position"][0]) - mem.center_est[0], int(m["position"][1]) - mem.center_est[1])
                    if r_here < mem.radius_est - 25.0:
                        return "none", None

        # Time saved by resetting now vs waiting max_eta for the last straggler
        # Scale expected squad rate realistically (<= 0.5 pts/turn on huge maps before exit found)
        base_rate = 0.4 if (mem.radius_est > 150 and not mem.exit_cells) else self.expected_squad_rate
        eff_rate = base_rate * (initial_squad_size / 10.0)
        # Discount time saved by remaining round fraction
        usable_saved = min(max_eta, max(0, turns_left - min_new_trip))
        time_gain = usable_saved * eff_rate

        seppuku_cost = expected_keep_val + delta_pen

        # 1. Legal instant recall (1 turn, 0 enemy kills)
        if k <= RECALL_MAX_ALIVE:
            # Extra safety: if mice carry >= 4 coins AND we haven't found exit yet on huge map,
            # don't recall them — let them push to center!
            if total_coins >= 4 and expected_keep_val > time_gain * 0.45:
                return "none", None
            if time_gain > seppuku_cost * self.seppuku_margin:
                return "recall", None
            return "none", None

        # 2. Fallback active trap-suicide when recall is unavailable (e.g. k == 4 out of 10, all empty/low HP)
        if self.enable_fallback_suicide and total_coins == 0 and time_gain > seppuku_cost * (self.seppuku_margin * 1.4):
            hazards: List[Tuple[int, int]] = list(mem.ball_danger_cells)
            for (hx, hy), (kind, af) in mem.traps.items():
                if kind == "hatch" and mem.turn_no >= af - 1:
                    hazards.append((hx, hy))
            if hazards:
                targets: Dict[str, Tuple[int, int]] = {}
                for m in mice:
                    mx, my = int(m["position"][0]), int(m["position"][1])
                    best_h = min(hazards, key=lambda h: abs(h[0] - mx) + abs(h[1] - my))
                    if abs(best_h[0] - mx) + abs(best_h[1] - my) <= 18:
                        targets[m["id"]] = best_h
                if len(targets) == k:
                    return "trap_suicide", targets

        return "none", None
