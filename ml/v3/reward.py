"""Validated Potential-Based + Official-Event Reward for DatsEscape Squad RL (ml/v3).

Design invariants:
1. Official score events scaled by 1/15.0 (1 delivered coin = +1.0, 7 coins = +7.07):
   +(step_evac_mice + 15*step_evac_coins + step_kills - step_penalty) / 15.0
2. Strict Ng-style Potential-Based Shaping (gamma = 0.992):
   Phi(s) = sum_alive [ coins * (2.0 + 11.0 * (1 - min(1, r/R))^1.15)
                        + 1.5*belt + 1.2*boots + 0.8*cap + 0.6*cheese*(hp/100) ] / 15.0
   Because dying drops Phi(s') -> 0, picking coins and dying yields STRICTLY NEGATIVE net reward!
3. Rival carrier denial bonus (+0.25 * killed_enemy_coins) + survival/anti-stall penalties.
"""
from __future__ import annotations

import math
from typing import Dict
from itertools import combinations

from ml.v3.formation import PACK_RADIUS, distance


def compute_potential(eng, team_id: str) -> float:
    tm = eng.teams[team_id]
    cx, cy = float(eng.maze.cx), float(eng.maze.cy)
    rad = max(20.0, float(eng.maze.radius))
    phi = 0.0
    for m in tm.mice:
        if not m.alive:
            continue
        r = math.hypot(float(m.x) - cx, float(m.y) - cy)
        closeness = max(0.0, 1.0 - min(1.0, r / rad))
        coin_val = float(m.coins) * (2.0 + 11.0 * (closeness ** 1.15))
        eq_val = (1.8 if m.belt > 0 else 0.0) + (1.4 if m.boots > 0 else 0.0) + (1.8 if m.cap > 0 else 0.0) + (0.8 if m.armor > 0 else 0.0)
        hp_val = 2.8 * (float(m.hp) / 100.0)
        cheese_val = 1.2 * float(min(3, int(m.cheese)))
        phi += coin_val + eq_val + hp_val + cheese_val
    return phi / 15.0


class SquadRewardTracker:
    """Tracks per-team potential & per-step RL rewards without coin-farming exploits."""

    def __init__(self, gamma: float = 0.992) -> None:
        self.gamma = float(gamma)
        self.prev_positions = {}
        self.prev_phi: Dict[str, float] = {}
        self.prev_exp: Dict[str, int] = {}

    def reset_team(self, eng, team_id: str, explored: int = 0) -> None:
        self.prev_phi[team_id] = compute_potential(eng, team_id)
        self.prev_exp[team_id] = int(explored)
        self.prev_positions[team_id] = {m.id: (m.x, m.y) for m in eng.teams[team_id].mice if m.alive}

    def step_reward(
        self,
        eng,
        team_id: str,
        now_explored: int,
        repeat_visits: int = 0,
        spawn_delay_hits: int = 0,
        killed_enemy_coins: int = 0,
        known_traps=None,
        pack_radius: int = PACK_RADIUS,
    ) -> float:
        tm = eng.teams[team_id]
        phi_prev = self.prev_phi.get(team_id, 0.0)
        phi_new = compute_potential(eng, team_id)
        self.prev_phi[team_id] = phi_new

        prev_e = self.prev_exp.get(team_id, now_explored)
        self.prev_exp[team_id] = int(now_explored)

        # 1. Exact official tournament score delta (1 delivered coin = +1.0)
        official = (
            float(tm.step_evac_mice)
            + 15.0 * float(tm.step_evac_coins)
            + float(tm.step_kills)
            - float(tm.step_penalty)
        ) / 15.0

        # 2. Strict potential-based progress shaping (gamma * Phi(s') - Phi(s))
        shaping = self.gamma * phi_new - phi_prev

        # 3. Combat denial & survival/anti-stall terms
        denial = 0.25 * float(killed_enemy_coins) + 0.45 * float(tm.step_kills)
        explore_b = min(0.05, 0.0015 * float(max(0, int(now_explored) - prev_e)))
        positions = {m.id: (m.x, m.y) for m in tm.mice if m.alive}
        previous = self.prev_positions.get(team_id, {})
        self.prev_positions[team_id] = positions
        pairs = list(combinations(sorted(previous.keys() & positions.keys()), 2))
        def excess(coords):
            return sum(max(0, distance(coords[a], coords[b]) - pack_radius)
                       for a, b in pairs) / max(1, len(pairs))
        # Charge for spreading out, without paying for regroup/respawn cycles.
        dispersion = min(0.09, 0.015 * max(0.0, excess(positions) - excess(previous)))
        collisions = sum(move.get("reason") == "collision" for move in tm.last_moves)
        known_hits = 0
        unk_trap_hits = 0
        known_tp_hits = 0
        unk_tp_hits = 0
        for mv in tm.last_moves:
            rsn = mv.get("reason")
            pos = mv.get("position")
            pt = (int(pos[0]), int(pos[1])) if pos and len(pos) >= 2 else None
            if rsn == "trap":
                if known_traps and pt is not None and pt in known_traps:
                    known_hits += 1
                else:
                    unk_trap_hits += 1
            elif rsn == "teleport":
                if known_traps and pt is not None and pt in known_traps:
                    known_tp_hits += 1
                else:
                    unk_tp_hits += 1
        ball_hits = sum(1 for ev in getattr(tm, "last_trap_events", ()) if ev.get("type") == "ball")
        trap_pen = min(
            0.80,
            0.06 * unk_trap_hits + 0.22 * known_hits + 0.06 * ball_hits
            + 0.02 * unk_tp_hits + 0.06 * known_tp_hits,
        )
        penalties = (
            dispersion + 0.04 * collisions + trap_pen +
            0.35 * float(tm.step_deaths)
            + 0.08 * float(spawn_delay_hits)
            + 0.03 * float(repeat_visits)
        )
        return float(official + shaping + denial + explore_b - penalties)
