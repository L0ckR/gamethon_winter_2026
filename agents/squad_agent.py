"""Class-B Algorithm: Centralized Squad System (Global Assignment + Joint Combat + Wave Sync + SeppukuController)."""
from __future__ import annotations
import math
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np

from agents.beam_agent import MacroCandidate, WaveSyncBeamAgent
from agents.seppuku import SeppukuController
from sim.constants import (
    BASE_CHEESE_CAP,
    BASE_COIN_CAP,
    BELT_BONUS,
    CELL_SPAWN,
    LOSS_PENALTY_RATE,
    SCORE_EVAC_COIN,
    SCORE_EVAC_MOUSE,
    mouse_speed,
)
from sim.pathfinder import build_safe_step_with_facing, find_path


def _solve_max_weight_assignment(weights: np.ndarray) -> List[int]:
    """Exact Hungarian / Bellman-Ford min-cost max-weight bipartite matching for N<=10 mice x M<=60 targets.

    Returns list of length N: assigned column index for each row (or -1 if unassigned).
    """
    n, m = weights.shape
    if n == 0 or m == 0:
        return [-1] * n
    # Pad columns so m >= n
    cols = max(n, m)
    cost = np.zeros((n, cols), dtype=np.float64)
    max_w = float(np.max(weights)) + 1.0
    cost[:, :m] = max_w - weights
    if cols > m:
        cost[:, m:] = max_w + 1e5

    # Classic O(n^2 * cols) Hungarian algorithm (for n<=10, cols<=60 -> <0.05 ms!)
    u = np.zeros(n + 1, dtype=np.float64)
    v = np.zeros(cols + 1, dtype=np.float64)
    p = np.zeros(cols + 1, dtype=np.int32)
    way = np.zeros(cols + 1, dtype=np.int32)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(cols + 1, 1e18, dtype=np.float64)
        used = np.zeros(cols + 1, dtype=np.bool_)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = 1e18
            j1 = 0
            for j in range(1, cols + 1):
                if not used[j]:
                    cur = cost[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    assign = [-1] * n
    for j in range(1, cols + 1):
        if p[j] > 0 and (j - 1) < m:
            assign[p[j] - 1] = j - 1
    return assign


class CentralizedSquadAgent(WaveSyncBeamAgent):
    """Class B: Manages all mice as ONE unified system:
    - Global Hungarian Assignment over shared global pool of coins, bags, equipment, frontiers & exit slots
    - Joint Focus-Fire Combat & Phase-3 Defense
    - Unified Wave Sync horizon & SeppukuController (instant EV-recall + fallback trap-suicide)
    - Priority MAPF collision resolution & free facing pivots
    """

    name = "centralized_squad"

    def act(self, obs: dict) -> dict:
        self.mem.update(obs)
        round_id = obs.get("roundId", "")
        turn_no = int(obs.get("turnNo", 0))
        mice = obs.get("mice") or []
        if not mice:
            return {"roundId": round_id, "turnNo": turn_no, "mice": []}

        turns_left = max(1, self.mem.max_turns - turn_no)

        # 1. Global Seppuku Controller
        sep_ctrl = SeppukuController(
            expected_squad_rate=float(self._p("expected_squad_rate")),
            seppuku_margin=float(self._p("recall_margin")),
            enable_fallback_suicide=True,
        )
        sep_mode, sep_targets = ("none", None)
        if self._p("enable_recall"):
            sep_mode, sep_targets = sep_ctrl.evaluate(
                self.mem, mice, turns_left, initial_squad_size=self.mem.initial_squad_size
            )
        if sep_mode == "recall":
            self.last_debug = {"decision": "squad_seppuku_recall", "alive": len(mice), "score": self.mem.est_score}
            return {"roundId": round_id, "turnNo": turn_no, "recall": True, "mice": []}

        walkable_no_spawn = self.mem.get_walkable_mask(allow_unknown=True, allow_spawn=False)
        walkable_with_spawn = self.mem.get_walkable_mask(allow_unknown=True, allow_spawn=True)
        for (fx, fy) in self.mem.forbidden_cells:
            if self.mem.in_bounds(fx, fy):
                walkable_no_spawn[fy - self.mem.oy, fx - self.mem.ox] = 0
                walkable_with_spawn[fy - self.mem.oy, fx - self.mem.ox] = 0

        avoid = self.mem.get_active_trap_avoid_mask()
        threats = self.mem.build_enemy_dash_threats()
        wave_horizon = self._compute_wave_horizon(mice, turns_left)

        # 2. Joint Focus-Fire Combat & Phase-3 Defense
        cmds_by_id, committed = self._plan_combat(mice, walkable_no_spawn, avoid)
        def_cmds, def_mids = self._plan_defense(mice, committed, threats)
        cmds_by_id.update(def_cmds)
        committed |= def_mids

        remaining = [m for m in mice if m["id"] not in committed]
        if not remaining:
            self.mem.last_cmd_paths = {mid: [(int(p[0]), int(p[1])) for p in mc["path"]] for mid, mc in cmds_by_id.items() if mc.get("path")}
            return {"roundId": round_id, "turnNo": turn_no, "mice": list(cmds_by_id.values())}

        # 3. Build ONE shared global candidate pool (distinct items + 1 exit slot per mouse so multiple can evac!)
        pool: List[MacroCandidate] = []
        seen_xy: Set[Tuple[int, int]] = set()

        for (bx, by), b in list(self.mem.bags.items())[:12]:
            b_coins = max(2, int(b.get("coins", 0)))  # hidden live bags are valuable!
            pool.append(MacroCandidate(bx, by, "bag", b_coins, 15.0))
            seen_xy.add((bx, by))
        for (cx, cy), amt in list(self.mem.coins.items())[:28]:
            if (cx, cy) not in seen_xy:
                pool.append(MacroCandidate(cx, cy, "coin", amt))
                seen_xy.add((cx, cy))
        for kind, gset in (("boots", self.mem.boots), ("belt", self.mem.belts), ("armor", self.mem.armors), ("cap", self.mem.caps)):
            for (ix, iy) in list(gset)[:8]:
                if (ix, iy) not in seen_xy:
                    pool.append(MacroCandidate(ix, iy, kind, 1))
                    seen_xy.add((ix, iy))
        for (cx, cy), amt in list(self.mem.cheese.items())[:8]:
            if (cx, cy) not in seen_xy:
                pool.append(MacroCandidate(cx, cy, "cheese", amt))
                seen_xy.add((cx, cy))

        frontiers = self.mem.get_frontiers(max_count=20)
        for fx, fy, unk in frontiers:
            if (fx, fy) not in seen_xy:
                pool.append(MacroCandidate(fx, fy, "frontier", unk))
                seen_xy.add((fx, fy))

        # Add one dedicated exit/center-push slot per remaining mouse so all loaded mice can rush center simultaneously!
        ex_target = None
        if self.mem.exit_cells:
            ex_target = next(iter(self.mem.exit_cells))
            ex_kind = "exit"
        elif self.mem.center_est is not None:
            ex_target = self.mem.center_est
            ex_kind = "exit"
        if ex_target is not None:
            for _ in range(len(remaining)):
                pool.append(MacroCandidate(ex_target[0], ex_target[1], ex_kind, 1))

        # 4. Build exact N x M utility matrix and solve Global Hungarian Assignment!
        N = len(remaining)
        M = len(pool)
        W = np.full((N, M), -1e4, dtype=np.float64)
        explored_ratio = min(1.0, self.mem.explored_count() / max(1000.0, math.pi * self.mem.radius_est ** 2))
        exp_w = float(self._p("explore_weight")) * (1.2 - 0.85 * explored_ratio)
        endgame_limit = max(1, turns_left - int(self._p("endgame_buffer")))
        loss_cost = max(2.0, self.mem.est_score * LOSS_PENALTY_RATE) * float(self._p("safety_mult"))
        has_known_exit = bool(self.mem.exit_cells)

        for i, m in enumerate(remaining):
            mx, my = int(m["position"][0]), int(m["position"][1])
            spd = max(1, mouse_speed(m))
            coins = int(m.get("pocket", {}).get("coins", 0))
            cheese = int(m.get("pocket", {}).get("cheese", 0))
            eq = m.get("equipment", {})
            has_boots = int(eq.get("boots", 0)) > 0
            has_belt = int(eq.get("belt", 0)) > 0
            has_armor = int(eq.get("armor", 0)) > 0
            has_cap = int(eq.get("cap", 0)) > 0
            c_cap = BASE_COIN_CAP + (BELT_BONUS if has_belt else 0)
            ch_cap = BASE_CHEESE_CAP + (BELT_BONUS if has_belt else 0)
            d_ex_now = self.mem.exit_distance(mx, my)
            eta_ex_now = math.ceil(d_ex_now / spd)
            must_evac = coins > 0 and (coins >= c_cap or eta_ex_now + 3 >= endgame_limit)

            for j, c in enumerate(pool):
                manh = abs(c.x - mx) + abs(c.y - my)
                t_go = max(1, math.ceil((manh * 1.15) / spd))
                d_ex_c = self.mem.exit_distance(c.x, c.y)
                t_after = math.ceil(d_ex_c / spd)
                danger = (float(self._p("danger_penalty")) if (c.x, c.y) in threats else 0.0) + (
                    95.0 if (c.x, c.y) in self.mem.ball_danger_cells else 0.0
                )

                if c.kind == "exit":
                    if coins >= c_cap:
                        val = 300.0 + coins * 25.0 - t_go * 1.5
                    elif must_evac:
                        val = 260.0 + coins * 20.0 - t_go * 1.5
                    elif has_known_exit and coins > 0:
                        over = max(0, eta_ex_now - wave_horizon)
                        val = (SCORE_EVAC_MOUSE + coins * SCORE_EVAC_COIN) / (t_go + 3.0) * 26.0 + over * 4.0
                    elif not has_known_exit and coins >= 3:
                        # Push aggressively inward toward [500, 500] to discover the center exit!
                        val = 95.0 + coins * 14.0
                    else:
                        val = 12.0 if not has_known_exit else -10.0
                    W[i, j] = val - danger * 0.3
                    continue

                if must_evac:
                    W[i, j] = -500.0
                    continue
                if t_go + t_after > endgame_limit and coins > 0:
                    W[i, j] = -300.0
                    continue

                over_w = max(0, (t_go + t_after) - wave_horizon)
                sync_pen = float(self._p("wave_sync_weight")) * over_w * 2.5

                if c.kind == "coin":
                    if coins >= c_cap:
                        continue
                    take = min(c_cap - coins, c.amount)
                    val = (take * 15.0) / (t_go + 1.5) * 8.0 + max(0, d_ex_now - d_ex_c) * 0.5
                elif c.kind == "bag":
                    take = min(c_cap - coins, c.amount)
                    val = (take * 15.0 + c.extra_val) / (t_go + 1.5) * 9.0
                elif c.kind == "boots":
                    if has_boots:
                        continue
                    val = float(self._p("boots_roi")) * min(1.5, d_ex_c / 25.0) / (t_go + 1.5) * 7.0
                elif c.kind == "belt":
                    if has_belt:
                        continue
                    val = float(self._p("belt_roi")) / (t_go + 1.5) * 6.5
                elif c.kind == "armor":
                    if has_armor:
                        continue
                    val = (float(self._p("armor_base_roi")) + 0.0025 * self.mem.est_score) / (t_go + 1.5) * 6.0
                elif c.kind == "cap":
                    if has_cap:
                        continue
                    val = (float(self._p("cap_base_roi")) + 0.0018 * self.mem.est_score) / (t_go + 1.5) * 6.0
                elif c.kind == "cheese":
                    if cheese >= ch_cap:
                        continue
                    val = float(self._p("cheese_roi")) / (t_go + 1.5) * 5.0
                elif c.kind == "frontier":
                    # Strong inward progress bonus so squad sweeps toward center!
                    inward = max(0, d_ex_now - d_ex_c) * 0.9
                    val = (exp_w * (0.7 + 0.25 * c.amount) + inward) / (t_go + 2.5) * 5.5
                else:
                    val = 0.0

                W[i, j] = val - danger - sync_pen

        assignment = _solve_max_weight_assignment(W)

        # 5. Execute paths in MAPF priority order (loaded/closest-to-exit first)
        order = sorted(
            range(N),
            key=lambda i: (
                -(int(remaining[i].get("pocket", {}).get("coins", 0)) * 15),
                self.mem.exit_distance(int(remaining[i]["position"][0]), int(remaining[i]["position"][1])),
            ),
        )

        reserved_ends: Set[Tuple[int, int]] = set()
        for mid in committed:
            mc = cmds_by_id.get(mid, {})
            if mc.get("target") and mc.get("path") and len(mc["path"]) >= 2:
                reserved_ends.add((int(mc["path"][-2][0]), int(mc["path"][-2][1])))
            else:
                mo = next((x for x in mice if x["id"] == mid), None)
                if mo:
                    reserved_ends.add((int(mo["position"][0]), int(mo["position"][1])))

        debug_targets: Dict[str, dict] = {}
        for i in order:
            m = remaining[i]
            mid = m["id"]
            mx, my = int(m["position"][0]), int(m["position"][1])
            spd = mouse_speed(m)
            in_spawn = (mx, my) in self.mem.spawn_cells or self.mem.get_cell(mx, my) == CELL_SPAWN
            w_mask = (walkable_with_spawn if in_spawn else walkable_no_spawn).copy()
            if self.mem.in_bounds(mx, my):
                w_mask[my - self.mem.oy, mx - self.mem.ox] = 1

            col = assignment[i]
            chosen = pool[col] if (0 <= col < M) else MacroCandidate(mx, my, "frontier", 1)

            if sep_mode == "trap_suicide" and sep_targets and mid in sep_targets:
                tx, ty = sep_targets[mid]
            else:
                tx, ty = self.mem.pick_subgoal_towards(mx, my, chosen.x, chosen.y, max_dist=95)

            raw_path = find_path(w_mask, avoid, (mx - self.mem.ox, my - self.mem.oy), (tx - self.mem.ox, ty - self.mem.oy), max_steps=160)
            if raw_path is None:
                raw_path = find_path(w_mask, np.zeros_like(avoid), (mx - self.mem.ox, my - self.mem.oy), (tx - self.mem.ox, ty - self.mem.oy), max_steps=160)

            if raw_path:
                world_path = [(px + self.mem.ox, py + self.mem.oy) for px, py in raw_path]
                end_cand = world_path[min(len(world_path), spd) - 1]
                pref_f = self._choose_preferred_facing(end_cand[0], end_cand[1], threats)
                step_local = build_safe_step_with_facing(
                    (mx - self.mem.ox, my - self.mem.oy),
                    [(px - self.mem.ox, py - self.mem.oy) for px, py in world_path],
                    spd,
                    w_mask,
                    {(bx - self.mem.ox, by - self.mem.oy) for bx, by in self.mem.ball_danger_cells},
                    {(rx - self.mem.ox, ry - self.mem.oy) for rx, ry in reserved_ends},
                    prefer_facing_vec=pref_f,
                )
                step_pts = [[px + self.mem.ox, py + self.mem.oy] for px, py in step_local]
                if step_pts:
                    reserved_ends.add((step_pts[-1][0], step_pts[-1][1]))
                    cmds_by_id[mid] = {"id": mid, "path": step_pts}
                else:
                    reserved_ends.add((mx, my))
            else:
                reserved_ends.add((mx, my))
            debug_targets[mid] = {"kind": chosen.kind, "target": [chosen.x, chosen.y], "seppuku": sep_mode}

        self.mem.last_cmd_paths = {
            mid: [(int(p[0]), int(p[1])) for p in mc["path"]]
            for mid, mc in cmds_by_id.items()
            if mc.get("path")
        }
        self.last_debug = {"class": "CentralizedSquad", "seppuku": sep_mode, "targets": debug_targets}
        return {"roundId": round_id, "turnNo": turn_no, "mice": list(cmds_by_id.values())}
