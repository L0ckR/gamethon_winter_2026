"""exp_046_center_convoy: Armed Center-Breakthrough Convoy for 823x823..911x911 Arenas.

Core architecture designed directly from live server ground truth (test-6..test-12):
1. Full-world Zero-Allocation Numba Freespace-Assumption A* straight to (cx, cy) / evacuationCells
   (eliminates dead-end stalling completely; < 2-8 ms/turn on 823x823).
2. Persistent Rolling Ball-6 Tracker & Zero-Crossing Safety (tracks balls even 2 turns after leaving FOV,
   never crosses a ball's 6-cell sweep -> targets ballDeaths ~ 0).
3. HP = 100 Cheese Shield (prioritizes heal(1) whenever hp <= 50 and cheese >= 1 -> immune to hidden hatches).
4. Corridor Detour Budget (loots bags/coins/cheese with small detour along the inward highway,
   switches to Express Delivery once pocket is full or endgame approaches).
5. Opportunistic En-Route Combat (protects carriers >= 4 coins; escorts execute 1-turn focus-fire kills
   & backstabs on enemies along the route with small detour, harvesting +1 pt + belt/boots/cap/coins bags).
6. Multi-Wave Recall (restarts a fresh 5-mouse wave after evacuations when only 1-2 empty distant mice remain).
"""
from __future__ import annotations

import math
from collections import deque
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np

from agents.base import BaseAgent
from agents.memory import WorldMemory
from sim.constants import (
    BALL_SPEED,
    BASE_CHEESE_CAP,
    BASE_COIN_CAP,
    BELT_BONUS,
    CELL_EXIT,
    CELL_FLOOR,
    CELL_SPAWN,
    CELL_VOID,
    CELL_WALL,
    DASH_BOOST_BONUS,
    DASH_BOOST_COST,
    DIR_NAMES,
    DIR_VEC,
    DMG_BACK,
    DMG_FRONT,
    DMG_SIDE,
    NAME_TO_DIR,
    OPPOSITE_DIR,
    RECALL_MAX_ALIVE,
    mouse_speed,
    mouse_dash_range,
)
from sim.pathfinder import FreespaceAStarWorkspace


def _dash_dmg(atk_f: int, tgt_f: int) -> int:
    if atk_f == tgt_f:
        return DMG_BACK
    if atk_f == OPPOSITE_DIR[tgt_f]:
        return DMG_FRONT
    return DMG_SIDE


class CenterConvoyAgent(BaseAgent):
    """Armed center-delivery convoy with Freespace A*, Ball-6 solver & opportunistic combat."""

    name = "center_convoy"

    DEFAULT_PARAMS: Dict[str, Any] = {
        # Navigation & A*
        "unknown_cost": 1.12,
        "h_weight": 1.15,
        "max_expansions": 300000,
        "ally_path_penalty": 0.30,
        # Corridor detour budgets (extra steps beyond straight inward progress)
        "bag_detour": 26.0,
        "coin_detour": 22.0,
        "coin_detour_inner": 14.0,
        "cheese_detour_zero": 28.0,
        "cheese_detour_one": 14.0,
        "equip_detour": 24.0,
        "max_loot_dist": 45,
        # Survival
        "heal_hp_threshold": 50,
        "carrier_heal_hp": 75,         # 75 HP dies to 1 blind ball (-75)! Top up to 100 HP!
        "surplus_cheese_heal_hp": 75,  # if cheese >= 2, always top up from 75 -> 100
        "ball_memory_turns": 4,
        "ball_lane_memory_turns": 18,
        "death_zone_turns": 55,
        "death_zone_radius": 3,
        "max_loot_outward_dr": 4.0,
        # En-route opportunistic combat
        "enable_combat": True,
        "carrier_coin_protect": 4,     # mice with >= 4 coins refuse risky fights
        "combat_detour": 14.0,
        "combat_min_hp": 75,
        "intercept_max_dist": 11,
        "allow_boost_kill": True,
        # Multi-wave recall & anti-stall
        "enable_recall": True,
        "recall_min_turns_left": 210,
        "recall_min_r": 185.0,
        "recall_stuck_turns": 20,
        "no_progress_reset_turns": 24,
    }

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(params)
        self.cfg = dict(self.DEFAULT_PARAMS)
        if params:
            self.cfg.update(params)
        self.mem = WorldMemory()
        self._reset_internal()

    def _reset_internal(self) -> None:
        self._round_id: Optional[str] = None
        self._W: int = 0
        self._H: int = 0
        self._world_grid: Optional[np.ndarray] = None
        self._world_pen: Optional[np.ndarray] = None
        self._astar: Optional[FreespaceAStarWorkspace] = None
        self._dirty_pen: List[Tuple[int, int]] = []
        self._path_cache: Dict[str, Tuple[Tuple[int, int], List[Tuple[int, int]]]] = {}
        self._tracked_balls: Dict[Tuple[int, int], Tuple[int, int, int, int, bool]] = {}
        self._ball_danger: Set[Tuple[int, int]] = set()
        self._evac_this_wave: int = 0
        self._wave_start_turn: int = 0
        self._prev_alive_count: int = 0
        self._prev_mice_ids: Set[str] = set()
        self._recent_pos: Dict[str, deque] = {}
        self._visited_bags: Dict[str, Set[Tuple[int, int]]] = {}
        self._bag_depleted_eq: Set[Tuple[int, int]] = set()
        self._best_r: Dict[str, float] = {}
        self._last_progress_turn: Dict[str, int] = {}
        self._force_center_until: Dict[str, int] = {}
        self._loot_blacklist: Dict[str, Dict[Tuple[int, int], int]] = {}
        self._failed_approach = {}
        self._sent_turn = -2
        self._reroll_round = None
        self._reroll_wave = None
        self._death_zones: Dict[Tuple[int, int], int] = {}
        self._ball_lane_memory: Dict[Tuple[int, int], int] = {}
        self._confirmed_ball_floor = set()
        self._ball_axis_seen = set()
        self._ball_axis_pending = set()
        self._prev_mouse_pos: Dict[str, Tuple[int, int]] = {}

    def reset(self) -> None:
        self.mem.reset("")
        self._reset_internal()

    def _p(self, key: str) -> Any:
        return self.cfg[key]

    # ------------------------------------------------------------------ world grid sync
    def _ensure_world_grid(self, obs: dict) -> None:
        rid = obs.get("roundId")
        if rid and rid != self._round_id:
            self._reset_internal()
            self._round_id = rid

        sz = obs.get("size")
        if sz and len(sz) == 2 and sz[0] > 0 and sz[1] > 0:
            W, H = int(sz[0]), int(sz[1])
        elif self.mem.map_size is not None:
            W, H = self.mem.map_size
        else:
            # Fallback if size missing (legacy sim)
            max_x = max([120] + [int(m["position"][0]) + 60 for m in obs.get("mice") or []])
            max_y = max([120] + [int(m["position"][1]) + 60 for m in obs.get("mice") or []])
            W = max(self._W, max_x, 160)
            H = max(self._H, max_y, 160)

        if self._world_grid is None or W > self._W or H > self._H:
            new_W = max(self._W, W)
            new_H = max(self._H, H)
            ng = np.zeros((new_H, new_W), dtype=np.uint8)
            if self._world_grid is not None:
                ng[:self._H, :self._W] = self._world_grid
            # A restored live agent already has terrain in memory before its first action.
            ox, oy = self.mem.ox, self.mem.oy
            cached = self.mem.grid
            x0, y0 = max(0, ox), max(0, oy)
            x1, y1 = min(new_W, ox+cached.shape[1]), min(new_H, oy+cached.shape[0])
            if x1 > x0 and y1 > y0:
                src = cached[y0-oy:y1-oy,x0-ox:x1-ox]
                dst = ng[y0:y1,x0:x1]
                np.copyto(dst, src, where=(dst == CELL_VOID) & (src != CELL_VOID))
            self._world_grid = ng
            self._world_pen = np.zeros((new_H, new_W), dtype=np.float32)
            self._untested_pen = np.zeros((new_H, new_W), dtype=np.float32)
            # Restore untested floor penalty on already-known floor cells not yet proven safe
            if np.any(ng == CELL_FLOOR):
                self._untested_pen[ng == CELL_FLOOR] = 0.35
                for sx, sy in self.mem.proven_safe | self._confirmed_ball_floor:
                    if 0 <= sx < new_W and 0 <= sy < new_H:
                        self._untested_pen[sy, sx] = 0.0
                self._world_pen[:, :] = self._untested_pen
            self._dirty_pen = []
            self._W = new_W
            self._H = new_H
            self._astar = FreespaceAStarWorkspace(new_W, new_H, max_expansions=int(self._p("max_expansions")))

        g = self._world_grid
        W, H = self._W, self._H
        forb = self.mem.forbidden_cells
        cur_sp = getattr(self.mem, "current_spawn_zone", set())
        old_sp = self.mem.spawn_cells - cur_sp

        for p in obs.get("cells") or []:
            x, y = int(p[0]), int(p[1])
            if 0 <= x < W and 0 <= y < H:
                if (x, y) in self.mem.wall_cells:
                    g[y, x] = CELL_WALL
                elif (x, y) in forb or (x, y) in old_sp:
                    g[y, x] = CELL_SPAWN
                elif g[y, x] != CELL_EXIT:
                    if (g[y, x] != CELL_FLOOR and (x, y) not in self.mem.proven_safe
                            and (x, y) not in self._confirmed_ball_floor):
                        self._untested_pen[y, x] = 0.35
                        if self._world_pen[y, x] < 0.35:
                            self._world_pen[y, x] = 0.35
                    g[y, x] = CELL_FLOOR

        # Sync all walls learned via move truncation (reason == 'wall'/'border') — NEVER overwrite with CELL_SPAWN!
        for (wx, wy) in self.mem.wall_cells:
            if 0 <= wx < W and 0 <= wy < H:
                g[wy, wx] = CELL_WALL
                self._untested_pen[wy, wx] = 0.0

        # Clear untested penalty on newly proven-safe cells (O(delta) per turn)
        for sx, sy in self.mem.new_proven_safe:
            if 0 <= sx < W and 0 <= sy < H:
                self._untested_pen[sy, sx] = 0.0
                if self._world_pen[sy, sx] <= 0.36:
                    self._world_pen[sy, sx] = 0.0

        for p in obs.get("walls") or []:
            x, y = int(p[0]), int(p[1])
            if 0 <= x < W and 0 <= y < H:
                g[y, x] = CELL_WALL

        for p in obs.get("evacuationCells") or []:
            x, y = int(p[0]), int(p[1])
            if 0 <= x < W and 0 <= y < H:
                g[y, x] = CELL_EXIT

        for (ex, ey) in self.mem.exit_cells:
            if 0 <= ex < W and 0 <= ey < H:
                g[ey, ex] = CELL_EXIT

        # Mark only confirmed foreign spawns & previous-wave spawns as CELL_SPAWN (never current_spawn_zone or walls!)
        for (fx, fy) in forb:
            if 0 <= fx < W and 0 <= fy < H and (fx, fy) not in cur_sp and (fx, fy) not in self.mem.wall_cells:
                if g[fy, fx] != CELL_WALL:
                    g[fy, fx] = CELL_SPAWN
        for (sx, sy) in old_sp:
            if 0 <= sx < W and 0 <= sy < H and g[sy, sx] != CELL_WALL:
                g[sy, sx] = CELL_SPAWN

        # Opponents can enter cells outside our field of view. A crossed tile is
        # navigable terrain, but may be a foreign spawn or contain a dormant trap.
        if self.cfg.get("enemy_track_floor"):
            for enemy in obs.get("enemy") or ():
                for x, y in enemy.get("walked") or ():
                    if (0 <= x < W and 0 <= y < H and g[y, x] == CELL_VOID
                            and (x, y) not in self.mem.wall_cells and (x, y) not in forb):
                        g[y, x] = CELL_FLOOR
                        self._untested_pen[y, x] = 0.35
                        self._world_pen[y, x] = max(self._world_pen[y, x], 0.35)

        # A visible ball certifies only its connected straight corridor. Extend
        # either end when new observations resolve the fog at that boundary.
        pending = self._ball_axis_pending
        for ball in obs.get("traps") or ():
            if ball.get("type") == "ball" and ball.get("facing") in NAME_TO_DIR:
                bx, by = ball["position"]
                pending.add((bx, by, ball["facing"] in ("left", "right")))
        stack = list(pending)
        pending.clear()
        while stack:
            x, y, horizontal = point = stack.pop()
            if not (0 <= x < W and 0 <= y < H) or point in self._ball_axis_seen:
                continue
            if g[y, x] == CELL_VOID:
                pending.add(point)
                continue
            if g[y, x] != CELL_FLOOR:
                continue
            self._ball_axis_seen.add(point)
            self._confirmed_ball_floor.add((x, y))
            self._untested_pen[y, x] = 0.0
            if self._world_pen[y, x] <= 0.36:
                self._world_pen[y, x] = 0.0
            dx, dy = (1, 0) if horizontal else (0, 1)
            stack.extend(((x-dx,y-dy,horizontal), (x+dx,y+dy,horizontal)))
        # A fatal move with reason "trap" can also be a ball strike.
        for pos in self._confirmed_ball_floor.intersection(self.mem.traps):
            if self.mem.traps[pos][0] == "hatch":
                del self.mem.traps[pos]

    def _is_in_own_spawn(self, mx: int, my: int, turn: int) -> bool:
        if (mx, my) in self.mem.outside_spawn_positions:
            return False
        cur_sp = getattr(self.mem, "current_spawn_zone", set())
        if (mx, my) in cur_sp or (mx, my) in self.mem.spawn_cells:
            return True
        if 0 <= mx < self._W and 0 <= my < self._H and self._world_grid[my, mx] == CELL_SPAWN:
            return True
        if (turn - self._wave_start_turn) <= 18 and cur_sp:
            return any(abs(mx - sx) + abs(my - sy) <= 3 for sx, sy in cur_sp)
        return False

    # ------------------------------------------------------------------ persistent Ball-6 tracker
    def _update_balls(self, obs: dict, turn: int) -> None:
        g = self._world_grid
        W, H = self._W, self._H
        mem_turns = int(self._p("ball_memory_turns"))

        # Advance previously tracked unseen balls by BALL_SPEED steps
        advanced: Dict[Tuple[int, int], Tuple[int, int, int, int, bool]] = {}
        for _, (bx, by, fd, seen_t, act) in self._tracked_balls.items():
            if turn - seen_t >= mem_turns:
                continue
            x, y, d = bx, by, fd
            for _ in range(BALL_SPEED):
                dx, dy = self.mem.dir_vec(d)
                nx, ny = x + dx, y + dy
                if not (0 <= nx < W and 0 <= ny < H) or g[ny, nx] == CELL_WALL:
                    d = OPPOSITE_DIR[d]
                    dx, dy = self.mem.dir_vec(d)
                    nx, ny = x + dx, y + dy
                    if not (0 <= nx < W and 0 <= ny < H) or g[ny, nx] == CELL_WALL:
                        break
                x, y = nx, ny
            advanced[(x, y)] = (x, y, d, seen_t, act)

        # Overlay freshly observed balls (exact ground truth)
        for tr in obs.get("traps") or []:
            if tr.get("type") == "ball":
                bx, by = int(tr["position"][0]), int(tr["position"][1])
                fd = NAME_TO_DIR.get(tr.get("facing", "up"), 0)
                act = bool(tr.get("active", True))
                # Remove any stale predicted ball near this sighting
                for k in list(advanced.keys()):
                    if abs(k[0] - bx) + abs(k[1] - by) <= 4:
                        del advanced[k]
                advanced[(bx, by)] = (bx, by, fd, turn, act)

        self._tracked_balls = advanced
        danger: Set[Tuple[int, int]] = set()
        for (bx, by, fd, seen_t, act) in advanced.values():
            if not act:
                continue
            x, y, d = bx, by, fd
            danger.add((x, y))
            for step_i in range(BALL_SPEED + 1):
                dx, dy = self.mem.dir_vec(d)
                nx, ny = x + dx, y + dy
                if not (0 <= nx < W and 0 <= ny < H) or g[ny, nx] == CELL_WALL:
                    d = OPPOSITE_DIR[d]
                    dx, dy = self.mem.dir_vec(d)
                    nx, ny = x + dx, y + dy
                    if not (0 <= nx < W and 0 <= ny < H) or g[ny, nx] == CELL_WALL:
                        break
                x, y = nx, ny
                danger.add((x, y))
                # If stepping into unknown cell, also guard reverse bounce 2 steps just in case!
                if step_i == 0 and g[y, x] == CELL_VOID:
                    rdx, rdy = self.mem.dir_vec(OPPOSITE_DIR[d])
                    for k_b in (1, 2):
                        rx, ry = bx + rdx * k_b, by + rdy * k_b
                        if 0 <= rx < W and 0 <= ry < H and g[ry, rx] != CELL_WALL:
                            danger.add((rx, ry))

        self._ball_danger = danger
        self.mem.ball_danger_cells.update(danger)
        lane_exp = turn + int(self._p("ball_lane_memory_turns"))
        for cell in danger:
            if lane_exp > self._ball_lane_memory.get(cell, 0):
                self._ball_lane_memory[cell] = lane_exp

    def _record_deaths_and_ball_hits(self, obs: dict, cur_ids: Set[str], turn: int) -> None:
        """Ban dead-mouse / trap-hit cells across waves and extend ball-lane caution memory."""
        for k in [k for k, exp_t in self._death_zones.items() if turn >= exp_t]:
            del self._death_zones[k]
        for k in [k for k, exp_t in self._ball_lane_memory.items() if turn >= exp_t]:
            del self._ball_lane_memory[k]

        dz_exp = turn + int(self._p("death_zone_turns"))
        dz_set_via_moves: Set[str] = set()
        for mv in obs.get("moves") or []:
            mid = mv.get("mouseId")
            reason = mv.get("reason") or ""
            if (mv.get("alive") is False or reason in ("dead", "trap", "ball", "enemy")) and reason != "recalled":
                pos = mv.get("position")
                if pos and len(pos) >= 2:
                    px, py = int(pos[0]), int(pos[1])
                    self._death_zones[(px, py)] = max(self._death_zones.get((px, py), 0), dz_exp)
                    if mid:
                        dz_set_via_moves.add(str(mid))
                    if reason == "ball":
                        self._ball_lane_memory[(px, py)] = max(self._ball_lane_memory.get((px, py), 0), turn + 22)

        for prev_id, prev_pos in list(self._prev_mouse_pos.items()):
            if prev_id not in cur_ids and prev_id not in dz_set_via_moves:
                mv = next((x for x in (obs.get("moves") or []) if x.get("mouseId") == prev_id), None)
                if mv is None:
                    self._death_zones[prev_pos] = max(self._death_zones.get(prev_pos, 0), dz_exp)

        for te in obs.get("trapEvents") or []:
            kind = te.get("type")
            pos = te.get("position")
            if pos and len(pos) >= 2 and kind in ("ball", "hatch"):
                px, py = int(pos[0]), int(pos[1])
                self._death_zones[(px, py)] = max(self._death_zones.get((px, py), 0), turn + 35)
                if kind == "ball":
                    self._ball_lane_memory[(px, py)] = max(self._ball_lane_memory.get((px, py), 0), turn + 22)

        self._prev_mouse_pos = {
            m["id"]: (int(m["position"][0]), int(m["position"][1]))
            for m in (obs.get("mice") or [])
        }

    def _is_death_zone(self, x: int, y: int, turn: int) -> bool:
        rad = int(self._p("death_zone_radius"))
        for (dx, dy), exp_t in self._death_zones.items():
            if turn < exp_t and abs(x - dx) + abs(y - dy) <= rad:
                return True
        return False

    def _find_center_search_target(
        self,
        mx: int,
        my: int,
        cx: int,
        cy: int,
        radius: float,
        claimed_search: Set[Tuple[int, int]],
    ) -> Tuple[int, int]:
        """Search unseen CELL_VOID cells strictly from closest to (cx, cy) outward (r=1,2,3...)!"""
        g = self._world_grid
        W, H = self._W, self._H
        for rad in (1, 2, 3, 5, 8, 12, 18, 26, 36):
            best: Optional[Tuple[int, Tuple[int, int]]] = None
            for dy in range(-rad, rad + 1):
                for dx in range(-rad, rad + 1):
                    if max(abs(dx), abs(dy)) != rad:
                        continue
                    tx, ty = cx + dx, cy + dy
                    if not (0 <= tx < W and 0 <= ty < H):
                        continue
                    if (tx, ty) in claimed_search:
                        continue
                    if g[ty, tx] == CELL_VOID:
                        d = abs(tx - mx) + abs(ty - my)
                        if best is None or d < best[0]:
                            best = (d, (tx, ty))
            if best is not None:
                claimed_search.add(best[1])
                return best[1]
        return (cx, cy)

    # ------------------------------------------------------------------ penalty layer
    def _set_pen(self, x: int, y: int, val: float) -> None:
        if 0 <= x < self._W and 0 <= y < self._H:
            if val > self._world_pen[y, x]:
                if self._world_pen[y, x] <= self._untested_pen[y, x]:
                    self._dirty_pen.append((x, y))
                self._world_pen[y, x] = val

    def _rebuild_base_penalties(self, turn: int) -> None:
        pen = self._world_pen
        upen = self._untested_pen
        for x, y in self._dirty_pen:
            pen[y, x] = upen[y, x]
        self._dirty_pen.clear()

        for (tx, ty), (kind, active_from) in self.mem.traps.items():
            if turn >= active_from - 1:
                self._set_pen(tx, ty, 180.0 if kind == "hatch" else 45.0)

        for (bx, by) in self._ball_danger:
            self._set_pen(bx, by, 1e6)

        for (bx, by), exp_t in self._ball_lane_memory.items():
            if turn < exp_t and (bx, by) not in self._ball_danger:
                self._set_pen(bx, by, 1.2)

        for (bx, by) in self.mem.temp_blocked:
            self._set_pen(bx, by, 35.0)

    # ------------------------------------------------------------------ center & radius
    def _get_center_radius(self) -> Tuple[int, int, float]:
        if self.mem.exit_cells:
            ex = sum(p[0] for p in self.mem.exit_cells) // len(self.mem.exit_cells)
            ey = sum(p[1] for p in self.mem.exit_cells) // len(self.mem.exit_cells)
            return ex, ey, max(40.0, self.mem.radius_est)
        if self.mem.center_est is not None:
            return int(self.mem.center_est[0]), int(self.mem.center_est[1]), max(40.0, self.mem.radius_est)
        return self._W // 2, self._H // 2, max(40.0, min(self._W, self._H) / 2.0)

    # ------------------------------------------------------------------ local BFS for dash / loot / escape
    def _local_bfs_path(
        self,
        start: Tuple[int, int],
        target: Tuple[int, int],
        max_steps: int,
        allow_own_spawn: bool = False,
        avoid_danger: bool = True,
        avoid_hatches: bool = True,
        allow_unknown: bool = False,
        avoid_teleports: bool = False,
    ) -> Optional[List[Tuple[int, int]]]:
        sx, sy = start
        tx, ty = target
        if sx == tx and sy == ty:
            return []
        if abs(tx - sx) + abs(ty - sy) > max_steps:
            return None
        g = self._world_grid
        W, H = self._W, self._H
        turn = self.mem.turn_no
        traps = self.mem.traps
        danger = self._ball_danger

        q = deque([(sx, sy, 0)])
        par: Dict[Tuple[int, int], Tuple[int, int]] = {(sx, sy): (-1, -1)}

        while q:
            x, y, d = q.popleft()
            if d >= max_steps:
                continue
            nd = d + 1
            for dx, dy in DIR_VEC:
                nx, ny = x + dx, y + dy
                if not (0 <= nx < W and 0 <= ny < H):
                    continue
                if (nx, ny) in par:
                    continue
                c = g[ny, nx]
                if c == CELL_WALL:
                    continue
                if c == CELL_VOID and not allow_unknown:
                    continue
                if c == CELL_SPAWN:
                    if not allow_own_spawn or abs(nx - sx) + abs(ny - sy) > 8:
                        continue
                if (nx, ny) != (tx, ty):
                    if avoid_danger and (nx, ny) in danger:
                        continue
                    if (avoid_hatches or avoid_teleports) and (nx, ny) in traps:
                        tk, af = traps[(nx, ny)]
                        if turn >= af - 1:
                            if (avoid_hatches and tk == "hatch") or (avoid_teleports and tk == "teleport"):
                                continue
                par[(nx, ny)] = (x, y)
                if (nx, ny) == (tx, ty):
                    path = []
                    cur = (tx, ty)
                    while cur != (sx, sy):
                        path.append(cur)
                        cur = par[cur]
                    path.reverse()
                    return path
                q.append((nx, ny, nd))
        return None

    def _find_dash_path(
        self,
        m: dict,
        enemy: dict,
        allow_boost: bool = False,
    ) -> Optional[Tuple[List[Tuple[int, int]], bool, int]]:
        """Return (full_dash_path_incl_enemy, used_boost, raw_dmg) if legal & ball-safe."""
        if int(m.get("dashCooldown", 0)) > 0:
            return None
        if int(enemy.get("immunityTurns", 0)) > 0:
            return None
        mid = m["id"]
        if mid not in (enemy.get("seenBy") or []):
            return None

        mx, my = int(m["position"][0]), int(m["position"][1])
        ex, ey = int(enemy["position"][0]), int(enemy["position"][1])
        mf = NAME_TO_DIR.get(m.get("facing", "up"), 0)
        ef = NAME_TO_DIR.get(enemy.get("facing", "up"), 0)
        fdx, fdy = self.mem.dir_vec(mf)

        stop_x, stop_y = ex - fdx, ey - fdy
        if not (0 <= stop_x < self._W and 0 <= stop_y < self._H):
            return None
        if self._world_grid[stop_y, stop_x] in (CELL_WALL, CELL_VOID):
            return None
        if (stop_x, stop_y) in self._ball_danger:
            return None
        if (stop_x, stop_y) in self.mem.traps:
            tk, af = self.mem.traps[(stop_x, stop_y)]
            if tk in ("hatch", "teleport") and self.mem.turn_no >= af - 1:
                return None

        cheese = int(m.get("pocket", {}).get("cheese", 0))
        base_r = mouse_dash_range(m)
        max_r = base_r + (DASH_BOOST_BONUS if (allow_boost and cheese >= DASH_BOOST_COST) else 0)

        manh = abs(stop_x - mx) + abs(stop_y - my)
        if manh > max_r:
            return None

        in_spawn = self._is_in_own_spawn(mx, my, self.mem.turn_no)
        approach = self._local_bfs_path(
            (mx, my), (stop_x, stop_y), max_r,
            allow_own_spawn=in_spawn, avoid_danger=True, avoid_hatches=True, allow_unknown=False,
            avoid_teleports=True,
        )
        if approach is None:
            return None
        used_boost = len(approach) > base_r
        if used_boost and (not allow_boost or cheese < DASH_BOOST_COST):
            return None
        raw_dmg = _dash_dmg(mf, ef)
        return approach + [(ex, ey)], used_boost, raw_dmg

    def _emergency_ball_escape(
        self,
        start: Tuple[int, int],
        speed: int,
        allow_own_spawn: bool,
        reserved_ends: Set[Tuple[int, int]],
    ) -> Optional[List[Tuple[int, int]]]:
        """Escape immediately off a rolling ball's incoming sweep."""
        sx, sy = start
        g = self._world_grid
        W, H = self._W, self._H
        danger = self._ball_danger
        q = deque([(sx, sy, 0)])
        par: Dict[Tuple[int, int], Tuple[int, int]] = {(sx, sy): (-1, -1)}

        best: Optional[List[Tuple[int, int]]] = None
        while q:
            x, y, d = q.popleft()
            if d > 0 and (x, y) not in danger and (x, y) not in reserved_ends:
                path = []
                cur = (x, y)
                while cur != (sx, sy):
                    path.append(cur)
                    cur = par[cur]
                path.reverse()
                best = path
                break
            if d >= speed:
                continue
            for dx, dy in DIR_VEC:
                nx, ny = x + dx, y + dy
                if not (0 <= nx < W and 0 <= ny < H) or (nx, ny) in par:
                    continue
                c = g[ny, nx]
                if c == CELL_WALL:
                    continue
                if c == CELL_SPAWN and (not allow_own_spawn or abs(nx - sx) + abs(ny - sy) > 8):
                    continue
                par[(nx, ny)] = (x, y)
                q.append((nx, ny, d + 1))
        return best

    # ------------------------------------------------------------------ safe step execution
    def _step_from_path(
        self,
        start: Tuple[int, int],
        full_path: List[Tuple[int, int]],
        speed: int,
        allow_own_spawn: bool,
        reserved_ends: Set[Tuple[int, int]],
        carrier_threat_cells: Optional[Set[Tuple[int, int]]] = None,
        prefer_facing_vec: Optional[Tuple[int, int]] = None,
    ) -> List[Tuple[int, int]]:
        sx, sy = start
        danger = self._ball_danger
        g = self._world_grid
        W, H = self._W, self._H

        # 1. If currently standing on a ball's incoming sweep -> escape IMMEDIATELY!
        if start in danger:
            esc = self._emergency_ball_escape(start, speed, allow_own_spawn, reserved_ends)
            if esc:
                return esc

        if not full_path:
            return []

        step_path = list(full_path[:speed])

        # 2. Strict zero-crossing truncation against active rolling balls
        for i, cell in enumerate(step_path):
            if cell in danger:
                step_path = step_path[:i]
                break

        # 2b. Exact evacuation stop: finishing the turn ON CELL_EXIT evacuates; crossing over it does NOT!
        for i, (ex_i, ey_i) in enumerate(step_path):
            if 0 <= ex_i < W and 0 <= ey_i < H and g[ey_i, ex_i] == CELL_EXIT and (ex_i, ey_i) not in reserved_ends:
                return step_path[: i + 1]

        # 3. For carriers, try not to END inside an enemy dash threat zone if avoidable
        if carrier_threat_cells and step_path and step_path[-1] in carrier_threat_cells:
            safe_i = -1
            for i in range(len(step_path) - 1, -1, -1):
                if step_path[i] not in carrier_threat_cells and step_path[i] not in reserved_ends:
                    safe_i = i
                    break
            if safe_i >= 0:
                step_path = step_path[: safe_i + 1]

        # 4. Avoid colliding with higher-priority ally end cell
        while step_path and step_path[-1] in reserved_ends:
            step_path.pop()

        if not step_path:
            # If waiting right outside a ball lane, waiting is GOOD unless our cell is reserved
            if full_path and full_path[0] in danger and start not in reserved_ends:
                return []
            # Try safe adjacent sidestep
            for dx, dy in DIR_VEC:
                nx, ny = sx + dx, sy + dy
                if not (0 <= nx < W and 0 <= ny < H):
                    continue
                c = g[ny, nx]
                if c == CELL_WALL or (c == CELL_SPAWN and not allow_own_spawn):
                    continue
                if (nx, ny) not in danger and (nx, ny) not in reserved_ends:
                    return [(nx, ny)]
            return []

        # 5. Free facing pivot with spare steps (e.g., face nearby enemy or inward)
        if prefer_facing_vec is not None and len(step_path) + 2 <= speed:
            ex, ey = step_path[-1]
            prev = step_path[-2] if len(step_path) >= 2 else start
            if (ex - prev[0], ey - prev[1]) != prefer_facing_vec:
                bx, by = ex - prefer_facing_vec[0], ey - prefer_facing_vec[1]
                if (
                    0 <= bx < W
                    and 0 <= by < H
                    and g[by, bx] in (CELL_FLOOR, CELL_EXIT)
                    and (bx, by) not in danger
                ):
                    step_path = step_path + [(bx, by), (ex, ey)]

        return step_path

    # ------------------------------------------------------------------ Freespace A* with smart cache
    def _plan_freespace(
        self,
        mid: str,
        start: Tuple[int, int],
        target: Tuple[int, int],
        allow_own_spawn: bool,
        center: Tuple[float, float],
        radius: float,
        hp_low_no_cap: bool,
        soft_outer_r: float = 0.0,
        unknown_cost_override: float = 0.0,
    ) -> List[Tuple[int, int]]:
        g = self._world_grid
        pen = self._world_pen
        W, H = self._W, self._H

        # Check cache validity (re-use if next 12 cells are unobstructed & no ball/trap appeared)
        cached = self._path_cache.get(mid)
        if cached is not None:
            c_tgt, c_path = cached
            if c_tgt == target and c_path:
                # Advance pointer if mouse moved along cached path
                idx = -1
                for k in range(min(10, len(c_path))):
                    if c_path[k] == start:
                        idx = k
                        break
                if idx >= 0:
                    rem = c_path[idx + 1:]
                elif abs(c_path[0][0] - start[0]) + abs(c_path[0][1] - start[1]) == 1:
                    rem = c_path
                else:
                    rem = []

                if rem:
                    valid = True
                    for px, py in rem[:12]:
                        if not (0 <= px < W and 0 <= py < H):
                            valid = False
                            break
                        cell = g[py, px]
                        if cell == CELL_WALL or (cell == CELL_SPAWN and not allow_own_spawn):
                            valid = False
                            break
                        if pen[py, px] >= 15.0:
                            valid = False
                            break
                    if valid:
                        self._path_cache[mid] = (target, rem)
                        return rem

        # Temporarily make known active hatches hard-blocked if mouse has hp <= 50 and no cap!
        extra_restores = []
        if hp_low_no_cap:
            for (tx, ty), (kind, af) in self.mem.traps.items():
                if kind == "hatch" and self.mem.turn_no >= af - 1 and 0 <= tx < W and 0 <= ty < H:
                    extra_restores.append((tx, ty, float(pen[ty, tx])))
                    pen[ty, tx] = 1e6

        uk_cost = unknown_cost_override if unknown_cost_override > 0.0 else float(self._p("unknown_cost"))
        path, _ = self._astar.plan(
            g, pen, start, target,
            allow_own_spawn=allow_own_spawn,
            unknown_cost=uk_cost,
            h_weight=float(self._p("h_weight")),
            max_expansions=int(self._p("max_expansions")),
            center=center,
            radius=radius,
            soft_outer_r=0.0,
        )

        for tx, ty, old_v in extra_restores:
            pen[ty, tx] = old_v

        if path:
            self._path_cache[mid] = (target, path)
        else:
            self._path_cache.pop(mid, None)
        return path

    # ------------------------------------------------------------------ main turn loop
    def act(self, obs: dict) -> dict:
        self.mem.update(obs)
        self._ensure_world_grid(obs)

        round_id = obs.get("roundId", "")
        turn = int(obs.get("turnNo", 0))
        mice = obs.get("mice") or []

        # Track wave evacuations & resets
        if not mice:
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
            self._last_progress_turn.clear()
            self._force_center_until.clear()
            self._loot_blacklist.clear()
        else:
            # Server/sim does NOT emit reason="evacuated" — an evacuated mouse disappears from
            # obs["mice"] while its moves[] entry has alive=True (not dead/recalled)!
            mv_by_id = {mv.get("mouseId"): mv for mv in (obs.get("moves") or [])}
            for gone_id in (self._prev_mice_ids - cur_ids):
                mv = mv_by_id.get(gone_id)
                if mv is not None and mv.get("alive") is True and mv.get("reason") not in ("dead", "recalled"):
                    self._evac_this_wave += 1
        self._prev_alive_count = len(mice)
        self._prev_mice_ids = cur_ids
        self._record_deaths_and_ball_hits(obs, cur_ids, turn)

        # Record any bag a mouse is currently standing on (if it remains in mem.bags, this mouse
        # already took everything it can carry — NEVER ping-pong back to it!)
        for m in mice:
            mid = m["id"]
            pos = (int(m["position"][0]), int(m["position"][1]))
            if pos in self.mem.bags:
                self._visited_bags.setdefault(mid, set()).add(pos)
                eq = m.get("equipment") or {}
                if int(eq.get("belt", 0)) == 0:
                    self._bag_depleted_eq.add(pos)
        # Drop depleted markers if the bag vanished
        if self._bag_depleted_eq:
            self._bag_depleted_eq &= set(self.mem.bags.keys())

        self._update_balls(obs, turn)
        self._rebuild_base_penalties(turn)

        cx, cy, radius = self._get_center_radius()
        turns_left = max(1, self.mem.max_turns - turn)

        # Track loop/oscillation & inward progress per mouse
        no_prog_lim = int(self._p("no_progress_reset_turns"))
        for m in mice:
            mid = m["id"]
            mx, my = int(m["position"][0]), int(m["position"][1])
            dq = self._recent_pos.setdefault(mid, deque(maxlen=16))
            dq.append((mx, my))
            r_now = math.hypot(mx - cx, my - cy)
            prev_best = self._best_r.get(mid, 1e9)
            if r_now < prev_best - 2.0:
                self._best_r[mid] = r_now
                self._last_progress_turn[mid] = turn
            elif mid not in self._last_progress_turn:
                self._last_progress_turn[mid] = turn

            # Detect ping-pong oscillation or zero inward progress -> force pure Freespace A* to center!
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
                # Also recall if 1 mouse is left very far behind (> 250) after 3+ evacuations even with 2-3 coins,
                # because a fresh 5-mouse wave yields ~350+ pts vs ~45 pts from waiting 150 turns!
                if self._evac_this_wave >= 3 and len(mice) == 1 and min_r >= 240.0 and total_coins <= 3 and turns_left >= 250:
                    return {"roundId": round_id, "turnNo": turn, "recall": True, "mice": []}

        # Precompute enemy dash threat map for carrier safety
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

            # Never stand still to heal on a ball's path or active hatch!
            on_ball = (mx, my) in self._ball_danger
            on_hatch = (mx, my) in self.mem.traps and self.mem.traps[(mx, my)][0] == "hatch" and turn >= self.mem.traps[(mx, my)][1]
            if hp <= heal_thr and cheese >= 1 and not on_ball and not on_hatch:
                qty = 2 if (hp <= 45 and cheese >= 2) else 1
                cmds_by_id[mid] = {"id": mid, "heal": qty}
                reserved_ends.add((mx, my))
                decided.add(mid)

        # ---------- 3. OPPORTUNISTIC EN-ROUTE FOCUS-FIRE & BACKSTAB COMBAT ----------
        enemies = list(self.mem.enemies.values())
        if bool(self._p("enable_combat")) and enemies:
            carrier_prot = int(self._p("carrier_coin_protect"))
            min_hp_fight = int(self._p("combat_min_hp"))
            allow_boost = bool(self._p("allow_boost_kill"))
            combat_detour = float(self._p("combat_detour"))

            # Collect legal dash options per enemy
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
                    detour = d_me + (r_e - r_m)
                    if detour > combat_detour + 6.0 and d_me > 10:
                        continue
                    res = self._find_dash_path(m, em, allow_boost=allow_boost)
                    if res is not None:
                        opts.append((m, res[0], res[1], res[2]))
                if opts:
                    enemy_options[eid] = opts

            # Score enemy kill / backstab opportunities (prioritize guaranteed kills & loot-bearing enemies!)
            scored_enemies = []
            for eid, opts in enemy_options.items():
                em = self.mem.enemies[eid]
                e_hp = int(em.get("hp", 100))
                e_arm = int(em.get("equipment", {}).get("armor", 0)) > 0
                e_cd = int(em.get("dashCooldown", 0))
                e_coins = int(em.get("pocket", {}).get("coins", 0))
                e_eq = sum(1 for k in ("boots", "belt", "armor", "cap") if int(em.get("equipment", {}).get(k, 0)) > 0)

                # Separate safe-for-carrier vs escort attackers
                escort_opts = [
                    o for o in opts
                    if int(o[0].get("pocket", {}).get("coins", 0)) < carrier_prot
                    and int(o[0].get("hp", 100)) >= min_hp_fight
                ]
                # Check if lethal focus-fire is possible!
                escort_opts.sort(key=lambda o: (-o[3], len(o[1])))
                # Also check 100% free lethal strike by carrier if enemy is defenseless
                all_opts_sorted = sorted(opts, key=lambda o: (-o[3], len(o[1])))

                chosen_group = []
                tot_dmg = 0
                arm_left = 1 if e_arm else 0
                used_stops: Set[Tuple[int, int]] = set()
                for o in escort_opts:
                    stop_c = o[1][-2] if len(o[1]) >= 2 else (int(o[0]["position"][0]), int(o[0]["position"][1]))
                    if stop_c in reserved_ends or stop_c in used_stops:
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
                # Free solo kill even for carrier if zero counter-risk
                if not is_kill and all_opts_sorted:
                    o0 = all_opts_sorted[0]
                    m0 = o0[0]
                    stop0 = o0[1][-2] if len(o0[1]) >= 2 else (int(m0["position"][0]), int(m0["position"][1]))
                    if (
                        not e_arm
                        and o0[3] >= e_hp
                        and e_cd > 0
                        and stop0 not in reserved_ends
                        and stop0 not in threat_cells
                    ):
                        chosen_group = [o0]
                        is_kill = True

                # High-value solo backstab (50 dmg) by escort against enemy on cooldown!
                is_good_poke = False
                if not is_kill and escort_opts:
                    o0 = escort_opts[0]
                    stop0 = o0[1][-2] if len(o0[1]) >= 2 else (int(o0[0]["position"][0]), int(o0[0]["position"][1]))
                    if (
                        not o0[2]  # don't burn boost cheese for non-kill
                        and o0[3] >= 50
                        and not e_arm
                        and e_cd > 0
                        and stop0 not in reserved_ends
                        and stop0 not in threat_cells
                    ):
                        chosen_group = [o0]
                        is_good_poke = True

                if is_kill or is_good_poke:
                    # Prefer kills with enemy dashCooldown > 0 (no Phase-4 dash-dodge!) and loot
                    dodge_mult = 1.0 if e_cd > 0 else 0.55
                    ev = ((40.0 + e_coins * 10.0 + e_eq * 12.0) if is_kill else 14.0) * dodge_mult
                    scored_enemies.append((ev, eid, is_kill, chosen_group))

            scored_enemies.sort(key=lambda t: -t[0])
            for ev, eid, is_kill, grp in scored_enemies:
                if any(o[0]["id"] in decided for o in grp):
                    continue
                for m, dpath, used_boost, _ in grp:
                    mid = m["id"]
                    stop_c = dpath[-2] if len(dpath) >= 2 else (int(m["position"][0]), int(m["position"][1]))
                    if stop_c in reserved_ends:
                        continue
                    mc: Dict[str, Any] = {
                        "id": mid,
                        "target": eid,
                        "path": [[px, py] for px, py in dpath],
                    }
                    if used_boost:
                        mc["boost"] = True
                    cmds_by_id[mid] = mc
                    reserved_ends.add(stop_c)
                    decided.add(mid)

        # ---------- 4. CORRIDOR DETOUR LOOT + EN-ROUTE INTERCEPT + FREESPACE A* TO CENTER ----------
        # Order mice: carriers closest to center first (highest priority on corridor/endpoints!)
        rem_mice = [m for m in mice if m["id"] not in decided]
        rem_mice.sort(
            key=lambda m: (
                -int(m.get("pocket", {}).get("coins", 0)),
                math.hypot(int(m["position"][0]) - cx, int(m["position"][1]) - cy),
            )
        )

        claimed_loot: Set[Tuple[int, int]] = set()
        claimed_search: Set[Tuple[int, int]] = set()
        ally_path_pen_w = float(self._p("ally_path_penalty"))
        ally_corridor_added: List[Tuple[int, int]] = []

        # Nearest known exit cell if discovered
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

            # Determine Express Delivery mode (or forced anti-stall recovery!)
            force_center = turn < self._force_center_until.get(mid, 0)
            est_turns_to_center = (r_me * 1.75) / max(4.0, float(spd))
            express_mode = (
                force_center
                or coins >= coin_cap
                or (coins >= 4 and r_me < 165.0)
                or (coins >= 1 and turns_left <= est_turns_to_center + 45.0)
            )
            # Always route toward exact known exit cell once discovered,
            # but DO NOT switch to express_mode until pocket is actually full/near-exit/endgame!
            if known_exits:
                target_goal = min(known_exits, key=lambda p: abs(p[0] - mx) + abs(p[1] - my))
                if r_me < 30.0 and (coins >= 2 or turns_left <= 70):
                    express_mode = True
            elif r_me <= 28.0 or (0 <= cx < self._W and 0 <= cy < self._H and self._world_grid[cy, cx] in (CELL_FLOOR, CELL_WALL)):
                target_goal = self._find_center_search_target(mx, my, cx, cy, radius, claimed_search)
            else:
                target_goal = (cx, cy)

            # Evaluate corridor-detour loot targets (skip entirely during forced anti-stall recovery!)
            best_loot: Optional[Tuple[float, Tuple[int, int]]] = None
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
            ) -> None:
                nonlocal best_loot
                if force_center:
                    return
                if (tx, ty) in claimed_loot or (tx, ty) in self._ball_danger:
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
                # Prefer items that advance us inward & are close!
                sc = base_val / max(2.5, d + max(0.0, detour) * 0.7)
                if best_loot is None or sc > best_loot[0]:
                    best_loot = (sc, (tx, ty))

            # Bags: highest ROI (source of belt/boots/cap + coins on live server!)
            bag_need = (coins < coin_cap) or (not has_belt) or (not has_boots) or (not has_cap)
            if hp_low_no_cap and cheese == 0:
                bag_det = 36.0
            else:
                bag_det = float(self._p("bag_detour")) if (bag_need and not express_mode) else (10.0 if (not has_belt and coins >= 5) else 0.0)
            if bag_det > 0.0:
                for (bx, by) in self.mem.bags:
                    if (bx, by) in vis_bags_m:
                        continue
                    if express_mode and not (hp_low_no_cap and cheese == 0) and (bx, by) in self._bag_depleted_eq:
                        continue
                    _consider(bx, by, 72.0 if bag_need else 22.0, bag_det)

            # Coins
            if coins < coin_cap and not express_mode:
                c_det = float(self._p("coin_detour")) if r_me > 130.0 else float(self._p("coin_detour_inner"))
                if coins == 0 and r_me < 140.0 and turns_left > 240:
                    c_det = 38.0  # Don't evacuate empty-handed!
                for (kx, ky), amt in self.mem.coins.items():
                    _consider(kx, ky, 45.0 * min(amt, coin_cap - coins), c_det)

            # Cheese (critical survival shield — highest priority early when cheese == 0!)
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

            # Ground equipment (for sim compatibility)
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

            # En-route opportunistic enemy intercept (escorts only, small deviation!)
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
                    allies_near = sum(
                        1 for al in mice
                        if abs(int(al["position"][0]) - ex) + abs(int(al["position"][1]) - ey) <= 13
                    )
                    if e_hp <= 70 or e_coins >= 2 or allies_near >= 2:
                        # Aim behind enemy's back for a 50-dmg backstab (or flank cell)
                        ef = NAME_TO_DIR.get(em.get("facing", "up"), 0)
                        efx, efy = self.mem.dir_vec(ef)
                        for step_b in (2, 1, 3):
                            bx, by = ex - efx * step_b, ey - efy * step_b
                            if 0 <= bx < self._W and 0 <= by < self._H and self._world_grid[by, bx] == CELL_FLOOR:
                                _consider(bx, by, 65.0 + e_coins * 14.0, c_det, allow_recent=True, allow_death_zone=True, allow_ball_lane=True)
                                break

            chosen_target = target_goal
            full_path: List[Tuple[int, int]] = []

            if best_loot is not None:
                lt = best_loot[1]
                # Try fast local BFS first on known/unknown cells
                p_loot = self._local_bfs_path(
                    (mx, my), lt, max_steps=max_ld + 18,
                    allow_own_spawn=in_spawn, avoid_danger=True,
                    avoid_hatches=True, allow_unknown=True,
                )
                if p_loot:
                    chosen_target = lt
                    full_path = p_loot
                    claimed_loot.add(lt)

            if not full_path:
                soft_outer_r = min(radius - 18.0, self._best_r.get(mid, r_me) + 22.0) if r_me < radius - 22.0 else 0.0
                full_path = self._plan_freespace(
                    mid, (mx, my), target_goal,
                    allow_own_spawn=in_spawn,
                    center=(float(cx), float(cy)),
                    radius=radius,
                    hp_low_no_cap=hp_low_no_cap,
                    soft_outer_r=soft_outer_r,
                )

            # Preferred facing: face nearest threatening enemy if close, else along inward vector
            pref_vec: Optional[Tuple[int, int]] = None
            if enemies:
                near_e = min(enemies, key=lambda e: abs(int(e["position"][0]) - mx) + abs(int(e["position"][1]) - my))
                ned = abs(int(near_e["position"][0]) - mx) + abs(int(near_e["position"][1]) - my)
                if ned <= 12:
                    dx_e = int(near_e["position"][0]) - mx
                    dy_e = int(near_e["position"][1]) - my
                    if abs(dx_e) >= abs(dy_e):
                        pref_vec = (1, 0) if dx_e > 0 else (-1, 0)
                    else:
                        pref_vec = (0, 1) if dy_e > 0 else (0, -1)

            carrier_avoid = threat_cells if coins >= int(self._p("carrier_coin_protect")) else None
            step_path = self._step_from_path(
                (mx, my), full_path, spd,
                allow_own_spawn=in_spawn,
                reserved_ends=reserved_ends,
                carrier_threat_cells=carrier_avoid,
                prefer_facing_vec=pref_vec,
            )

            if step_path:
                cmds_by_id[mid] = {"id": mid, "path": [[px, py] for px, py in step_path]}
                reserved_ends.add(step_path[-1])
                # Softly penalize this ally's corridor so subsequent mice fan out slightly!
                if ally_path_pen_w > 0.0:
                    for px, py in full_path[:20]:
                        if 0 <= px < self._W and 0 <= py < self._H and self._world_pen[py, px] < 10.0:
                            if self._world_pen[py, px] == 0.0:
                                self._dirty_pen.append((px, py))
                            self._world_pen[py, px] += ally_path_pen_w
                            ally_corridor_added.append((px, py))
            elif pref_vec is not None:
                # Standing still (e.g. waiting for ball): pivot facing toward enemy or center!
                for d_idx, dv in enumerate(DIR_VEC):
                    if dv == pref_vec:
                        cmds_by_id[mid] = {"id": mid, "facing": DIR_NAMES[d_idx]}
                        break
                reserved_ends.add((mx, my))
            else:
                reserved_ends.add((mx, my))

        self.mem.last_cmd_paths = {
            mid: [(int(p[0]), int(p[1])) for p in mc["path"]]
            for mid, mc in cmds_by_id.items()
            if mc.get("path")
        }
        return {
            "roundId": round_id,
            "turnNo": turn,
            "mice": list(cmds_by_id.values()),
        }
