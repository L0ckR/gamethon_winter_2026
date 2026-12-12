"""Persistent world memory for DatsEscape agents (works identically on sim & live API)."""
from __future__ import annotations
import math
from typing import Dict, List, Optional, Set, Tuple
import numpy as np

from sim.constants import (
    BALL_SPEED,
    CELL_EXIT,
    CELL_FLOOR,
    CELL_SPAWN,
    CELL_VOID,
    CELL_WALL,
    DASH_BOOST_BONUS,
    DIR_VEC,
    LOSS_PENALTY_RATE,
    NAME_TO_DIR,
    SCORE_EVAC_COIN,
    SCORE_EVAC_MOUSE,
    trap_rearm_turns,
    mouse_speed,
    mouse_dash_range,
)
from sim.pathfinder import bfs_distance_field, predict_ball_cells


class WorldMemory:
    """Maintains persistent map, loot cache, trap timers, rolling balls, enemy tracker & danger map."""

    def __init__(self) -> None:
        self.round_id: Optional[str] = None
        self.turn_no: int = -1
        self.max_turns: int = 900

        # Dynamic bounding box for arbitrary coordinate spaces (e.g. [702, 819] on server)
        self.ox: int = 0
        self.oy: int = 0
        self.W: int = 0
        self.H: int = 0
        # 0 = unknown, 1 = wall, 2 = floor, 3 = spawn, 4 = exit
        self.grid: np.ndarray = np.zeros((0, 0), dtype=np.uint8)
        self.seen_turn: np.ndarray = np.full((0, 0), -1, dtype=np.int32)

        # Known entities
        self.coins: Dict[Tuple[int, int], int] = {}
        self.cheese: Dict[Tuple[int, int], int] = {}
        self.boots: Set[Tuple[int, int]] = set()
        self.belts: Set[Tuple[int, int]] = set()
        self.armors: Set[Tuple[int, int]] = set()
        self.caps: Set[Tuple[int, int]] = set()
        self.bags: Dict[Tuple[int, int], dict] = {}
        self.bag_sites: Set[Tuple[int, int]] = set()
        self.checked_bag_sites: Set[Tuple[int, int]] = set()
        self.bag_boot_stock: Dict[Tuple[int, int], int] = {}
        self.bag_cap_stock: Dict[Tuple[int, int], int] = {}
        self.bag_cheese_stock: Dict[Tuple[int, int], int] = {}

        # Stationary traps: (x, y) -> (kind, active_from_turn)
        self.traps: Dict[Tuple[int, int], Tuple[str, int]] = {}
        # Rolling balls: list of (x, y, dir_idx, active, last_seen_turn)
        self.balls: List[Tuple[int, int, int, bool, int]] = []
        self.ball_danger_cells: Set[Tuple[int, int]] = set()
        self.ball_impacts: Dict[Tuple[int, int], int] = {}
        self.recent_hit_paths: Dict[Tuple[int, int], int] = {}
        self.recent_ball_crossings: Dict[Tuple[int, int], int] = {}

        # Enemy tracking
        self.prev_enemies: Dict[str, dict] = {}
        self.enemies: Dict[str, dict] = {}
        self.recent_enemies: Dict[str, Tuple[dict, int]] = {}  # id -> (dto, turn)

        # Own squad tracking (for live score/loss estimation when _simMeta absent)
        self.prev_mice: Dict[str, dict] = {}
        self.spawn_cells: Set[Tuple[int, int]] = set()
        self.current_spawn_zone: Set[Tuple[int, int]] = set()
        self.exited_spawn: Set[str] = set()
        self.outside_spawn_positions: Set[Tuple[int, int]] = set()
        self.exit_cells: Set[Tuple[int, int]] = set()
        self.server_exit_cells: Set[Tuple[int, int]] = set()
        self.map_size: Optional[Tuple[int, int]] = None
        self.center_est: Optional[Tuple[int, int]] = None
        self.radius_est: float = 45.0

        self.est_score: int = 0
        self.delivered_cargo = False
        self.exp_losses: int = 0
        self.total_losses: int = 0
        self.expeditions: int = 0
        self.expedition_start_turn: int = 0
        self._was_empty: bool = True

        # Cached distance fields
        self.dist_to_exit: Optional[np.ndarray] = None
        self._exit_dist_dirty: bool = True
        self._grid_dirty_count: int = 0

        # Record spawn points for circle-fit center estimation on live server
        self.outer_ring_points: Set[Tuple[int, int]] = set()
        # Track last commanded paths to learn foreign spawn / wall / border / AFK-collision cells
        self.last_cmd_paths: Dict[str, List[Tuple[int, int]]] = {}
        self.forbidden_cells: Set[Tuple[int, int]] = set()  # foreign spawns ONLY
        self.wall_cells: Set[Tuple[int, int]] = set()  # confirmed walls/borders from move truncation
        self.temp_blocked: Dict[Tuple[int, int], int] = {}  # (x,y) -> unblock_turn (AFK enemy collisions)
        self.proven_safe: Set[Tuple[int, int]] = set()  # cells walked over without triggering hatch/teleport
        self.new_proven_safe: List[Tuple[int, int]] = []  # per-turn delta for O(1) penalty updates
        self.mouse_stuck_turns: Dict[str, int] = {}
        self.initial_squad_size: int = 10

        # Auto-detect Y-axis convention on live server: -1 means up=(0,-1), +1 means up=(0,+1)
        self.y_up_sign: int = -1
        self.y_sign_checked: bool = False
        self.last_obs_mice: List[dict] = []

    def dir_vec(self, d_idx: int) -> Tuple[int, int]:
        if d_idx == 0:
            return (0, self.y_up_sign)
        if d_idx == 1:
            return (1, 0)
        if d_idx == 2:
            return (0, -self.y_up_sign)
        return (-1, 0)

    def reset(self, round_id: str) -> None:
        self.__init__()
        self.round_id = round_id

    def _ensure_bounds(self, xs: List[int], ys: List[int]) -> None:
        if not xs:
            return
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        pad = 24

        if self.W == 0:
            self.ox = min_x - pad
            self.oy = min_y - pad
            self.W = (max_x - min_x) + 2 * pad + 1
            self.H = (max_y - min_y) + 2 * pad + 1
            self.grid = np.zeros((self.H, self.W), dtype=np.uint8)
            self.seen_turn = np.full((self.H, self.W), -1, dtype=np.int32)
            self._exit_dist_dirty = True
            return

        new_ox = min(self.ox, min_x - pad)
        new_oy = min(self.oy, min_y - pad)
        new_x1 = max(self.ox + self.W - 1, max_x + pad)
        new_y1 = max(self.oy + self.H - 1, max_y + pad)
        new_W = new_x1 - new_ox + 1
        new_H = new_y1 - new_oy + 1
        if new_ox == self.ox and new_oy == self.oy and new_W == self.W and new_H == self.H:
            return

        new_grid = np.zeros((new_H, new_W), dtype=np.uint8)
        new_seen = np.full((new_H, new_W), -1, dtype=np.int32)
        dx = self.ox - new_ox
        dy = self.oy - new_oy
        new_grid[dy:dy + self.H, dx:dx + self.W] = self.grid
        new_seen[dy:dy + self.H, dx:dx + self.W] = self.seen_turn
        self.ox, self.oy, self.W, self.H = new_ox, new_oy, new_W, new_H
        self.grid = new_grid
        self.seen_turn = new_seen
        # Distances are indexed in local coordinates of the old grid.
        self.dist_to_exit = None
        self._exit_dist_dirty = True

    def in_bounds(self, x: int, y: int) -> bool:
        lx, ly = x - self.ox, y - self.oy
        return 0 <= lx < self.W and 0 <= ly < self.H

    def carrier_return_risk(self, start, use_axis):
        risk = set() if start in self.recent_hit_paths else set(self.recent_hit_paths)
        if use_axis:
            risk.update(self.recent_ball_crossings)
            risk.discard(start)
        return risk

    def get_cell(self, x: int, y: int) -> int:
        lx, ly = x - self.ox, y - self.oy
        if 0 <= lx < self.W and 0 <= ly < self.H:
            return int(self.grid[ly, lx])
        return CELL_VOID

    def update(self, obs: dict) -> None:
        rid = str(obs.get("roundId", ""))
        if rid != self.round_id:
            self.reset(rid)

        turn = int(obs.get("turnNo", 0))
        sequential = turn == self.turn_no + 1
        self.turn_no = turn

        # Sim meta if available (ignored on live server)
        sim_meta = obs.get("_simMeta")
        if sim_meta:
            self.est_score = int(sim_meta.get("score", self.est_score))
            self.exp_losses = int(sim_meta.get("expeditionLosses", self.exp_losses))
            self.total_losses = int(sim_meta.get("losses", self.total_losses))
            self.expeditions = int(sim_meta.get("expeditions", self.expeditions))
            self.max_turns = int(sim_meta.get("maxTurns", self.max_turns))
            c = sim_meta.get("center")
            if c:
                self.center_est = (int(c[0]), int(c[1]))
            if "radius" in sim_meta:
                self.radius_est = float(sim_meta["radius"])
            for ec in sim_meta.get("exitCells", []):
                self.exit_cells.add((int(ec[0]), int(ec[1])))

        size = obs.get("size")
        if size and len(size) == 2 and min(size) > 0:
            dimensions = int(size[0]), int(size[1])
            if dimensions != self.map_size:
                self._exit_dist_dirty = True
            self.map_size = dimensions
            self.center_est = dimensions[0] // 2, dimensions[1] // 2
            self.radius_est = min(dimensions) / 2
        visible_exits = {tuple(p) for p in obs.get("evacuationCells") or []}
        self.server_exit_cells.update(visible_exits)
        if visible_exits - self.exit_cells:
            self.exit_cells.update(visible_exits)
            self._exit_dist_dirty = True

        mice = obs.get("mice") or []
        # A survivor can take the ball's 75 damage even when moves[].reason is empty.
        # Require a fresh HP delta and a visible ball on the same axis as its sweep.
        if sequential and self.prev_mice:
            balls = [tr for tr in (obs.get("traps") or []) if tr.get("type") == "ball"]
            moves_by_id = {mv["mouseId"]: mv for mv in obs.get("moves") or []}
            for m in mice:
                prev = self.prev_mice.get(m["id"])
                if prev is None or prev.get("hp", 100) - m.get("hp", 100) != 75:
                    continue
                x, y = m["position"]
                # The impact may have been mid-path and outside the next view.
                mv = moves_by_id.get(m["id"], {})
                path = self.last_cmd_paths.get(m["id"], ())
                steps = mv.get("steps", 0)
                if (mv.get("action") == "move" and mv.get("reason") != "teleport"
                        and 0 < steps <= len(path) and tuple(path[steps - 1]) == (x, y)):
                    for cell in path[:steps]:
                        self.recent_hit_paths[tuple(cell)] = turn
                        px, py = cell
                        for ball in balls:
                            bx, by = ball["position"]
                            direction = ball.get("facing")
                            if ((direction in ("left", "right") and py == by and abs(px-bx) <= BALL_SPEED)
                                    or (direction in ("up", "down") and px == bx and abs(py-by) <= BALL_SPEED)):
                                self.recent_ball_crossings[(px, py)] = turn
                                break
                for ball in balls:
                    bx, by = ball["position"]
                    horizontal = ball.get("facing") in ("left", "right")
                    if ((horizontal and y == by and abs(x - bx) <= BALL_SPEED) or
                            (not horizontal and x == bx and abs(y - by) <= BALL_SPEED)):
                        self.ball_impacts[(x, y)] = turn
                        break
        self.recent_hit_paths = {p: seen for p, seen in self.recent_hit_paths.items()
                                 if turn - seen < 12}
        self.recent_ball_crossings = {p: seen for p, seen in self.recent_ball_crossings.items()
                                      if turn - seen < 12}
        cells = obs.get("cells") or []
        walls = obs.get("walls") or []

        # Collect coordinates to resize internal grid
        xs = [int(c[0]) for c in cells] + [int(w[0]) for w in walls] + [int(m["position"][0]) for m in mice]
        ys = [int(c[1]) for c in cells] + [int(w[1]) for w in walls] + [int(m["position"][1]) for m in mice]
        xs.extend(x for x, _ in visible_exits)
        ys.extend(y for _, y in visible_exits)
        if self.center_est is not None and self.map_size is None:
            xs.append(self.center_est[0])
            ys.append(self.center_est[1])
        self._ensure_bounds(xs, ys)

        # Track new expedition spawn
        if mice and self._was_empty:
            self._was_empty = False
            self.initial_squad_size = max(len(mice), 5)
            self.expedition_start_turn = turn
            if not sim_meta:
                self.expeditions += 1
                self.exp_losses = 0
            self.current_spawn_zone = set()
            for m in mice:
                mx, my = int(m["position"][0]), int(m["position"][1])
                self.spawn_cells.add((mx, my))
                # P0 Fix #2: mark full 3x3 room as current_spawn_zone AND clear any old foreign forbidden_cells near our new respawn!
                for dy in range(-2, 3):
                    for dx in range(-2, 3):
                        self.current_spawn_zone.add((mx + dx, my + dy))
                for fp in list(self.forbidden_cells):
                    if abs(fp[0] - mx) + abs(fp[1] - my) <= 6:
                        self.forbidden_cells.discard(fp)
                        if self.in_bounds(fp[0], fp[1]) and self.grid[fp[1] - self.oy, fp[0] - self.ox] == CELL_SPAWN:
                            self.grid[fp[1] - self.oy, fp[0] - self.ox] = CELL_FLOOR
                self.grid[my - self.oy, mx - self.ox] = CELL_SPAWN
        elif not mice and not self._was_empty:
            self._was_empty = True
            self.current_spawn_zone = set()
            if not sim_meta and self.exp_losses > 0 and self.est_score > 0:
                pen = math.ceil(self.est_score * LOSS_PENALTY_RATE * self.exp_losses)
                self.est_score = max(0, self.est_score - pen)
                self.exp_losses = 0

        # Track own mice evacuations / deaths when _simMeta absent (P0 Fix #1: NEVER confuse deaths with evacuations!)
        cur_mice_map = {m["id"]: m for m in mice}
        moves = obs.get("moves") or []
        move_by_id = {mv["mouseId"]: mv for mv in moves}
        if not self.delivered_cargo:
            for mid in self.prev_mice.keys() - cur_mice_map.keys():
                mv = move_by_id.get(mid, {})
                if (mv.get("alive") is True and tuple(mv.get("position") or ()) in self.exit_cells
                        and self.prev_mice[mid].get("pocket", {}).get("coins", 0) > 0):
                    self.delivered_cargo = True
                    break
        if not sim_meta and self.prev_mice:
            for mid, pm in self.prev_mice.items():
                if mid not in cur_mice_map:
                    mv = move_by_id.get(mid)
                    reason = (mv.get("reason") or "") if mv else ""
                    is_dead = (
                        mv is None
                        or mv.get("alive") is False
                        or reason in ("dead", "recalled", "trap", "wall", "collision", "spawn", "teleport")
                    )
                    if is_dead:
                        self.exp_losses += 1
                        self.total_losses += 1
                    else:
                        # True evacuation only if mv.alive is True AND near center!
                        pos_e = mv.get("position")
                        near_center = True
                        if pos_e and self.center_est is not None:
                            d_c = math.hypot(int(pos_e[0]) - self.center_est[0], int(pos_e[1]) - self.center_est[1])
                            near_center = d_c <= max(40.0, self.radius_est * 0.35)
                        if near_center and pos_e:
                            c_amt = int(pm.get("pocket", {}).get("coins", 0))
                            self.est_score += SCORE_EVAC_MOUSE + c_amt * SCORE_EVAC_COIN
                            ep = (int(pos_e[0]), int(pos_e[1]))
                            self.exit_cells.add(ep)
                            if self.map_size is None:
                                self.center_est = ep
                            self._exit_dist_dirty = True
                        else:
                            self.exp_losses += 1
                            self.total_losses += 1

        # Expire temporary AFK-collision blocks
        # Immunity starts on exit. A rejected re-entry also proves the mouse is outside.
        self.exited_spawn.intersection_update(cur_mice_map)
        self.exited_spawn.update(m["id"] for m in mice if m.get("immunityTurns", 0) > 0)
        self.exited_spawn.update(mv["mouseId"] for mv in moves
                                 if mv.get("reason") == "spawn" and mv["mouseId"] in cur_mice_map)
        self.outside_spawn_positions = {tuple(cur_mice_map[mid]["position"]) for mid in self.exited_spawn}

        for cp in list(self.temp_blocked.keys()):
            if turn >= self.temp_blocked[cp]:
                del self.temp_blocked[cp]

        self.new_proven_safe.clear()
        damaged_bags = set()
        # Learn foreign spawn / wall / border / repeated collision / proven-safe cells from move results!
        for mv in moves:
            mid = mv.get("mouseId")
            reason = mv.get("reason") or ""
            steps = int(mv.get("steps", 0))
            req_path = self.last_cmd_paths.get(mid)
            if sequential and req_path and mv.get("action") == "move" and 0 < steps <= len(req_path):
                previous = self.prev_mice.get(mid)
                current = cur_mice_map.get(mid)
                crossed = set(map(tuple, req_path[:steps])) & self.bag_sites
                if (crossed and previous and current and mv.get("reason") not in ("trap", "teleport")
                        and tuple(current["position"]) == tuple(req_path[steps-1])
                        and previous["hp"] == current["hp"]
                        and (previous.get("equipment") or {}).get("cap", 0)
                        == (current.get("equipment") or {}).get("cap", 0)):
                    self.checked_bag_sites.update(crossed)
                elif crossed:
                    damaged_bags.update(crossed)
            if req_path and steps > 0:
                safe_end = steps - 1 if reason in ("trap", "teleport") else steps
                for raw_cell in req_path[:min(safe_end, len(req_path))]:
                    cell = (int(raw_cell[0]), int(raw_cell[1]))
                    if cell not in self.traps and cell not in self.proven_safe:
                        self.proven_safe.add(cell)
                        self.new_proven_safe.append(cell)
            if req_path and 0 <= steps < len(req_path):
                bx, by = req_path[steps]
                if reason == "spawn":
                    self.forbidden_cells.add((bx, by))
                    self.outer_ring_points.add((bx, by))
                    if self.in_bounds(bx, by):
                        self.grid[by - self.oy, bx - self.ox] = CELL_SPAWN
                        self._exit_dist_dirty = True
                    # Growth Point #2: mark adjacent outer pocket cells behind the doorway as forbidden too
                    if self.center_est is not None:
                        cx_e, cy_e = self.center_est
                        d_cur = (bx - cx_e) ** 2 + (by - cy_e) ** 2
                        for ox, oy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                            nx, ny = bx + ox, by + oy
                            if (nx - cx_e) ** 2 + (ny - cy_e) ** 2 > d_cur:
                                if self.in_bounds(nx, ny) and self.grid[ny - self.oy, nx - self.ox] == CELL_FLOOR:
                                    # Only mark if not occupied by our own mouse
                                    if all((int(m["position"][0]), int(m["position"][1])) != (nx, ny) for m in mice):
                                        self.forbidden_cells.add((nx, ny))
                                        self.grid[ny - self.oy, nx - self.ox] = CELL_SPAWN
                elif reason in ("wall", "border"):
                    self.wall_cells.add((bx, by))
                    self.proven_safe.discard((bx, by))
                    if self.in_bounds(bx, by):
                        self.grid[by - self.oy, bx - self.ox] = CELL_WALL
                        self._exit_dist_dirty = True
                elif reason == "collision" and steps == 0:
                    # Blocked immediately (e.g. AFK enemy right behind us in fog): avoid for 6 turns!
                    self.temp_blocked[(bx, by)] = turn + 6
            # P0 Fix #3: Server reports hatches & teleports via moves[].reason, NOT trapEvents[]!
            # For teleport, mv["position"] is the LANDING cell; the actual teleport cell is req_path[steps - 1]!
            if reason == "teleport":
                if req_path and 1 <= steps <= len(req_path):
                    rc = req_path[steps - 1]
                    tp = (int(rc[0]), int(rc[1]))
                    self.traps[tp] = ("teleport", (turn - 1) + trap_rearm_turns("teleport"))
                    self.proven_safe.discard(tp)
            elif reason == "trap" and mv.get("position"):
                tp = (int(mv["position"][0]), int(mv["position"][1]))
                self.traps[tp] = ("hatch", (turn - 1) + trap_rearm_turns("hatch"))
                self.proven_safe.discard(tp)

        self.checked_bag_sites.difference_update(damaged_bags)
        # Also mark current standing cells of surviving mice (unless standing on a known trap) as proven_safe
        for m in mice:
            mp = (int(m["position"][0]), int(m["position"][1]))
            if mp not in self.traps and mp not in self.proven_safe:
                self.proven_safe.add(mp)
                self.new_proven_safe.append(mp)

        # Track stuck mice (same position as previous turn)
        for m in mice:
            mid = m["id"]
            pos = (int(m["position"][0]), int(m["position"][1]))
            pm = self.prev_mice.get(mid)
            if pm and (int(pm["position"][0]), int(pm["position"][1])) == pos:
                self.mouse_stuck_turns[mid] = self.mouse_stuck_turns.get(mid, 0) + 1
            else:
                self.mouse_stuck_turns[mid] = 0

        # Auto-calibrate Y-axis sign on first vertical movement on live server
        if not self.y_sign_checked and self.prev_mice:
            for m in mice:
                mid = m["id"]
                if mid in self.prev_mice:
                    oy = int(self.prev_mice[mid]["position"][1])
                    ny = int(m["position"][1])
                    if ny != oy:
                        f_str = m.get("facing", "")
                        if (ny > oy and f_str == "up") or (ny < oy and f_str == "down"):
                            self.y_up_sign = 1
                            self.y_sign_checked = True
                            break
                        elif (ny < oy and f_str == "up") or (ny > oy and f_str == "down"):
                            self.y_up_sign = -1
                            self.y_sign_checked = True
                            break

        self.prev_mice = cur_mice_map
        self.last_obs_mice = mice

        # Update grid from visible cells & walls
        vis_set: Set[Tuple[int, int]] = set()
        new_cells = 0
        for cx, cy in cells:
            x, y = int(cx), int(cy)
            vis_set.add((x, y))
            lx, ly = x - self.ox, y - self.oy
            if (x, y) in self.forbidden_cells:
                self.seen_turn[ly, lx] = turn
                continue
            old = self.grid[ly, lx]
            if old == CELL_VOID:
                self.grid[ly, lx] = CELL_FLOOR
                new_cells += 1
            elif old == CELL_WALL:
                self.grid[ly, lx] = CELL_FLOOR
                new_cells += 1
            self.seen_turn[ly, lx] = turn

        for wx, wy in walls:
            x, y = int(wx), int(wy)
            lx, ly = x - self.ox, y - self.oy
            if self.grid[ly, lx] == CELL_VOID:
                self.grid[ly, lx] = CELL_WALL
                new_cells += 1
            self.seen_turn[ly, lx] = turn

        for ep in self.exit_cells:
            if self.in_bounds(ep[0], ep[1]):
                self.grid[ep[1] - self.oy, ep[0] - self.ox] = CELL_EXIT

        if new_cells > 0:
            self._grid_dirty_count += new_cells
            dirty_thresh = 120 if (self.W * self.H > 50000) else 15
            if self._grid_dirty_count >= dirty_thresh or self.dist_to_exit is None:
                self._exit_dist_dirty = True

        # Estimate center if unknown on live server:
        # 1) Algebraic Circle Fit (Kasa) when we have >=3 well-separated outer spawn points
        # 2) Strong prior: circular map centered around (500, 500) if coords are in [0..1000]
        if not self.exit_cells and self.map_size is None:
            pts = list(self.outer_ring_points)
            if self.spawn_cells:
                sx_m = int(round(sum(p[0] for p in self.spawn_cells) / len(self.spawn_cells)))
                sy_m = int(round(sum(p[1] for p in self.spawn_cells) / len(self.spawn_cells)))
                pts.append((sx_m, sy_m))
            # Deduplicate points spaced at least 25 cells apart for stable circle fit
            spread = []
            for p in pts:
                if all(math.hypot(p[0] - q[0], p[1] - q[1]) >= 25.0 for q in spread):
                    spread.append(p)
            if len(spread) >= 3:
                arr = np.array(spread, dtype=np.float64)
                A = np.column_stack([2 * arr[:, 0], 2 * arr[:, 1], np.ones(len(arr))])
                b = arr[:, 0] ** 2 + arr[:, 1] ** 2
                try:
                    sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
                    cx_f, cy_f, c_val = sol
                    r_f = math.sqrt(max(1.0, c_val + cx_f ** 2 + cy_f ** 2))
                    if 20.0 <= r_f <= 800.0:
                        self.center_est = (int(round(cx_f)), int(round(cy_f)))
                        self.radius_est = r_f
                except Exception:
                    pass
            elif self.center_est is None and self.spawn_cells:
                # Calibrated from live test-2 Circle-Fit: map is ~910x910, exact center (455, 455), R ~ 440!
                sx_m = sum(p[0] for p in self.spawn_cells) / len(self.spawn_cells)
                sy_m = sum(p[1] for p in self.spawn_cells) / len(self.spawn_cells)
                if max(abs(sx_m), abs(sy_m)) > 180:
                    self.center_est = (455, 455)
                    self.radius_est = max(100.0, math.hypot(sx_m - 455.0, sy_m - 455.0))
                else:
                    ys_f, xs_f = np.nonzero(self.grid == CELL_FLOOR)
                    if len(xs_f) > 5:
                        fx_m = float(xs_f.mean()) + self.ox
                        fy_m = float(ys_f.mean()) + self.oy
                        vx, vy = fx_m - sx_m, fy_m - sy_m
                        norm = math.hypot(vx, vy)
                        if norm > 1.0:
                            self.center_est = (
                                int(round(sx_m + vx / norm * 65.0)),
                                int(round(sy_m + vy / norm * 65.0)),
                            )

        # Invalidate loot inside current visible set, then add observed loot
        for pos in list(self.coins.keys()):
            if pos in vis_set:
                del self.coins[pos]
        for c in obs.get("coins") or []:
            if isinstance(c, dict):
                cp = c.get("position") or [c.get("x", 0), c.get("y", 0)]
                self.coins[(int(cp[0]), int(cp[1]))] = int(c.get("amount", 1))
            elif len(c) >= 2:
                self.coins[(int(c[0]), int(c[1]))] = int(c[2]) if len(c) >= 3 else 1

        for pos in list(self.cheese.keys()):
            if pos in vis_set:
                del self.cheese[pos]
        for c in obs.get("cheese") or []:
            if isinstance(c, dict):
                cp = c.get("position") or [c.get("x", 0), c.get("y", 0)]
                self.cheese[(int(cp[0]), int(cp[1]))] = int(c.get("amount", 1))
            elif len(c) >= 2:
                self.cheese[(int(c[0]), int(c[1]))] = int(c[2]) if len(c) >= 3 else 1

        for gset, key in (
            (self.boots, "boots"),
            (self.belts, "belts"),
            (self.armors, "armors"),
            (self.caps, "caps"),
        ):
            for pos in list(gset):
                if pos in vis_set:
                    gset.remove(pos)
            for item in obs.get(key) or []:
                if isinstance(item, dict):
                    ip = item.get("position") or [item.get("x", 0), item.get("y", 0)]
                    gset.add((int(ip[0]), int(ip[1])))
                elif len(item) >= 2:
                    gset.add((int(item[0]), int(item[1])))

        for pos in list(self.bags.keys()):
            if pos in vis_set:
                del self.bags[pos]
        standing = {tuple(m["position"]) for m in mice}
        for enemy in obs.get("enemy") or []:
            self.bag_boot_stock.pop(tuple(enemy["position"]), None)
            self.bag_cap_stock.pop(tuple(enemy["position"]), None)
            self.bag_cheese_stock.pop(tuple(enemy["position"]), None)
        for b in obs.get("bags") or []:
            if isinstance(b, dict) and b.get("position"):
                bp = (int(b["position"][0]), int(b["position"][1]))
                self.bags[bp] = b
                self.bag_sites.add(bp)
                if bp in standing or b.get("boots", 0) > 0:
                    self.bag_boot_stock[bp] = int(b.get("boots", 0))
                if bp in standing or b.get("cap", 0) > 0:
                    self.bag_cap_stock[bp] = int(b.get("cap", 0))
                if bp in standing or b.get("cheese", 0) > 0:
                    self.bag_cheese_stock[bp] = int(b.get("cheese", 0))
            elif isinstance(b, list) and len(b) >= 2:
                self.bags[(int(b[0]), int(b[1]))] = {"position": [int(b[0]), int(b[1])], "coins": 0}
        for pos in list(self.bag_boot_stock):
            if pos not in self.bags:
                del self.bag_boot_stock[pos]
        for pos in list(self.bag_cap_stock):
            if pos not in self.bags:
                del self.bag_cap_stock[pos]
        for pos in self.bag_cheese_stock.keys() - self.bags.keys():
            del self.bag_cheese_stock[pos]

        # The observation reports the preceding tick.
        for te in obs.get("trapEvents") or []:
            tkind = te.get("type", "")
            tp = (int(te["position"][0]), int(te["position"][1]))
            if tkind in ("hatch", "teleport"):
                self.traps[tp] = (tkind, (turn - 1) + trap_rearm_turns(tkind))

        # Update visible rolling balls and predict next-turn ball danger cells (allow_unknown=True!)
        self.balls = []
        self.ball_danger_cells = set()
        walkable = self.get_walkable_mask(allow_unknown=True)
        for tr in obs.get("traps") or []:
            if tr.get("type") in ("hatch", "teleport") and tr.get("position"):
                tp_v = (int(tr["position"][0]), int(tr["position"][1]))
                af_v = turn if tr.get("active", True) else turn + trap_rearm_turns(tr["type"])
                prev_v = self.traps.get(tp_v)
                if prev_v is None or prev_v[1] > af_v or tr.get("active", True):
                    self.traps[tp_v] = (tr["type"], af_v)
            if tr.get("type") == "ball":
                bx, by = int(tr["position"][0]), int(tr["position"][1])
                fd = NAME_TO_DIR.get(tr.get("facing", "up"), 0)
                act = bool(tr.get("active", True))
                self.balls.append((bx, by, fd, act, turn))
                if act and self.in_bounds(bx, by):
                    # Predict 1 full turn ahead (4 steps) using calibrated y_up_sign
                    x, y, d = bx, by, fd
                    self.ball_danger_cells.add((x, y))
                    for _ in range(BALL_SPEED):
                        dx, dy = self.dir_vec(d)
                        nx, ny = x + dx, y + dy
                        if not self.in_bounds(nx, ny) or self.grid[ny - self.oy, nx - self.ox] == CELL_WALL:
                            d = (d + 2) % 4
                            dx, dy = self.dir_vec(d)
                            nx, ny = x + dx, y + dy
                            if not self.in_bounds(nx, ny) or self.grid[ny - self.oy, nx - self.ox] == CELL_WALL:
                                break
                        x, y = nx, ny
                        self.ball_danger_cells.add((x, y))

        # Update enemies + passive trap detection from enemy HP drops / teleports
        self.prev_enemies = self.enemies
        self.enemies = {}
        for em in obs.get("enemy") or []:
            eid = str(em["id"])
            self.enemies[eid] = em
            self.recent_enemies[eid] = (em, turn)
            # Passive trap inference: enemy dropped >= 50 HP without being in melee or jumped > speed
            prev = self.prev_enemies.get(eid)
            if prev is not None:
                px, py = int(prev["position"][0]), int(prev["position"][1])
                nx, ny = int(em["position"][0]), int(em["position"][1])
                dist = abs(nx - px) + abs(ny - py)
                hp_drop = int(prev.get("hp", 100)) - int(em.get("hp", 100))
                if hp_drop == 50 and dist <= mouse_speed(prev):
                    # Likely hit a hatch at (nx, ny)
                    if (nx, ny) not in self.traps:
                        self.traps[(nx, ny)] = ("hatch", (turn - 1) + trap_rearm_turns("hatch"))

        # Prune stale recent enemies
        for eid in list(self.recent_enemies.keys()):
            if turn - self.recent_enemies[eid][1] > 6:
                del self.recent_enemies[eid]

        # Recompute distance field to exit when map grew
        if self._exit_dist_dirty and self.W > 0:
            self._recompute_exit_dist()

    def get_walkable_mask(self, allow_unknown: bool = True, allow_spawn: bool = False) -> np.ndarray:
        if self.W == 0:
            return np.zeros((0, 0), dtype=np.uint8)
        m = (self.grid == CELL_FLOOR) | (self.grid == CELL_EXIT)
        if allow_unknown:
            m = m | (self.grid == CELL_VOID)
        if allow_spawn:
            m = m | (self.grid == CELL_SPAWN)
        if self.map_size is not None:
            width, height = self.map_size
            m[:, :max(0, -self.ox)] = False
            m[:max(0, -self.oy)] = False
            m[:, max(0, width - self.ox):] = False
            m[max(0, height - self.oy):] = False
        return m.astype(np.uint8)

    def get_active_trap_avoid_mask(self) -> np.ndarray:
        avoid = np.zeros((self.H, self.W), dtype=np.uint8)
        for (tx, ty), (kind, active_from) in self.traps.items():
            if self.turn_no >= active_from - 1 and self.in_bounds(tx, ty):
                avoid[ty - self.oy, tx - self.ox] = 1
        for bx, by in self.ball_danger_cells:
            if self.in_bounds(bx, by):
                avoid[by - self.oy, bx - self.ox] = 1
        for bx, by in self.temp_blocked:
            if self.in_bounds(bx, by):
                avoid[by - self.oy, bx - self.ox] = 1
        return avoid

    def pick_subgoal_towards(self, sx: int, sy: int, tx: int, ty: int, max_dist: int = 90) -> Tuple[int, int]:
        """For huge 1000x1000 maps: if (tx, ty) is far/out-of-bounds, pick the best known floor/frontier
        cell within max_dist of (sx, sy) that makes maximum progress toward (tx, ty)!"""
        manh = abs(tx - sx) + abs(ty - sy)
        if manh <= max_dist and self.in_bounds(tx, ty):
            return (tx, ty)

        # Search discovered floor cells in a local window around (sx, sy)
        lx0 = max(0, sx - self.ox - max_dist)
        lx1 = min(self.W - 1, sx - self.ox + max_dist)
        ly0 = max(0, sy - self.oy - max_dist)
        ly1 = min(self.H - 1, sy - self.oy + max_dist)
        if lx0 > lx1 or ly0 > ly1:
            return (tx, ty)

        sub = self.grid[ly0:ly1 + 1, lx0:lx1 + 1]
        ys, xs = np.nonzero((sub == CELL_FLOOR) | (sub == CELL_EXIT))
        if len(xs) == 0:
            return (tx, ty)

        wx = xs + lx0 + self.ox
        wy = ys + ly0 + self.oy
        # Prefer cells that are strictly closer to (tx, ty) and not our own cell
        d_to_target = np.abs(wx - tx) + np.abs(wy - ty)
        d_from_start = np.abs(wx - sx) + np.abs(wy - sy)
        valid = (d_from_start >= 3) & (d_from_start <= max_dist)
        if not np.any(valid):
            return (tx, ty)
        # Check frontier bonus (adjacent to unknown)
        scores = d_to_target[valid].astype(np.float32)
        best_i = int(np.argmin(scores))
        return (int(wx[valid][best_i]), int(wy[valid][best_i]))

    def _recompute_exit_dist(self) -> None:
        sources = list(self.exit_cells)
        if not sources and self.center_est is not None:
            sources = [self.center_est]
        if not sources:
            return
        walkable = self.get_walkable_mask(allow_unknown=True, allow_spawn=True)
        sx = np.array([p[0] - self.ox for p in sources if self.in_bounds(p[0], p[1])], dtype=np.int32)
        sy = np.array([p[1] - self.oy for p in sources if self.in_bounds(p[0], p[1])], dtype=np.int32)
        if len(sx) == 0:
            return
        self.dist_to_exit = bfs_distance_field(walkable, sx, sy, max_dist=1000)
        self._exit_dist_dirty = False
        self._grid_dirty_count = 0

    def exit_distance(self, x: int, y: int) -> int:
        if self.dist_to_exit is not None and self.in_bounds(x, y):
            d = int(self.dist_to_exit[y - self.oy, x - self.ox])
            if d >= 0:
                return d
        if self.center_est is not None:
            return abs(x - self.center_est[0]) + abs(y - self.center_est[1])
        return 50

    def get_frontiers(self, max_count: int = 40) -> List[Tuple[int, int, int]]:
        """Return candidate frontier cells (x, y, unknown_neighbor_count) for exploration."""
        if self.W < 3 or self.H < 3:
            return []
        floor_mask = (self.grid == CELL_FLOOR)
        unk = (self.grid == CELL_VOID)
        # Count unknown 4-neighbors vectorized
        unk_cnt = np.zeros((self.H, self.W), dtype=np.int8)
        unk_cnt[1:, :] += unk[:-1, :]
        unk_cnt[:-1, :] += unk[1:, :]
        unk_cnt[:, 1:] += unk[:, :-1]
        unk_cnt[:, :-1] += unk[:, 1:]

        f_mask = floor_mask & (unk_cnt > 0)
        ys, xs = np.nonzero(f_mask)
        if len(xs) == 0:
            return []

        # Downsample spatially so frontiers cover the whole map evenly
        step = max(1, len(xs) // (max_count * 2))
        out = []
        for idx in range(0, len(xs), step):
            lx, ly = int(xs[idx]), int(ys[idx])
            out.append((lx + self.ox, ly + self.oy, int(unk_cnt[ly, lx])))
        return out[:max_count]

    def build_enemy_dash_threats(self) -> Dict[Tuple[int, int], List[Tuple[dict, int]]]:
        """Map cell -> list of (enemy_dto, enemy_facing_dir) that could dash-strike that cell next turn.

        Fast conservative geometric + Manhattan filter (exact BFS verified on candidate cells).
        """
        threats: Dict[Tuple[int, int], List[Tuple[dict, int]]] = {}
        for em in self.enemies.values():
            if int(em.get("dashCooldown", 0)) > 0:
                continue
            ex, ey = int(em["position"][0]), int(em["position"][1])
            fdir = NAME_TO_DIR.get(em.get("facing", "up"), 0)
            fdx, fdy = self.dir_vec(fdir)
            cheese = int(em.get("pocket", {}).get("cheese", 0))
            max_r = mouse_dash_range(em) + (DASH_BOOST_BONUS if cheese > 0 else 0)

            # For a target at (tx, ty), attacker stops at (tx - fdx, ty - fdy)
            # Only cells in enemy's 180-deg half-plane and within Manhattan <= max_r
            for dy in range(-max_r - 1, max_r + 2):
                for dx in range(-max_r - 1, max_r + 2):
                    if dx * fdx + dy * fdy < 0:
                        continue
                    tx, ty = ex + dx, ey + dy
                    stop_x, stop_y = tx - fdx, ty - fdy
                    if abs(stop_x - ex) + abs(stop_y - ey) > max_r:
                        continue
                    if not self.in_bounds(stop_x, stop_y):
                        continue
                    c_stop = self.grid[stop_y - self.oy, stop_x - self.ox]
                    if c_stop == CELL_WALL:
                        continue
                    threats.setdefault((tx, ty), []).append((em, fdir))
        return threats

    def explored_count(self) -> int:
        if self.W == 0:
            return 0
        return int(np.count_nonzero(self.grid > 0))

    def to_vis_frame(self, team_name: str = "OUR_TEAM") -> Tuple[dict, dict]:
        """Export discovered map + current state in vis/ format for live server streaming."""
        seen = self.seen_turn >= 0
        # RIGHT uses one fixed global arena coordinate system. Never crop to
        # the currently explored bounding box: that makes the center/target
        # jump as the discovery frontier expands.
        sub_grid = np.where(seen, self.grid, CELL_VOID)
        off_x, off_y = self.ox, self.oy
        sh, sw = sub_grid.shape

        cx = (self.center_est[0] - off_x) if self.center_est else sw // 2
        cy = (self.center_est[1] - off_y) if self.center_est else sh // 2
        static_map = {
            "explored_cells": int(seen.sum()),
            "width": sw,
            "height": sh,
            "cx": max(0, min(sw - 1, cx)),
            "cy": max(0, min(sh - 1, cy)),
            "radius": int(self.radius_est),
            "off_x": off_x,
            "off_y": off_y,
            "grid": sub_grid.tolist(),
        }
        def _in_crop(wx: int, wy: int) -> bool:
            return 0 <= (wx - off_x) < sw and 0 <= (wy - off_y) < sh

        mice_list = []
        for m in self.last_obs_mice:
            eq = m.get("equipment") or {}
            pk = m.get("pocket") or {}
            mx, my = int(m["position"][0]), int(m["position"][1])
            if not _in_crop(mx, my):
                continue
            mice_list.append({
                "id": m["id"],
                "team": team_name,
                "x": mx - off_x,
                "y": my - off_y,
                "f": NAME_TO_DIR.get(m.get("facing", "up"), 0),
                "hp": int(m.get("hp", 100)),
                "coins": int(pk.get("coins", 0)),
                "cheese": int(pk.get("cheese", 0)),
                "boots": int(eq.get("boots", 0)),
                "belt": int(eq.get("belt", 0)),
                "armor": int(eq.get("armor", 0)),
                "cap": int(eq.get("cap", 0)),
                "cd": int(m.get("dashCooldown", 0)),
                "imm": int(m.get("immunityTurns", 0)),
            })
        for em in self.enemies.values():
            eq = em.get("equipment") or {}
            pk = em.get("pocket") or {}
            ex, ey = int(em["position"][0]), int(em["position"][1])
            if not _in_crop(ex, ey):
                continue
            mice_list.append({
                "id": em["id"],
                "team": str(em.get("teamId", "enemy"))[:12],
                "x": ex - off_x,
                "y": ey - off_y,
                "f": NAME_TO_DIR.get(em.get("facing", "up"), 0),
                "hp": int(em.get("hp", 100)),
                "coins": int(pk.get("coins", 0)),
                "cheese": int(pk.get("cheese", 0)),
                "boots": int(eq.get("boots", 0)),
                "belt": int(eq.get("belt", 0)),
                "armor": int(eq.get("armor", 0)),
                "cap": int(eq.get("cap", 0)),
                "cd": int(em.get("dashCooldown", 0)),
                "imm": int(em.get("immunityTurns", 0)),
            })
        frame = {
            "turn": self.turn_no,
            "maxTurns": self.max_turns,
            "roundId": self.round_id or "live",
            "focusTeam": team_name,
            "teams": [{
                "id": team_name,
                "score": self.est_score,
                "kills": 0,
                "losses": self.total_losses,
                "exp_losses": self.exp_losses,
                "expeditions": self.expeditions,
                "alive": len(self.last_obs_mice),
            }],
            "mice": mice_list,
            "coins": [[x - off_x, y - off_y, amt] for (x, y), amt in self.coins.items() if _in_crop(x, y)],
            "cheese": [[x - off_x, y - off_y, amt] for (x, y), amt in self.cheese.items() if _in_crop(x, y)],
            "boots": [[x - off_x, y - off_y] for (x, y) in self.boots if _in_crop(x, y)],
            "belts": [[x - off_x, y - off_y] for (x, y) in self.belts if _in_crop(x, y)],
            "armors": [[x - off_x, y - off_y] for (x, y) in self.armors if _in_crop(x, y)],
            "caps": [[x - off_x, y - off_y] for (x, y) in self.caps if _in_crop(x, y)],
            "bags": [[x - off_x, y - off_y, max(1, int(b.get("coins", 0)))] for (x, y), b in self.bags.items() if _in_crop(x, y)],
            "balls": [[x - off_x, y - off_y, fd, 1 if act else 0] for (x, y, fd, act, _) in self.balls if _in_crop(x, y)],
            "traps": [[x - off_x, y - off_y, 0 if k == "hatch" else 1, max(0, af - self.turn_no)] for (x, y), (k, af) in self.traps.items() if _in_crop(x, y)],
        }
        return static_map, frame
