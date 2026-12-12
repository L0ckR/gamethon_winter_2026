"""Fast Numba-accelerated grid pathfinding, danger-map, ball prediction & MAPF helpers."""
from __future__ import annotations
from typing import Dict, List, Optional, Set, Tuple
import numpy as np

from sim.constants import (
    BALL_SPEED,
    DIR_VEC,
    OPPOSITE_DIR,
)

try:
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*args, **kwargs):
        def wrap(fn):
            return fn
        return wrap


@njit(cache=True)
def bfs_distance_field(
    walkable: np.ndarray,
    sources_x: np.ndarray,
    sources_y: np.ndarray,
    max_dist: int = 10000,
) -> np.ndarray:
    """Multi-source BFS distance map on uint8 walkable grid (1=walkable, 0=blocked)."""
    H, W = walkable.shape
    dist = np.full((H, W), -1, dtype=np.int32)
    qx = np.empty(H * W, dtype=np.int32)
    qy = np.empty(H * W, dtype=np.int32)
    head = 0
    tail = 0

    for i in range(sources_x.shape[0]):
        sx = sources_x[i]
        sy = sources_y[i]
        if 0 <= sx < W and 0 <= sy < H and dist[sy, sx] == -1:
            dist[sy, sx] = 0
            qx[tail] = sx
            qy[tail] = sy
            tail += 1

    while head < tail:
        x = qx[head]
        y = qy[head]
        head += 1
        d = dist[y, x]
        if d >= max_dist:
            continue
        nd = d + 1
        # 4 neighbors
        if y > 0 and walkable[y - 1, x] != 0 and dist[y - 1, x] == -1:
            dist[y - 1, x] = nd
            qx[tail] = x
            qy[tail] = y - 1
            tail += 1
        if x + 1 < W and walkable[y, x + 1] != 0 and dist[y, x + 1] == -1:
            dist[y, x + 1] = nd
            qx[tail] = x + 1
            qy[tail] = y
            tail += 1
        if y + 1 < H and walkable[y + 1, x] != 0 and dist[y + 1, x] == -1:
            dist[y + 1, x] = nd
            qx[tail] = x
            qy[tail] = y + 1
            tail += 1
        if x > 0 and walkable[y, x - 1] != 0 and dist[y, x - 1] == -1:
            dist[y, x - 1] = nd
            qx[tail] = x - 1
            qy[tail] = y
            tail += 1
    return dist


@njit(cache=True)
def bfs_path_bounded(
    walkable: np.ndarray,
    avoid: np.ndarray,
    sx: int,
    sy: int,
    tx: int,
    ty: int,
    max_steps: int,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Shortest path from (sx, sy) to (tx, ty) avoiding cells with avoid[y,x] != 0.

    Returns (px, py, length). length == -1 if unreachable within max_steps.
    """
    H, W = walkable.shape
    if sx == tx and sy == ty:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), 0
    if not (0 <= tx < W and 0 <= ty < H):
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), -1

    # Local bounding box optimization for short queries
    pad = max_steps + 2
    x0 = max(0, min(sx, tx) - pad)
    x1 = min(W - 1, max(sx, tx) + pad)
    y0 = max(0, min(sy, ty) - pad)
    y1 = min(H - 1, max(sy, ty) + pad)
    bw = x1 - x0 + 1
    bh = y1 - y0 + 1

    dist = np.full((bh, bw), -1, dtype=np.int32)
    par_x = np.full((bh, bw), -1, dtype=np.int32)
    par_y = np.full((bh, bw), -1, dtype=np.int32)

    qx = np.empty(bw * bh, dtype=np.int32)
    qy = np.empty(bw * bh, dtype=np.int32)
    head = 0
    tail = 0

    dist[sy - y0, sx - x0] = 0
    qx[tail] = sx
    qy[tail] = sy
    tail += 1

    found = False
    while head < tail:
        x = qx[head]
        y = qy[head]
        head += 1
        d = dist[y - y0, x - x0]
        if d >= max_steps:
            continue
        nd = d + 1
        for k in range(4):
            if k == 0:
                nx, ny = x, y - 1
            elif k == 1:
                nx, ny = x + 1, y
            elif k == 2:
                nx, ny = x, y + 1
            else:
                nx, ny = x - 1, y
            if nx < x0 or nx > x1 or ny < y0 or ny > y1:
                continue
            if dist[ny - y0, nx - x0] != -1:
                continue
            if walkable[ny, nx] == 0:
                continue
            if avoid[ny, nx] != 0 and not (nx == tx and ny == ty):
                continue
            dist[ny - y0, nx - x0] = nd
            par_x[ny - y0, nx - x0] = x
            par_y[ny - y0, nx - x0] = y
            if nx == tx and ny == ty:
                found = True
                break
            qx[tail] = nx
            qy[tail] = ny
            tail += 1
        if found:
            break

    if not found:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), -1

    length = dist[ty - y0, tx - x0]
    px = np.empty(length, dtype=np.int32)
    py = np.empty(length, dtype=np.int32)
    cx, cy = tx, ty
    for i in range(length - 1, -1, -1):
        px[i] = cx
        py[i] = cy
        nx = par_x[cy - y0, cx - x0]
        ny = par_y[cy - y0, cx - x0]
        cx, cy = nx, ny
    return px, py, length


def find_path(
    walkable: np.ndarray,
    avoid: np.ndarray,
    start: Tuple[int, int],
    target: Tuple[int, int],
    max_steps: int = 250,
) -> Optional[List[Tuple[int, int]]]:
    px, py, length = bfs_path_bounded(
        walkable, avoid, start[0], start[1], target[0], target[1], max_steps
    )
    if length < 0:
        return None
    return [(int(px[i]), int(py[i])) for i in range(length)]


def predict_ball_cells(
    bx: int,
    by: int,
    facing: int,
    walkable: np.ndarray,
    steps: int = BALL_SPEED,
) -> List[Tuple[int, int]]:
    """Predict the exact cells a rolling ball will occupy during the next turn."""
    H, W = walkable.shape
    cells = [(bx, by)]
    x, y, d = bx, by, facing
    for _ in range(steps):
        dx, dy = DIR_VEC[d]
        nx, ny = x + dx, y + dy
        if not (0 <= nx < W and 0 <= ny < H) or walkable[ny, nx] == 0:
            d = OPPOSITE_DIR[d]
            dx, dy = DIR_VEC[d]
            nx, ny = x + dx, y + dy
            if not (0 <= nx < W and 0 <= ny < H) or walkable[ny, nx] == 0:
                break
        x, y = nx, ny
        cells.append((x, y))
    return cells


def build_safe_step_with_facing(
    start: Tuple[int, int],
    full_path: List[Tuple[int, int]],
    speed: int,
    walkable: np.ndarray,
    danger_cells: Set[Tuple[int, int]],
    reserved_ends: Set[Tuple[int, int]],
    prefer_facing_vec: Optional[Tuple[int, int]] = None,
) -> List[Tuple[int, int]]:
    """Take up to `speed` steps along `full_path`, avoiding ANY ball-path intersection,
    reserved end cells, and optionally using spare steps for a free facing pivot."""
    H, W = walkable.shape

    # If our current cell is on a rolling ball's incoming path, sidestep off it immediately!
    if start in danger_cells:
        # Try 1..2 step escape off danger_cells
        for dx, dy in DIR_VEC:
            nx, ny = start[0] + dx, start[1] + dy
            if 0 <= nx < W and 0 <= ny < H and walkable[ny, nx] != 0:
                if (nx, ny) not in danger_cells and (nx, ny) not in reserved_ends:
                    return [(nx, ny)]

    if not full_path:
        return []
    step_path = full_path[:speed]

    # Truncate BEFORE any cell intersecting a rolling ball's next-turn path!
    for i, cell in enumerate(step_path):
        if cell in danger_cells:
            step_path = step_path[:i]
            break

    # If end cell is reserved by a higher-priority ally, back off
    while step_path and step_path[-1] in reserved_ends:
        step_path.pop()

    if not step_path:
        # Try any safe adjacent cell not in reserved_ends / danger_cells
        for dx, dy in DIR_VEC:
            nx, ny = start[0] + dx, start[1] + dy
            if 0 <= nx < W and 0 <= ny < H and walkable[ny, nx] != 0:
                if (nx, ny) not in reserved_ends and (nx, ny) not in danger_cells:
                    return [(nx, ny)]
        return []

    # Bonus tactic (H5): If we have >= 2 spare steps and prefer a specific facing at end cell
    if prefer_facing_vec is not None and len(step_path) + 2 <= speed:
        ex, ey = step_path[-1]
        prev = step_path[-2] if len(step_path) >= 2 else start
        cur_f = (ex - prev[0], ey - prev[1])
        if cur_f != prefer_facing_vec:
            bx, by = ex - prefer_facing_vec[0], ey - prefer_facing_vec[1]
            if (
                0 <= bx < W
                and 0 <= by < H
                and walkable[by, bx] != 0
                and (bx, by) not in danger_cells
            ):
                step_path = step_path + [(bx, by), (ex, ey)]

    return step_path


@njit(cache=True)
def astar_freespace_numba(
    grid: np.ndarray,           # uint8 [H, W]: 0=void(unk), 1=wall, 2=floor, 3=spawn, 4=exit
    penalty: np.ndarray,        # float32 [H, W]: extra traversal cost (>= 1e5 = hard block)
    sx: int,
    sy: int,
    tx: int,
    ty: int,
    allow_own_spawn: bool,
    unknown_cost: float,
    h_weight: float,
    max_expansions: int,
    cx: float,
    cy: float,
    r_sq: float,
    soft_outer_r_sq: float,
    g_score: np.ndarray,        # float32 [H*W] scratch
    parent: np.ndarray,         # int32 [H*W] scratch
    seen_stamp: np.ndarray,     # int32 [H*W] scratch
    closed_stamp: np.ndarray,   # int32 [H*W] scratch
    heap_f: np.ndarray,         # float32 [heap_cap] scratch
    heap_n: np.ndarray,         # int32 [heap_cap] scratch
    stamp: int,
    traversal_cost=None,
) -> Tuple[np.ndarray, np.ndarray, int, bool]:
    """Zero-allocation Freespace-Assumption Weighted A* on full-size (up to 1000x1000) maps.

    Treats CELL_VOID (0) inside the arena circle as walkable with `unknown_cost`,
    immediately routing around discovered walls & dead ends toward (tx, ty).
    If `max_expansions` is hit, returns path to the expanded node closest to (tx, ty).
    """
    H, W = grid.shape
    if sx == tx and sy == ty:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), 0, True
    if not (0 <= sx < W and 0 <= sy < H and 0 <= tx < W and 0 <= ty < H):
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), -1, False

    heap_cap = heap_f.shape[0]
    s_idx = sy * W + sx
    t_idx = ty * W + tx
    start_r_sq = (float(sx) - cx) ** 2 + (float(sy) - cy) ** 2

    seen_stamp[s_idx] = stamp
    g_score[s_idx] = 0.0
    parent[s_idx] = -1

    h0 = float(abs(tx - sx) + abs(ty - sy))
    heap_f[0] = h_weight * h0
    heap_n[0] = s_idx
    hsize = 1

    best_node = s_idx
    best_h = h0
    best_g = 0.0
    expansions = 0
    reached = False

    while hsize > 0 and expansions < max_expansions:
        # Pop min from binary heap
        u = heap_n[0]
        hsize -= 1
        if hsize > 0:
            last_f = heap_f[hsize]
            last_n = heap_n[hsize]
            pos = 0
            while True:
                left = (pos << 1) + 1
                if left >= hsize:
                    break
                right = left + 1
                sm = right if (right < hsize and heap_f[right] < heap_f[left]) else left
                if heap_f[sm] < last_f:
                    heap_f[pos] = heap_f[sm]
                    heap_n[pos] = heap_n[sm]
                    pos = sm
                else:
                    break
            heap_f[pos] = last_f
            heap_n[pos] = last_n

        if closed_stamp[u] == stamp:
            continue
        closed_stamp[u] = stamp
        expansions += 1

        if u == t_idx:
            best_node = u
            reached = True
            break

        uy = u // W
        ux = u - uy * W
        gu = g_score[u]

        hu = float(abs(tx - ux) + abs(ty - uy))
        if hu < best_h or (hu == best_h and gu < best_g):
            best_h = hu
            best_g = gu
            best_node = u

        for k in range(4):
            if k == 0:
                nx, ny = ux, uy - 1
            elif k == 1:
                nx, ny = ux + 1, uy
            elif k == 2:
                nx, ny = ux, uy + 1
            else:
                nx, ny = ux - 1, uy

            if nx < 0 or nx >= W or ny < 0 or ny >= H:
                continue
            v = ny * W + nx
            if closed_stamp[v] == stamp:
                continue

            c = grid[ny, nx]
            if c == 1:  # CELL_WALL
                continue
            if c == 3:  # CELL_SPAWN
                if not allow_own_spawn or (abs(nx - sx) + abs(ny - sy)) > 8:
                    continue
            elif c == 0:  # CELL_VOID (unknown)
                if r_sq > 0.0:
                    dx_c = float(nx) - cx
                    dy_c = float(ny) - cy
                    if dx_c * dx_c + dy_c * dy_c > r_sq:
                        continue

            pen = penalty[ny, nx]
            if pen >= 99999.0 and v != t_idx:
                continue

            step_c = (unknown_cost if c == 0 else 1.0) + pen
            if soft_outer_r_sq > 0.0:
                nd_sq = (float(nx) - cx) ** 2 + (float(ny) - cy) ** 2
                if nd_sq > soft_outer_r_sq and nd_sq > start_r_sq:
                    step_c += 4.5
            if traversal_cost is not None:
                step_c += traversal_cost[ny, nx]
            ng = gu + step_c

            if seen_stamp[v] != stamp or ng < g_score[v]:
                seen_stamp[v] = stamp
                g_score[v] = ng
                parent[v] = u
                if hsize < heap_cap:
                    hv = float(abs(tx - nx) + abs(ty - ny))
                    nf = ng + h_weight * hv
                    pos = hsize
                    hsize += 1
                    while pos > 0:
                        par = (pos - 1) >> 1
                        if nf < heap_f[par]:
                            heap_f[pos] = heap_f[par]
                            heap_n[pos] = heap_n[par]
                            pos = par
                        else:
                            break
                    heap_f[pos] = nf
                    heap_n[pos] = v

    if best_node == s_idx:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), 0, reached

    # Reconstruct path
    length = 0
    cur = best_node
    while cur != s_idx and cur >= 0:
        length += 1
        cur = parent[cur]
        if length > max_expansions + 2:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), -1, False

    px = np.empty(length, dtype=np.int32)
    py = np.empty(length, dtype=np.int32)
    cur = best_node
    for i in range(length - 1, -1, -1):
        cy_i = cur // W
        cx_i = cur - cy_i * W
        px[i] = cx_i
        py[i] = cy_i
        cur = parent[cur]
    return px, py, length, reached


class FreespaceAStarWorkspace:
    """Reusable zero-allocation scratch workspace for fast 823x823..1000x1000 Freespace A*."""

    def __init__(self, width: int, height: int, max_expansions: int = 35000) -> None:
        self.W = width
        self.H = height
        n = width * height
        self.g_score = np.zeros(n, dtype=np.float32)
        self.parent = np.full(n, -1, dtype=np.int32)
        self.seen_stamp = np.zeros(n, dtype=np.int32)
        self.closed_stamp = np.zeros(n, dtype=np.int32)
        heap_cap = max_expansions * 4 + 64
        self.heap_f = np.zeros(heap_cap, dtype=np.float32)
        self.heap_n = np.zeros(heap_cap, dtype=np.int32)
        self.stamp = 0
        self.traversal_cost = None

    def plan(
        self,
        grid: np.ndarray,
        penalty: np.ndarray,
        start: Tuple[int, int],
        target: Tuple[int, int],
        allow_own_spawn: bool = False,
        unknown_cost: float = 1.12,
        h_weight: float = 1.25,
        max_expansions: int = 35000,
        center: Optional[Tuple[float, float]] = None,
        radius: float = 0.0,
        soft_outer_r: float = 0.0,
    ) -> Tuple[List[Tuple[int, int]], bool]:
        self.stamp += 1
        if self.stamp >= 2_000_000_000:
            self.seen_stamp.fill(0)
            self.closed_stamp.fill(0)
            self.stamp = 1
        cx = float(center[0]) if center is not None else 0.0
        cy = float(center[1]) if center is not None else 0.0
        r_sq = float((radius + 3.0) ** 2) if radius > 0.0 else 0.0
        soft_outer_r_sq = float(soft_outer_r * soft_outer_r) if (soft_outer_r > 0.0 and center is not None) else 0.0
        px, py, length, reached = astar_freespace_numba(
            grid, penalty,
            int(start[0]), int(start[1]), int(target[0]), int(target[1]),
            bool(allow_own_spawn), float(unknown_cost), float(h_weight), int(max_expansions),
            cx, cy, r_sq, soft_outer_r_sq,
            self.g_score, self.parent, self.seen_stamp, self.closed_stamp,
            self.heap_f, self.heap_n, self.stamp, self.traversal_cost,
        )
        if length <= 0:
            return [], reached
        return [(int(px[i]), int(py[i])) for i in range(length)], reached
