"""Exact 180-degree FOV with wall/mouse occlusion and corner-peek (Fig. 1 & Fig. 2).

Uses Numba JIT when available for C-level speed (~10-30 microseconds per mouse).
"""
from __future__ import annotations
import numpy as np

from sim.constants import CELL_WALL, CELL_VOID

try:
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*args, **kwargs):
        def wrap(fn):
            return fn
        return wrap


@njit(cache=True)
def _ray_clear_numba(
    ox: int,
    oy: int,
    tx: int,
    ty: int,
    opaque: np.ndarray,
) -> bool:
    """Strict center-to-center ray intersection against unit squares [bx-0.5, bx+0.5].

    Matches Fig. 1 of DatsEscape.pdf: a blocker square occludes cells strictly behind
    its +-0.5 corners; touching a corner does not block.
    """
    dx = tx - ox
    dy = ty - oy
    if dx == 0 and dy == 0:
        return True

    # DDA traversal over unit grid centered on integer coordinates
    step_x = 1 if dx > 0 else (-1 if dx < 0 else 0)
    step_y = 1 if dy > 0 else (-1 if dy < 0 else 0)

    adx = abs(dx)
    ady = abs(dy)

    if adx == 0:
        y = oy + step_y
        while y != ty:
            if opaque[y, ox] != 0:
                return False
            y += step_y
        return True

    if ady == 0:
        x = ox + step_x
        while x != tx:
            if opaque[oy, x] != 0:
                return False
            x += step_x
        return True

    # Exact integer parametric t scaled by 2 * adx * ady
    # Boundary crossings occur at t_x = (2k - 1) * ady, t_y = (2m - 1) * adx
    t_max_x = ady
    t_max_y = adx
    t_delta_x = 2 * ady
    t_delta_y = 2 * adx

    cx = ox
    cy = oy
    while cx != tx or cy != ty:
        if t_max_x < t_max_y:
            cx += step_x
            t_max_x += t_delta_x
        elif t_max_y < t_max_x:
            cy += step_y
            t_max_y += t_delta_y
        else:
            # Passed strictly through a corner between 4 cells -> does NOT enter side squares
            cx += step_x
            cy += step_y
            t_max_x += t_delta_x
            t_max_y += t_delta_y
        if cx == tx and cy == ty:
            return True
        if opaque[cy, cx] != 0:
            return False
    return True


@njit(cache=True)
def _compute_single_fov_from_origin(
    ox: int,
    oy: int,
    fdir: int,
    grid: np.ndarray,
    opaque: np.ndarray,
    vis_out: np.ndarray,
    max_range: int,
) -> None:
    """Fill vis_out[y, x] = 1 for visible cells in 180-deg half-plane from (ox, oy)."""
    H, W = grid.shape
    # Direction vector
    if fdir == 0:
        fdx, fdy = 0, -1
    elif fdir == 1:
        fdx, fdy = 1, 0
    elif fdir == 2:
        fdx, fdy = 0, 1
    else:
        fdx, fdy = -1, 0

    y0 = max(0, oy - max_range)
    y1 = min(H - 1, oy + max_range)
    x0 = max(0, ox - max_range)
    x1 = min(W - 1, ox + max_range)

    # Restrict bounding box strictly to the 180-deg half-plane
    if fdy == -1:
        y1 = oy
    elif fdy == 1:
        y0 = oy
    elif fdx == 1:
        x0 = ox
    else:
        x1 = ox

    for y in range(y0, y1 + 1):
        for x in range(x0, x1 + 1):
            if vis_out[y, x] != 0:
                continue
            if grid[y, x] == CELL_VOID:
                continue
            if _ray_clear_numba(ox, oy, x, y, opaque):
                vis_out[y, x] = 1


@njit(cache=True)
def compute_mouse_fov(
    mx: int,
    my: int,
    fdir: int,
    grid: np.ndarray,
    mouse_occ: np.ndarray,
    max_range: int = 36,
) -> np.ndarray:
    """Compute boolean uint8 visibility mask for one mouse (including corner-peek!)."""
    H, W = grid.shape
    opaque = np.zeros((H, W), dtype=np.uint8)
    for y in range(H):
        for x in range(W):
            if grid[y, x] == CELL_WALL or grid[y, x] == CELL_VOID or mouse_occ[y, x] != 0:
                opaque[y, x] = 1
    # Own cell never blocks own vision
    opaque[my, mx] = 0

    vis = np.zeros((H, W), dtype=np.uint8)
    vis[my, mx] = 1
    _compute_single_fov_from_origin(mx, my, fdir, grid, opaque, vis, max_range)

    # Corner-peek rule (Fig. 2 in DatsEscape.pdf):
    # If mouse stands next to a wall and faces parallel to it (wall on left or right side)
    # and the cell 1 step ahead is walkable, union FOV from (mx + fdx, my + fdy)!
    if fdir == 0:
        fdx, fdy, ldx, ldy, rdx, rdy = 0, -1, -1, 0, 1, 0
    elif fdir == 1:
        fdx, fdy, ldx, ldy, rdx, rdy = 1, 0, 0, -1, 0, 1
    elif fdir == 2:
        fdx, fdy, ldx, ldy, rdx, rdy = 0, 1, 1, 0, -1, 0
    else:
        fdx, fdy, ldx, ldy, rdx, rdy = -1, 0, 0, 1, 0, -1

    nx = mx + fdx
    ny = my + fdy
    if 0 <= nx < W and 0 <= ny < H and grid[ny, nx] != CELL_WALL and grid[ny, nx] != CELL_VOID:
        has_side_wall = False
        lx, ly = mx + ldx, my + ldy
        rx, ry = mx + rdx, my + rdy
        if 0 <= lx < W and 0 <= ly < H and grid[ly, lx] == CELL_WALL:
            has_side_wall = True
        if 0 <= rx < W and 0 <= ry < H and grid[ry, rx] == CELL_WALL:
            has_side_wall = True
        if has_side_wall:
            old_op = opaque[ny, nx]
            opaque[ny, nx] = 0
            _compute_single_fov_from_origin(nx, ny, fdir, grid, opaque, vis, max_range)
            opaque[ny, nx] = old_op

    return vis


@njit(cache=True)
def _clear_point_los(
    ax: int,
    ay: int,
    ox: int,
    oy: int,
    fdx: int,
    fdy: int,
    tx: int,
    ty: int,
    grid: np.ndarray,
    mouse_occ: np.ndarray,
) -> bool:
    if (tx - ax) * fdx + (ty - ay) * fdy < 0:
        return False
    dx = tx - ax
    dy = ty - ay
    if dx == 0 and dy == 0:
        return True
    step_x = 1 if dx > 0 else (-1 if dx < 0 else 0)
    step_y = 1 if dy > 0 else (-1 if dy < 0 else 0)
    adx = abs(dx)
    ady = abs(dy)
    if adx == 0:
        y = ay + step_y
        while y != ty:
            if grid[y, ax] == CELL_WALL or grid[y, ax] == CELL_VOID or (mouse_occ[y, ax] != 0 and not (ax == ox and y == oy)):
                return False
            y += step_y
        return True
    if ady == 0:
        x = ax + step_x
        while x != tx:
            if grid[ay, x] == CELL_WALL or grid[ay, x] == CELL_VOID or (mouse_occ[ay, x] != 0 and not (x == ox and ay == oy)):
                return False
            x += step_x
        return True
    t_max_x = ady
    t_max_y = adx
    t_delta_x = 2 * ady
    t_delta_y = 2 * adx
    cx, cy = ax, ay
    while cx != tx or cy != ty:
        if t_max_x < t_max_y:
            cx += step_x
            t_max_x += t_delta_x
        elif t_max_y < t_max_x:
            cy += step_y
            t_max_y += t_delta_y
        else:
            cx += step_x
            cy += step_y
            t_max_x += t_delta_x
            t_max_y += t_delta_y
        if cx == tx and cy == ty:
            return True
        if grid[cy, cx] == CELL_WALL or grid[cy, cx] == CELL_VOID or (mouse_occ[cy, cx] != 0 and not (cx == ox and cy == oy)):
            return False
    return True


@njit(cache=True)
def check_los(
    ox: int,
    oy: int,
    fdir: int,
    tx: int,
    ty: int,
    grid: np.ndarray,
    mouse_occ: np.ndarray,
) -> bool:
    """Fast point-to-point visibility check (for dash seenBy & enemy threat checks)."""
    H, W = grid.shape
    if fdir == 0:
        fdx, fdy, ldx, ldy, rdx, rdy = 0, -1, -1, 0, 1, 0
    elif fdir == 1:
        fdx, fdy, ldx, ldy, rdx, rdy = 1, 0, 0, -1, 0, 1
    elif fdir == 2:
        fdx, fdy, ldx, ldy, rdx, rdy = 0, 1, 1, 0, -1, 0
    else:
        fdx, fdy, ldx, ldy, rdx, rdy = -1, 0, 0, 1, 0, -1

    if _clear_point_los(ox, oy, ox, oy, fdx, fdy, tx, ty, grid, mouse_occ):
        return True

    # Corner-peek check
    nx, ny = ox + fdx, oy + fdy
    if 0 <= nx < W and 0 <= ny < H and grid[ny, nx] != CELL_WALL and grid[ny, nx] != CELL_VOID:
        lx, ly = ox + ldx, oy + ldy
        rx, ry = ox + rdx, oy + rdy
        has_side_wall = (
            (0 <= lx < W and 0 <= ly < H and grid[ly, lx] == CELL_WALL)
            or (0 <= rx < W and 0 <= ry < H and grid[ry, rx] == CELL_WALL)
        )
        if has_side_wall and _clear_point_los(nx, ny, ox, oy, fdx, fdy, tx, ty, grid, mouse_occ):
            return True
    return False
