"""Server-calibrated circular labyrinth generator (matched to live dats-escape-test-1 geometry).

Real server observations integrated:
- Wide outer ring (5-7 cells wide) and mid ring (4-5 cells wide)
- Interior composed of 5x5..7x7 rooms connected by 2-cell-wide corridors ('..') with solid walls
- Spawn pockets attached outside the outer ring with 1-2 cell exit doorways (one-way out)
- Realistic sparser loot density + hidden loot bags + configurable squad_size (5 test / 10 final)
"""
from __future__ import annotations
import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import numpy as np

from sim.constants import (
    BASE_SPEED,
    CELL_EXIT,
    CELL_FLOOR,
    CELL_SPAWN,
    CELL_VOID,
    CELL_WALL,
    DIR_VEC,
    TRAP_SAFE_DIST_FROM_SPAWN,
)


@dataclass
class MazeConfig:
    radius: int = 56                 # scaled realistic labyrinth (diameter ~117; live is ~450)
    num_spawns: int = 12
    squad_size: int = 5              # 5 (test) or 10 (final)
    corridor_width: int = 2          # real server uses 2-cell corridors!
    room_size: int = 6               # real server uses ~6x6 rooms!
    room_stride: int = 8             # room + wall/corridor pitch
    braid_prob: float = 0.55         # high connectivity between rooms via 2-wide doors
    outer_ring_width: float = 3.0    # half-width -> 6 cells wide ring (matches real server!)
    mid_ring_width: float = 2.2      # half-width -> 4-5 cells wide mid ring
    outer_ring_offset: int = 7       # outer ring centerline radius = R - offset
    mid_ring_frac: float = 0.50
    exit_radius: int = 2             # center evacuation hub
    coin_density: float = 0.016      # sparser realistic coin density
    cheese_density: float = 0.012
    equip_density: float = 0.004
    hatch_density: float = 0.010
    teleport_density: float = 0.006
    num_balls: int = 16
    max_turns: int = 900
    replenish_interval: int = 30
    replenish_coins_frac: float = 0.08
    hide_bag_contents: bool = True   # matches real server (bags come with zeros)
    carve_spokes: bool = True
    traps_exclude_outer_ring: bool = False
    initial_bag_density: float = 0.0
    ball_scan_limit: int = 600
    radial_loot_gradient: bool = False
    observed_supply: bool = False
    base_speed: int = BASE_SPEED


def random_maze_config(rng: random.Random, scale: str = "medium") -> MazeConfig:
    """Domain Randomization calibrated around real server geometry."""
    if scale == "small":
        r = rng.randint(42, 54)
        n_spawns = rng.randint(8, 12)
        balls = rng.randint(10, 16)
    elif scale in ("server", "server_observed"):
        # Six test rounds with public size: four 823-square maps and two 911-square maps.
        if scale == "server_observed":
            r = (rng.choice((823, 823, 911)) - 7) // 2
        else:
            r = rng.randint(431, 452)
        n_spawns = rng.randint(70, 90)
        balls = rng.randint(60, 85)
    elif scale in ("server_calibrated", "server_calibrated_full"):
        # Calibrated directly to test-14 live loot scarcity:
        # outer ring has ~5x sparser coins/cheese than inner rooms, 0 bare equipment, hidden bags[]
        if scale == "server_calibrated_full":
            r = (rng.choice((823, 823, 911)) - 7) // 2
            n_spawns = rng.randint(70, 90)
            balls = rng.randint(210, 260)
            scan_lim = 4500
        else:
            r = rng.randint(135, 195)
            n_spawns = rng.randint(28, 44)
            balls = rng.randint(55, 85)
            scan_lim = 2000
        return MazeConfig(
            radius=r,
            num_spawns=n_spawns,
            squad_size=rng.choice([5, 5, 5, 10]),
            corridor_width=2,
            room_size=rng.choice([5, 6, 6, 7]),
            room_stride=rng.choice([7, 8, 8, 9]),
            braid_prob=rng.uniform(0.34, 0.46),
            outer_ring_width=rng.uniform(2.0, 2.6),
            mid_ring_width=rng.uniform(0.0, 1.5),
            outer_ring_offset=rng.randint(14, 18),
            mid_ring_frac=rng.uniform(0.45, 0.55),
            exit_radius=rng.choice([2, 3]),
            coin_density=rng.uniform(0.0035, 0.0060),
            cheese_density=rng.uniform(0.0028, 0.0045),
            equip_density=0.0,
            hatch_density=rng.uniform(0.011, 0.015),
            teleport_density=rng.uniform(0.016, 0.024),
            num_balls=balls,
            hide_bag_contents=True,
            carve_spokes=False,
            traps_exclude_outer_ring=True,
            initial_bag_density=rng.uniform(0.0022, 0.0038),
            ball_scan_limit=scan_lim,
            radial_loot_gradient=True,
        )
    elif scale in ("server_realistic", "server_medium"):
        # Calibrated directly to live test-6..test-12 logs:
        # - 823x823 / 911x911 (or procedural medium 327..427 for fast RL/BC)
        # - Zero straight radial spokes (true ~1.7-1.9x labyrinth detour)
        # - 0 traps/balls on outer ring; dense inside with teleports ~2x hatches
        # - 0 bare floor equipment; 100% equipment spawns inside hidden bags[]!
        if scale == "server_realistic":
            r = (rng.choice((823, 823, 911)) - 7) // 2
            n_spawns = rng.randint(70, 90)
            balls = rng.randint(160, 230)
            scan_lim = 4000
        else:
            r = rng.randint(160, 210)
            n_spawns = rng.randint(28, 42)
            balls = rng.randint(45, 75)
            scan_lim = 1800
        return MazeConfig(
            radius=r,
            num_spawns=n_spawns,
            squad_size=7,
            corridor_width=2,
            room_size=rng.choice([5, 6, 6, 7]),
            room_stride=rng.choice([7, 8, 8, 9]),
            braid_prob=rng.uniform(0.42, 0.62),
            outer_ring_width=rng.uniform(2.0, 2.6),
            mid_ring_width=rng.uniform(0.0, 1.5),
            outer_ring_offset=rng.randint(14, 18),
            mid_ring_frac=rng.uniform(0.45, 0.55),
            exit_radius=rng.choice([2, 3]),
            coin_density=rng.uniform(0.008, 0.015),
            cheese_density=rng.uniform(0.008, 0.014),
            equip_density=0.0,
            hatch_density=rng.uniform(0.007, 0.011),
            teleport_density=rng.uniform(0.014, 0.022),
            num_balls=balls,
            hide_bag_contents=True,
            carve_spokes=False,
            traps_exclude_outer_ring=True,
            initial_bag_density=rng.uniform(0.0030, 0.0050),
            ball_scan_limit=scan_lim,
        )
    elif scale == "large":
        r = rng.randint(72, 100)
        n_spawns = rng.randint(14, 22)
        balls = rng.randint(20, 32)
    else:
        r = rng.randint(52, 68)
        n_spawns = rng.randint(10, 16)
        balls = rng.randint(14, 22)

    return MazeConfig(
        radius=r,
        num_spawns=n_spawns,
        squad_size=rng.choice([5, 5, 10]),
        corridor_width=2,
        room_size=rng.choice([5, 6, 6, 7]),
        room_stride=rng.choice([7, 8, 8, 9]),
        braid_prob=rng.uniform(0.45, 0.68),
        outer_ring_width=rng.uniform(2.4, 3.4),
        mid_ring_width=rng.uniform(1.8, 2.6),
        outer_ring_offset=rng.randint(6, 8),
        mid_ring_frac=rng.uniform(0.46, 0.54),
        exit_radius=rng.choice([1, 2]),
        coin_density=rng.uniform(0.010, 0.024),
        cheese_density=rng.uniform(0.008, 0.016),
        equip_density=rng.uniform(0.0025, 0.006),
        hatch_density=rng.uniform(0.007, 0.014),
        teleport_density=rng.uniform(0.004, 0.009),
        num_balls=balls,
        hide_bag_contents=True,
    )


@dataclass
class GeneratedMaze:
    width: int
    height: int
    cx: int
    cy: int
    radius: int
    grid: np.ndarray                 # uint8 [H, W]
    spawn_zones: List[List[Tuple[int, int]]]
    spawn_id_grid: np.ndarray        # int16 [H, W], -1 if not spawn
    exit_cells: List[Tuple[int, int]]
    dist_to_exit: np.ndarray         # int32 [H, W]
    dist_to_spawn: np.ndarray        # int32 [H, W]
    ring1_mask: np.ndarray           # bool [H, W]
    ring2_mask: np.ndarray           # bool [H, W]
    hatches: List[Tuple[int, int]]
    teleports: List[Tuple[int, int]]
    balls: List[Tuple[int, int, int]]
    coins: Dict[Tuple[int, int], int]
    cheese: Dict[Tuple[int, int], int]
    boots: set
    belts: set
    armors: set
    caps: set
    initial_bags: List[Tuple[int, int, int, int, int, int, int, int]] = field(default_factory=list)


def _bfs_multi(grid: np.ndarray, sources: List[Tuple[int, int]], allow_spawn: bool = True) -> np.ndarray:
    H, W = grid.shape
    dist = np.full((H, W), -1, dtype=np.int32)
    q = []
    for x, y in sources:
        if 0 <= x < W and 0 <= y < H:
            dist[y, x] = 0
            q.append((x, y))
    head = 0
    while head < len(q):
        x, y = q[head]
        head += 1
        d1 = dist[y, x] + 1
        for dx, dy in DIR_VEC:
            nx, ny = x + dx, y + dy
            if 0 <= nx < W and 0 <= ny < H and dist[ny, nx] == -1:
                c = grid[ny, nx]
                if c == CELL_FLOOR or c == CELL_EXIT or (allow_spawn and c == CELL_SPAWN):
                    dist[ny, nx] = d1
                    q.append((nx, ny))
    return dist


def ball_lane(grid, x, y, dx, dy):
    """Contiguous floor on the ball's axis. Unknown cells end the confirmed segment."""
    height, width = grid.shape
    yield x, y
    for sign in (-1, 1):
        nx, ny = x + sign*dx, y + sign*dy
        while 0 <= nx < width and 0 <= ny < height and grid[ny, nx] == CELL_FLOOR:
            yield nx, ny
            nx += sign*dx
            ny += sign*dy


def generate_maze(cfg: MazeConfig, seed: int = 42) -> GeneratedMaze:
    rng = random.Random(seed)
    R = cfg.radius
    size = 2 * R + 7
    cx = cy = R + 3
    grid = np.full((size, size), CELL_VOID, dtype=np.uint8)
    spawn_id_grid = np.full((size, size), -1, dtype=np.int16)

    # 1. Outer circular disk filled with solid walls
    yy, xx = np.ogrid[:size, :size]
    dist_mat = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    grid[dist_mat <= R + 0.5] = CELL_WALL

    # 2. Room-and-2-wide-corridor block maze inside inner circle (matches real server 6x6 rooms + '..' doors!)
    compact = cfg.room_stride == 4
    stride = 4 if compact else max(6, cfg.room_stride)
    offset = 0 if compact else stride // 2
    inner_r = R - cfg.outer_ring_offset - cfg.outer_ring_width + 1.0

    # Grid of logical macro-cells (rooms or corridor hubs)
    gx_min = int(math.floor((cx - inner_r) / stride))
    gx_max = int(math.ceil((cx + inner_r) / stride))
    gy_min = int(math.floor((cy - inner_r) / stride))
    gy_max = int(math.ceil((cy + inner_r) / stride))

    macro_nodes = set()
    for gy in range(gy_min, gy_max + 1):
        for gx in range(gx_min, gx_max + 1):
            rx = gx * stride + offset
            ry = gy * stride + offset
            if 2 <= rx < size - 2 and 2 <= ry < size - 2 and math.hypot(rx - cx, ry - cy) <= inner_r:
                macro_nodes.add((gx, gy))

    # Carve rooms (mix of 5x5..6x6 open rooms and 2-wide corridor junctions, like real server patches!)
    for (gx, gy) in macro_nodes:
        rx = gx * stride + offset
        ry = gy * stride + offset
        if compact:
            # Paired corridor lanes meet at coordinates (4i-1, 4i) in recorded arenas.
            rw = rh = 6 if rng.random() < 0.065 else 2
        else:
            is_room = rng.random() < 0.62
            rw = rng.randint(4, min(cfg.room_size, stride - 2)) if is_room else cfg.corridor_width
            rh = rng.randint(4, min(cfg.room_size, stride - 2)) if is_room else cfg.corridor_width
        x0 = max(2, rx - rw // 2)
        y0 = max(2, ry - rh // 2)
        x1 = min(size - 2, x0 + rw)
        y1 = min(size - 2, y0 + rh)
        for y in range(y0, y1):
            for x in range(x0, x1):
                if dist_mat[y, x] <= inner_r + 1.0:
                    grid[y, x] = CELL_FLOOR

    def _carve_door(n1: Tuple[int, int], n2: Tuple[int, int]) -> None:
        x1 = n1[0] * stride + offset
        y1 = n1[1] * stride + offset
        x2 = n2[0] * stride + offset
        y2 = n2[1] * stride + offset
        cw = cfg.corridor_width
        if x1 == x2:
            ya, yb = min(y1, y2), max(y1, y2)
            for y in range(ya, yb + 1):
                for dx in range(-(cw // 2), (cw + 1) // 2):
                    px = x1 + dx
                    if 1 <= px < size - 1 and 1 <= y < size - 1 and grid[y, px] != CELL_VOID:
                        grid[y, px] = CELL_FLOOR
        else:
            xa, xb = min(x1, x2), max(x1, x2)
            for x in range(xa, xb + 1):
                for dy in range(-(cw // 2), (cw + 1) // 2):
                    py = y1 + dy
                    if 1 <= x < size - 1 and 1 <= py < size - 1 and grid[py, x] != CELL_VOID:
                        grid[py, x] = CELL_FLOOR

    # Spanning tree DFS over macro_nodes so every room is connected via 2-wide corridors
    if macro_nodes:
        start_n = min(macro_nodes, key=lambda n: abs(n[0] * stride + offset - cx) + abs(n[1] * stride + offset - cy))
        vis = {start_n}
        stack = [start_n]
        while stack:
            cur = stack[-1]
            nbs = [(cur[0] + dx, cur[1] + dy) for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0))]
            rng.shuffle(nbs)
            advanced = False
            for nb in nbs:
                if nb in macro_nodes and nb not in vis:
                    vis.add(nb)
                    _carve_door(cur, nb)
                    stack.append(nb)
                    advanced = True
                    break
            if not advanced:
                stack.pop()

        # Braid extra 2-wide doors between adjacent rooms (high tactical loop density)
        for n in macro_nodes:
            for dx, dy in ((1, 0), (0, 1)):
                nb = (n[0] + dx, n[1] + dy)
                if nb in macro_nodes and rng.random() < cfg.braid_prob:
                    _carve_door(n, nb)

    # 3. Carve WIDE outer ring (~6 cells) and WIDE mid ring (~4-5 cells) matching real server ASCII patches!
    r1 = max(12.0, float(R - cfg.outer_ring_offset))
    r2 = max(7.0, float(R * cfg.mid_ring_frac))
    ring1_mask = np.zeros((size, size), dtype=bool)
    ring2_mask = np.zeros((size, size), dtype=bool)

    for y in range(2, size - 2):
        for x in range(2, size - 2):
            d = dist_mat[y, x]
            if abs(d - r1) <= cfg.outer_ring_width:
                grid[y, x] = CELL_FLOOR
                ring1_mask[y, x] = True
            elif abs(d - r2) <= cfg.mid_ring_width:
                grid[y, x] = CELL_FLOOR
                ring2_mask[y, x] = True

    # 4. Carve 2-wide radial spokes connecting outer ring -> mid ring -> center (optional)
    if cfg.carve_spokes:
        num_spokes = max(6, cfg.num_spawns // 2)
        for k in range(num_spokes):
            ang = 2 * math.pi * k / num_spokes + rng.uniform(-0.08, 0.08)
            ca, sa = math.cos(ang), math.sin(ang)
            for step in range(0, int(r1) + 2):
                sx = int(round(cx + ca * step))
                sy = int(round(cy + sa * step))
                for ox, oy in ((0, 0), (1, 0), (0, 1)):
                    px, py = sx + ox, sy + oy
                    if 2 <= px < size - 2 and 2 <= py < size - 2 and grid[py, px] != CELL_VOID:
                        grid[py, px] = CELL_FLOOR

    # 5. Center evacuation hub
    exit_cells: List[Tuple[int, int]] = []
    for dy in range(-cfg.exit_radius - 2, cfg.exit_radius + 3):
        for dx in range(-cfg.exit_radius - 2, cfg.exit_radius + 3):
            nx, ny = cx + dx, cy + dy
            if abs(dx) + abs(dy) <= cfg.exit_radius:
                grid[ny, nx] = CELL_EXIT
                exit_cells.append((nx, ny))
            elif max(abs(dx), abs(dy)) <= cfg.exit_radius + 2:
                grid[ny, nx] = CELL_FLOOR

    # 6. Place spawn pockets along outer perimeter (outside outer ring, connected via 2-cell doorway!)
    spawn_zones: List[List[Tuple[int, int]]] = []
    outer_edge = r1 + cfg.outer_ring_width + 1.2
    for s_idx in range(cfg.num_spawns):
        ang = 2 * math.pi * s_idx / cfg.num_spawns
        ca, sa = math.cos(ang), math.sin(ang)
        scx = int(round(cx + ca * (R - 2.0)))
        scy = int(round(cy + sa * (R - 2.0)))
        candidates = []
        for dy in range(-3, 4):
            for dx in range(-3, 4):
                nx, ny = scx + dx, scy + dy
                if 1 <= nx < size - 1 and 1 <= ny < size - 1 and grid[ny, nx] != CELL_VOID:
                    d = dist_mat[ny, nx]
                    if outer_edge <= d <= R + 0.3 and spawn_id_grid[ny, nx] == -1:
                        candidates.append((abs(dx) + abs(dy), nx, ny))
        candidates.sort()
        zone_cells: List[Tuple[int, int]] = []
        for _, nx, ny in candidates[:12]:
            grid[ny, nx] = CELL_SPAWN
            spawn_id_grid[ny, nx] = s_idx
            zone_cells.append((nx, ny))

        # Carve 2-wide exit doorway from spawn pocket onto outer ring
        for step in range(int(r1), R - 1):
            px = int(round(cx + ca * step))
            py = int(round(cy + sa * step))
            for ox, oy in ((0, 0), (1, 0)):
                qx, qy = px + ox, py + oy
                if 1 <= qx < size - 1 and 1 <= qy < size - 1:
                    if spawn_id_grid[qy, qx] == -1 and grid[qy, qx] == CELL_WALL:
                        grid[qy, qx] = CELL_FLOOR
        if len(zone_cells) >= max(5, cfg.squad_size):
            spawn_zones.append(zone_cells)

    # 7. Distances to exit & spawns
    dist_to_exit = _bfs_multi(grid, exit_cells, allow_spawn=True)
    all_spawn_cells = [c for z in spawn_zones for c in z]
    dist_to_spawn = _bfs_multi(grid, all_spawn_cells, allow_spawn=True)

    walkable = [
        (x, y)
        for y in range(size)
        for x in range(size)
        if grid[y, x] == CELL_FLOOR and dist_to_exit[y, x] >= 0
    ]
    rng.shuffle(walkable)

    # 8. Traps outside safe distance from spawns (and optionally off outer ring!)
    safe_dist = min(TRAP_SAFE_DIST_FROM_SPAWN, max(10, int(R * 0.30)))
    trap_candidates = [
        (x, y) for (x, y) in walkable
        if dist_to_spawn[y, x] > safe_dist
        and dist_to_exit[y, x] > 3
        and (not cfg.traps_exclude_outer_ring or (not ring1_mask[y, x] and dist_mat[y, x] < r1 - cfg.outer_ring_width - 1.5))
    ]
    rng.shuffle(trap_candidates)
    n_hatches = int(len(trap_candidates) * cfg.hatch_density)
    n_teleports = int(len(trap_candidates) * cfg.teleport_density)
    hatches = trap_candidates[:n_hatches]
    teleports = trap_candidates[n_hatches:n_hatches + n_teleports]
    trap_set = set(hatches) | set(teleports)

    # 9. Rolling balls on long straight lines >= 8 cells
    balls: List[Tuple[int, int, int]] = []
    ball_candidates = []
    for x, y in trap_candidates[n_hatches + n_teleports:][:cfg.ball_scan_limit]:
        for d_idx in (0, 1):
            dx, dy = DIR_VEC[d_idx]
            span = 1
            for sgn in (-1, 1):
                k = 1
                while True:
                    nx, ny = x + dx * k * sgn, y + dy * k * sgn
                    if 0 <= nx < size and 0 <= ny < size and grid[ny, nx] == CELL_FLOOR:
                        span += 1
                        k += 1
                    else:
                        break
            if span >= 8:
                ball_candidates.append((x, y, d_idx if rng.random() < 0.5 else (d_idx + 2) % 4))
    rng.shuffle(ball_candidates)
    occupied_lanes = set()
    for bx, by, bd in ball_candidates:
        if len(balls) >= cfg.num_balls:
            break
        lane = set(ball_lane(grid, bx, by, *DIR_VEC[bd]))
        if lane.isdisjoint(trap_set) and lane.isdisjoint(occupied_lanes):
            balls.append((bx, by, bd))
            occupied_lanes.update(lane)

    # 10. Place loot (matches real server: 1-coin pickups, cheese, sparser ground equip)
    coins: Dict[Tuple[int, int], int] = {}
    cheese: Dict[Tuple[int, int], int] = {}
    boots, belts, armors, caps = set(), set(), set(), set()

    loot_cells = [p for p in walkable if p not in trap_set]
    rng.shuffle(loot_cells)
    if cfg.radial_loot_gradient:
        outer_thresh = 0.72 * R
        loot_cells = [
            p for p in loot_cells
            if dist_mat[p[1], p[0]] <= outer_thresh or rng.random() < 0.20
        ]
    idx = 0
    n_total = len(loot_cells)

    n_coins = max(15, int(n_total * cfg.coin_density))
    for p in loot_cells[idx:idx + n_coins]:
        coins[p] = 1  # matches real server [x, y] 1-coin pickups!
    idx += n_coins

    n_cheese = max(10, int(n_total * cfg.cheese_density))
    for p in loot_cells[idx:idx + n_cheese]:
        cheese[p] = 1
    idx += n_cheese

    n_eq = int(n_total * cfg.equip_density) if cfg.equip_density > 0 else 0
    if n_eq > 0:
        n_eq = max(2, n_eq)
        for target_set in (boots, belts, armors, caps):
            for p in loot_cells[idx:idx + n_eq]:
                target_set.add(p)
            idx += n_eq

    initial_bags: List[Tuple[int, int, int, int, int, int, int, int]] = []
    if cfg.initial_bag_density > 0:
        n_bags = max(8, int(n_total * cfg.initial_bag_density))
        for p in loot_cells[idx:idx + n_bags]:
            if cfg.observed_supply:
                # Positive pickup increments with space in the pocket, test-23..43.
                bc = rng.choices(range(8), weights=(154, 35, 14, 4, 2, 1, 2, 2))[0]
                bch = rng.choices(range(3), weights=(216, 5, 5))[0]
            else:
                bc = rng.choice((0, 1, 1, 2, 2, 3))
                bch = rng.choice((0, 0, 1, 1))
            eq_pick = rng.choice(("boots", "belt", "armor", "cap", "none"))
            initial_bags.append((
                p[0], p[1], bc, bch,
                1 if eq_pick == "boots" else 0,
                1 if eq_pick == "belt" else 0,
                1 if eq_pick == "armor" else 0,
                1 if eq_pick == "cap" else 0,
            ))
        idx += n_bags

    return GeneratedMaze(
        width=size,
        height=size,
        cx=cx,
        cy=cy,
        radius=R,
        grid=grid,
        spawn_zones=spawn_zones,
        spawn_id_grid=spawn_id_grid,
        exit_cells=exit_cells,
        dist_to_exit=dist_to_exit,
        dist_to_spawn=dist_to_spawn,
        ring1_mask=ring1_mask,
        ring2_mask=ring2_mask,
        hatches=hatches,
        teleports=teleports,
        balls=balls,
        coins=coins,
        cheese=cheese,
        boots=boots,
        belts=belts,
        armors=armors,
        caps=caps,
        initial_bags=initial_bags,
    )
