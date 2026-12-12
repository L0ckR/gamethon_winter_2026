use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap as StdHashMap, HashSet as StdHashSet};
use std::hash::BuildHasherDefault;
use crate::genome::Rng;

pub type DetHash = BuildHasherDefault<DefaultHasher>;
pub type HashMap<K, V> = StdHashMap<K, V, DetHash>;
pub type HashSet<K> = StdHashSet<K, DetHash>;

pub const CELL_VOID: u8 = 0;
pub const CELL_WALL: u8 = 1;
pub const CELL_FLOOR: u8 = 2;
pub const CELL_SPAWN: u8 = 3;
pub const CELL_EXIT: u8 = 4;

pub const DIR_VEC: [(i32, i32); 4] = [(0, -1), (1, 0), (0, 1), (-1, 0)];
pub const OPP_DIR: [usize; 4] = [2, 3, 0, 1];

pub const SQUAD_SIZE: usize = 7;
pub const MAX_HP: i32 = 100;
pub const BASE_SPEED: i32 = 8;
pub const BOOTS_BONUS: i32 = 2;
pub const BASE_COIN_CAP: i32 = 5;
pub const BASE_CHEESE_CAP: i32 = 2;
pub const BELT_BONUS: i32 = 2;

pub const DASH_BASE_RANGE: i32 = 11;
pub const DASH_BOOST_BONUS: i32 = 3;
pub const DASH_BOOST_COST: i32 = 1;
pub const DASH_COOLDOWN: i32 = 4;

pub const DMG_FRONT: i32 = 20;
pub const DMG_SIDE: i32 = 30;
pub const DMG_BACK: i32 = 50;

pub const CHEESE_HEAL_HP: i32 = 50;
pub const SPAWN_IMMUNITY_TURNS: i32 = 5;
pub const SPAWN_FREE_TURNS: i32 = 10;
pub const SPAWN_DELAY_DMG: i32 = 10;
pub const RESPAWN_WAIT_TURNS: i32 = 5;
pub const RECALL_MAX_ALIVE: usize = 2;
pub const TRAP_DISABLE_TURNS: i32 = 6;
pub const HATCH_DMG: i32 = 50;
pub const TELEPORT_RADIUS: i32 = 10;
pub const BALL_SPEED: i32 = 6;
pub const BALL_DMG: i32 = 75;

pub const SCORE_EVAC_MOUSE: i32 = 1;
pub const SCORE_EVAC_COIN: i32 = 15;
pub const SCORE_KILL: i32 = 1;
pub const FOV_RANGE: i32 = 40;
pub const LOCAL_TEAMS: usize = 25;
pub const ROUND_TURNS: i32 = 900;

#[inline]
pub fn dash_dmg(atk_f: usize, tgt_f: usize) -> i32 {
    if atk_f == tgt_f {
        DMG_BACK
    } else if atk_f == OPP_DIR[tgt_f] {
        DMG_FRONT
    } else {
        DMG_SIDE
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum TrapKind {
    Hatch,
    Teleport,
}

impl TrapKind {
    pub fn rearm_turns(self) -> i32 {
        match self {
            TrapKind::Hatch => 5,
            TrapKind::Teleport => TRAP_DISABLE_TURNS,
        }
    }
}

#[derive(Clone, Copy)]
pub struct StatTrap {
    pub x: i32,
    pub y: i32,
    pub kind: TrapKind,
    pub active_from: i32,
}

#[derive(Clone, Copy)]
pub struct Ball {
    pub x: i32,
    pub y: i32,
    pub facing: usize,
    pub active_from: i32,
}

#[derive(Clone, Copy, Default)]
pub struct LootBag {
    pub x: i32,
    pub y: i32,
    pub coins: i32,
    pub cheese: i32,
    pub boots: i32,
    pub belt: i32,
    pub armor: i32,
    pub cap: i32,
}

#[derive(Clone)]
pub struct MouseState {
    pub id: u32,
    pub team: usize,
    pub x: i32,
    pub y: i32,
    pub facing: usize,
    pub hp: i32,
    pub coins: i32,
    pub cheese: i32,
    pub boots: i32,
    pub belt: i32,
    pub armor: i32,
    pub cap: i32,
    pub dash_cd: i32,
    pub imm: i32,
    pub in_spawn: bool,
    pub alive: bool,
}

impl MouseState {
    #[inline]
    pub fn speed(&self) -> i32 {
        BASE_SPEED + if self.boots > 0 { BOOTS_BONUS } else { 0 }
    }
    #[inline]
    pub fn dash_range(&self) -> i32 {
        DASH_BASE_RANGE + if self.boots > 0 { BOOTS_BONUS } else { 0 }
    }
    #[inline]
    pub fn coin_cap(&self) -> i32 {
        BASE_COIN_CAP + if self.belt > 0 { BELT_BONUS } else { 0 }
    }
    #[inline]
    pub fn cheese_cap(&self) -> i32 {
        BASE_CHEESE_CAP + if self.belt > 0 { BELT_BONUS } else { 0 }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum MoveReason {
    None,
    Wall,
    Spawn,
    Collision,
    Trap,
    Teleport,
    Dead,
    Recalled,
}

#[derive(Clone, Copy)]
pub struct MoveResult {
    pub mouse_id: u32,
    pub steps: usize,
    pub alive: bool,
    pub reason: MoveReason,
    pub x: i32,
    pub y: i32,
}

#[derive(Clone)]
pub struct TeamMetrics {
    pub score: i32,
    pub kills: i32,
    pub total_losses: i32,
    pub evac_mice: i32,
    pub evac_coins: i32,
    pub ball_hits: i32,
    pub caps_spent: i32,
    pub real_ball_deaths: i32,
    pub wall_hits: i32,
    pub coll0_hits: i32,
}

#[derive(Clone)]
pub struct TeamState {
    pub mice: Vec<MouseState>,
    pub spawn_id: usize,
    pub score: i32,
    pub kills: i32,
    pub total_losses: i32,
    pub exp_losses: i32,
    pub exp_start_turn: i32,
    pub respawn_ready_turn: i32,
    pub seq: u32,
    pub last_moves: Vec<MoveResult>,
    pub last_ball_mids: Vec<u32>,
    pub evac_mice: i32,
    pub evac_coins: i32,
    pub ball_hits: i32,
    pub caps_spent: i32,
    pub real_ball_deaths: i32,
    pub wall_hits: i32,
    pub coll0_hits: i32,
}

#[derive(Clone)]
pub struct MouseView {
    pub id: u32,
    pub x: i32,
    pub y: i32,
    pub facing: usize,
    pub hp: i32,
    pub speed: i32,
    pub coins: i32,
    pub cheese: i32,
    pub boots: i32,
    pub belt: i32,
    pub armor: i32,
    pub cap: i32,
    pub dash_cd: i32,
    pub imm: i32,
}

#[derive(Clone)]
pub struct EnemyView {
    pub id: u32,
    pub x: i32,
    pub y: i32,
    pub facing: usize,
    pub hp: i32,
    pub dash_cd: i32,
    pub imm: i32,
    pub coins: i32,
    pub boots: i32,
    pub belt: i32,
    pub armor: i32,
    pub cap: i32,
    pub cheese: i32,
    pub seen_by: Vec<u32>,
}

#[derive(Clone)]
pub struct TrapView {
    pub x: i32,
    pub y: i32,
    pub kind: TrapKind,
    pub facing: usize,
    pub is_ball: bool,
    pub active: bool,
}

#[derive(Clone)]
pub struct BagView {
    pub x: i32,
    pub y: i32,
    pub coins: i32,
}

#[derive(Clone)]
pub struct Obs {
    pub turn_no: i32,
    pub max_turns: i32,
    pub size: i32,
    pub mice: Vec<MouseView>,
    pub enemies: Vec<EnemyView>,
    pub cells: Vec<(i32, i32)>,
    pub walls: Vec<(i32, i32)>,
    pub exits: Vec<(i32, i32)>,
    pub traps: Vec<TrapView>,
    pub coins: Vec<(i32, i32, i32)>,
    pub cheese: Vec<(i32, i32)>,
    pub boots: Vec<(i32, i32)>,
    pub belts: Vec<(i32, i32)>,
    pub armors: Vec<(i32, i32)>,
    pub caps: Vec<(i32, i32)>,
    pub bags: Vec<BagView>,
    pub moves: Vec<MoveResult>,
}

#[derive(Clone)]
pub struct MouseCmd {
    pub id: u32,
    pub path: Vec<(i32, i32)>,
    pub target: Option<u32>,
    pub boost: bool,
    pub heal: i32,
    pub facing: Option<usize>,
}

#[derive(Clone, Default)]
pub struct TeamCmd {
    pub recall: bool,
    pub mice: Vec<MouseCmd>,
}

pub struct Maze {
    pub size: i32,
    pub cx: i32,
    pub cy: i32,
    pub radius: i32,
    pub grid: Vec<u8>,
    pub spawn_id: Vec<i16>,
    pub spawn_zones: Vec<Vec<(i32, i32)>>,
    pub exit_cells: Vec<(i32, i32)>,
    pub floor_cells: Vec<(i32, i32)>,
}

fn bfs_multi(grid: &[u8], size: i32, sources: &[(i32, i32)], allow_spawn: bool) -> Vec<i32> {
    let n = (size * size) as usize;
    let mut dist = vec![-1i32; n];
    let mut q = Vec::with_capacity(n / 4);
    for &(x, y) in sources {
        if x >= 0 && x < size && y >= 0 && y < size {
            let idx = (y * size + x) as usize;
            if dist[idx] == -1 {
                dist[idx] = 0;
                q.push((x, y));
            }
        }
    }
    let mut head = 0;
    while head < q.len() {
        let (x, y) = q[head];
        head += 1;
        let d1 = dist[(y * size + x) as usize] + 1;
        for &(dx, dy) in &DIR_VEC {
            let nx = x + dx;
            let ny = y + dy;
            if nx >= 0 && nx < size && ny >= 0 && ny < size {
                let idx = (ny * size + nx) as usize;
                if dist[idx] == -1 {
                    let c = grid[idx];
                    if c == CELL_FLOOR || c == CELL_EXIT || (allow_spawn && c == CELL_SPAWN) {
                        dist[idx] = d1;
                        q.push((nx, ny));
                    }
                }
            }
        }
    }
    dist
}

pub struct WorldSim {
    pub rng: Rng,
    pub turn_no: i32,
    pub max_turns: i32,
    pub maze: Maze,
    pub teams: Vec<TeamState>,
    pub traps: HashMap<usize, StatTrap>,
    pub balls: Vec<Ball>,
    pub coins: HashMap<usize, i32>,
    pub cheese: HashMap<usize, i32>,
    pub boots: HashMap<usize, bool>,
    pub belts: HashMap<usize, bool>,
    pub armors: HashMap<usize, bool>,
    pub caps: HashMap<usize, bool>,
    pub bags: HashMap<usize, LootBag>,
    coin_density: f64,
    replenish_interval: i32,
    replenish_frac: f64,
    // Reusable FOV buffers to eliminate heap churn
    mouse_occ: Vec<u8>,
    vis_stamp: Vec<u32>,
    stamp_gen: u32,
}

impl WorldSim {
    pub fn new(seed: u64, num_teams: usize, max_turns: i32) -> Self {
        let mut rng = Rng::new(seed);
        let r_val: i32 = 408;
        let size = 2 * r_val + 7; // 823
        let cx = r_val + 3;
        let cy = r_val + 3;
        let n = (size * size) as usize;

        let mut grid = vec![CELL_VOID; n];
        let mut spawn_id = vec![-1i16; n];
        let mut dist_f = vec![0.0f64; n];

        let rf = r_val as f64;
        for y in 0..size {
            let dy = (y - cy) as f64;
            for x in 0..size {
                let dx = (x - cx) as f64;
                let d = (dx * dx + dy * dy).sqrt();
                let idx = (y * size + x) as usize;
                dist_f[idx] = d;
                if d <= rf + 0.5 {
                    grid[idx] = CELL_WALL;
                }
            }
        }

        // Room & 2-wide corridor block maze matching server_calibrated_full
        let stride = rng.range_i32(7, 9);
        let room_size = rng.range_i32(5, 7);
        let braid_prob = rng.range_f64(0.42, 0.62);
        let outer_ring_width = rng.range_f64(2.0, 2.6);
        let mid_ring_width = rng.range_f64(0.0, 1.5);
        let outer_ring_offset = rng.range_i32(14, 18) as f64;
        let mid_ring_frac = rng.range_f64(0.45, 0.55);
        let exit_radius = if rng.f64() < 0.5 { 2 } else { 3 };
        let coin_density = rng.range_f64(0.008, 0.015);
        let cheese_density = rng.range_f64(0.008, 0.014);
        let hatch_density = rng.range_f64(0.007, 0.011);
        let teleport_density = rng.range_f64(0.014, 0.022);
        let num_balls = rng.range_i32(160, 230) as usize;
        let bag_density = rng.range_f64(0.0012, 0.0020);
        let num_spawns = 36usize;

        let inner_r = rf - outer_ring_offset - outer_ring_width + 1.0;
        let gx_min = ((cx as f64 - inner_r) / stride as f64).floor() as i32;
        let gx_max = ((cx as f64 + inner_r) / stride as f64).ceil() as i32;
        let gy_min = ((cy as f64 - inner_r) / stride as f64).floor() as i32;
        let gy_max = ((cy as f64 + inner_r) / stride as f64).ceil() as i32;

        let gw = (gx_max - gx_min + 1) as usize;
        let gh = (gy_max - gy_min + 1) as usize;
        let mut is_macro = vec![false; gw * gh];
        let mut nodes = Vec::new();
        for gy in gy_min..=gy_max {
            for gx in gx_min..=gx_max {
                let rx = gx * stride + stride / 2;
                let ry = gy * stride + stride / 2;
                if rx >= 2 && rx < size - 2 && ry >= 2 && ry < size - 2 {
                    let d = (((rx - cx) * (rx - cx) + (ry - cy) * (ry - cy)) as f64).sqrt();
                    if d <= inner_r {
                        is_macro[((gy - gy_min) as usize) * gw + ((gx - gx_min) as usize)] = true;
                        nodes.push((gx, gy));
                    }
                }
            }
        }

        for &(gx, gy) in &nodes {
            let rx = gx * stride + stride / 2;
            let ry = gy * stride + stride / 2;
            let is_room = rng.f64() < 0.62;
            let max_r = room_size.min(stride - 2);
            let rw = if is_room { rng.range_i32(4, max_r) } else { 2 };
            let rh = if is_room { rng.range_i32(4, max_r) } else { 2 };
            let x0 = (rx - rw / 2).max(2);
            let y0 = (ry - rh / 2).max(2);
            let x1 = (x0 + rw).min(size - 2);
            let y1 = (y0 + rh).min(size - 2);
            for y in y0..y1 {
                for x in x0..x1 {
                    let idx = (y * size + x) as usize;
                    if dist_f[idx] <= inner_r + 1.0 {
                        grid[idx] = CELL_FLOOR;
                    }
                }
            }
        }

        let carve_door = |grid: &mut [u8], n1: (i32, i32), n2: (i32, i32)| {
            let x1 = n1.0 * stride + stride / 2;
            let y1 = n1.1 * stride + stride / 2;
            let x2 = n2.0 * stride + stride / 2;
            let y2 = n2.1 * stride + stride / 2;
            if x1 == x2 {
                for y in y1.min(y2)..=y1.max(y2) {
                    for dx in -1..=0 {
                        let px = x1 + dx;
                        if px >= 1 && px < size - 1 && y >= 1 && y < size - 1 {
                            let idx = (y * size + px) as usize;
                            if grid[idx] != CELL_VOID {
                                grid[idx] = CELL_FLOOR;
                            }
                        }
                    }
                }
            } else {
                for x in x1.min(x2)..=x1.max(x2) {
                    for dy in -1..=0 {
                        let py = y1 + dy;
                        if x >= 1 && x < size - 1 && py >= 1 && py < size - 1 {
                            let idx = (py * size + x) as usize;
                            if grid[idx] != CELL_VOID {
                                grid[idx] = CELL_FLOOR;
                            }
                        }
                    }
                }
            }
        };

        if !nodes.is_empty() {
            let start_n = *nodes
                .iter()
                .min_by_key(|&&(gx, gy)| (gx * stride + stride / 2 - cx).abs() + (gy * stride + stride / 2 - cy).abs())
                .unwrap();
            let mut vis = vec![false; gw * gh];
            vis[((start_n.1 - gy_min) as usize) * gw + ((start_n.0 - gx_min) as usize)] = true;
            let mut stack = vec![start_n];
            let mut dirs = DIR_VEC;
            while let Some(&cur) = stack.last() {
                rng.shuffle(&mut dirs);
                let mut adv = false;
                for &(dx, dy) in &dirs {
                    let nx = cur.0 + dx;
                    let ny = cur.1 + dy;
                    if nx >= gx_min && nx <= gx_max && ny >= gy_min && ny <= gy_max {
                        let gi = ((ny - gy_min) as usize) * gw + ((nx - gx_min) as usize);
                        if is_macro[gi] && !vis[gi] {
                            vis[gi] = true;
                            carve_door(&mut grid, cur, (nx, ny));
                            stack.push((nx, ny));
                            adv = true;
                            break;
                        }
                    }
                }
                if !adv {
                    stack.pop();
                }
            }
            for &nd in &nodes {
                for &(dx, dy) in &[(1, 0), (0, 1)] {
                    let nx = nd.0 + dx;
                    let ny = nd.1 + dy;
                    if nx <= gx_max && ny <= gy_max {
                        let gi = ((ny - gy_min) as usize) * gw + ((nx - gx_min) as usize);
                        if is_macro[gi] && rng.f64() < braid_prob {
                            carve_door(&mut grid, nd, (nx, ny));
                        }
                    }
                }
            }
        }

        // Wide outer & mid rings
        let r1 = (rf - outer_ring_offset).max(12.0);
        let r2 = (rf * mid_ring_frac).max(7.0);
        let mut ring1_mask = vec![false; n];
        for y in 2..(size - 2) {
            for x in 2..(size - 2) {
                let idx = (y * size + x) as usize;
                let d = dist_f[idx];
                if (d - r1).abs() <= outer_ring_width {
                    grid[idx] = CELL_FLOOR;
                    ring1_mask[idx] = true;
                } else if (d - r2).abs() <= mid_ring_width {
                    grid[idx] = CELL_FLOOR;
                }
            }
        }

        // Radial spokes connecting rings -> center
        let num_spokes = (num_spawns / 2).max(6);
        for k in 0..num_spokes {
            let ang = std::f64::consts::TAU * (k as f64) / (num_spokes as f64) + rng.range_f64(-0.08, 0.08);
            let (ca, sa) = (ang.cos(), ang.sin());
            for step in 0..=(r1 as i32 + 1) {
                let sx = (cx as f64 + ca * (step as f64)).round() as i32;
                let sy = (cy as f64 + sa * (step as f64)).round() as i32;
                for &(ox, oy) in &[(0, 0), (1, 0), (0, 1)] {
                    let px = sx + ox;
                    let py = sy + oy;
                    if px >= 2 && px < size - 2 && py >= 2 && py < size - 2 {
                        let idx = (py * size + px) as usize;
                        if grid[idx] != CELL_VOID {
                            grid[idx] = CELL_FLOOR;
                        }
                    }
                }
            }
        }

        // Center evacuation hub
        let mut exit_cells = Vec::new();
        for dy in (-exit_radius - 2)..=(exit_radius + 2) {
            for dx in (-exit_radius - 2)..=(exit_radius + 2) {
                let nx = cx + dx;
                let ny = cy + dy;
                let idx = (ny * size + nx) as usize;
                if dx.abs() + dy.abs() <= exit_radius {
                    grid[idx] = CELL_EXIT;
                    exit_cells.push((nx, ny));
                } else if dx.abs().max(dy.abs()) <= exit_radius + 2 {
                    grid[idx] = CELL_FLOOR;
                }
            }
        }

        // Spawn pockets along outer perimeter
        let mut spawn_zones = Vec::new();
        let outer_edge = r1 + outer_ring_width + 1.2;
        for s_idx in 0..num_spawns {
            let ang = std::f64::consts::TAU * (s_idx as f64) / (num_spawns as f64);
            let (ca, sa) = (ang.cos(), ang.sin());
            let scx = (cx as f64 + ca * (rf - 2.0)).round() as i32;
            let scy = (cy as f64 + sa * (rf - 2.0)).round() as i32;
            let mut cands = Vec::new();
            for dy in -3..=3 {
                for dx in -3..=3 {
                    let nx = scx + dx;
                    let ny = scy + dy;
                    if nx >= 1 && nx < size - 1 && ny >= 1 && ny < size - 1 {
                        let idx = (ny * size + nx) as usize;
                        if grid[idx] != CELL_VOID && dist_f[idx] >= outer_edge && dist_f[idx] <= rf + 0.3 && spawn_id[idx] == -1 {
                            cands.push((dx.abs() + dy.abs(), nx, ny));
                        }
                    }
                }
            }
            cands.sort_unstable();
            let mut zcells = Vec::new();
            for &(_, nx, ny) in cands.iter().take(12) {
                let idx = (ny * size + nx) as usize;
                grid[idx] = CELL_SPAWN;
                spawn_id[idx] = s_idx as i16;
                zcells.push((nx, ny));
            }
            for step in (r1 as i32)..(r_val - 1) {
                let px = (cx as f64 + ca * (step as f64)).round() as i32;
                let py = (cy as f64 + sa * (step as f64)).round() as i32;
                for ox in 0..=1 {
                    let qx = px + ox;
                    let qy = py;
                    if qx >= 1 && qx < size - 1 && qy >= 1 && qy < size - 1 {
                        let idx = (qy * size + qx) as usize;
                        if spawn_id[idx] == -1 && grid[idx] == CELL_WALL {
                            grid[idx] = CELL_FLOOR;
                        }
                    }
                }
            }
            if zcells.len() >= SQUAD_SIZE {
                spawn_zones.push(zcells);
            }
        }

        let dist_to_exit = bfs_multi(&grid, size, &exit_cells, true);
        let all_spawns: Vec<(i32, i32)> = spawn_zones.iter().flat_map(|z| z.iter().copied()).collect();
        let dist_to_spawn = bfs_multi(&grid, size, &all_spawns, true);

        let mut walkable = Vec::new();
        for y in 0..size {
            for x in 0..size {
                let idx = (y * size + x) as usize;
                if grid[idx] == CELL_FLOOR && dist_to_exit[idx] >= 0 {
                    walkable.push((x, y));
                }
            }
        }
        rng.shuffle(&mut walkable);

        let safe_dist = ((rf * 0.30) as i32).clamp(10, 18);
        let mut trap_cands: Vec<(i32, i32)> = walkable
            .iter()
            .copied()
            .filter(|&(x, y)| {
                let idx = (y * size + x) as usize;
                dist_to_spawn[idx] > safe_dist && dist_to_exit[idx] > 3 && !ring1_mask[idx]
            })
            .collect();
        rng.shuffle(&mut trap_cands);

        let n_hatches = (trap_cands.len() as f64 * hatch_density) as usize;
        let n_teleports = (trap_cands.len() as f64 * teleport_density) as usize;
        let mut traps = HashMap::with_capacity_and_hasher(n_hatches + n_teleports, DetHash::default());
        for &(x, y) in trap_cands.iter().take(n_hatches) {
            traps.insert((y * size + x) as usize, StatTrap { x, y, kind: TrapKind::Hatch, active_from: 0 });
        }
        for &(x, y) in trap_cands.iter().skip(n_hatches).take(n_teleports) {
            traps.insert((y * size + x) as usize, StatTrap { x, y, kind: TrapKind::Teleport, active_from: 0 });
        }

        // Balls on straight corridors >= 8 cells
        let mut ball_cands = Vec::new();
        for &(x, y) in trap_cands.iter().skip(n_hatches + n_teleports).take(4000) {
            for d_idx in 0..2usize {
                let (dx, dy) = DIR_VEC[d_idx];
                let mut span = 1;
                let origin = y * size + x;
                let (mut lo, mut hi) = (origin, origin);
                for sgn in [-1, 1] {
                    let mut k = 1;
                    loop {
                        let nx = x + dx * k * sgn;
                        let ny = y + dy * k * sgn;
                        if nx >= 0 && nx < size && ny >= 0 && ny < size && grid[(ny * size + nx) as usize] == CELL_FLOOR {
                            span += 1;
                            lo = lo.min(ny * size + nx);
                            hi = hi.max(ny * size + nx);
                            k += 1;
                        } else {
                            break;
                        }
                    }
                }
                if span >= 8 {
                    let bd = if rng.f64() < 0.5 { d_idx } else { (d_idx + 2) % 4 };
                    ball_cands.push((x, y, bd, lo, hi));
                }
            }
        }
        rng.shuffle(&mut ball_cands);
        let mut balls = Vec::with_capacity(num_balls);
        let mut on_ball_lane = vec![false; grid.len()];
        for &(bx, by, bd, lo, hi) in &ball_cands {
            if balls.len() >= num_balls {
                break;
            }
            let stride = if DIR_VEC[bd].0 == 0 { size as usize } else { 1 };
            let lane = (lo as usize..=hi as usize).step_by(stride);
            if lane.clone().all(|i| !on_ball_lane[i] && !traps.contains_key(&i)) {
                for i in lane { on_ball_lane[i] = true; }
                balls.push(Ball { x: bx, y: by, facing: bd, active_from: 0 });
            }
        }

        // Place loot
        let outer_thresh = 0.72 * rf;
        let mut loot_cells: Vec<(i32, i32)> = walkable
            .iter()
            .copied()
            .filter(|&(x, y)| {
                let idx = (y * size + x) as usize;
                !traps.contains_key(&idx) && (dist_f[idx] <= outer_thresh || rng.f64() < 0.20)
            })
            .collect();
        rng.shuffle(&mut loot_cells);

        let n_tot = loot_cells.len();
        let n_coins = ((n_tot as f64 * coin_density) as usize).max(15).min(n_tot);
        let n_cheese = ((n_tot as f64 * cheese_density) as usize).max(10).min(n_tot - n_coins);
        let n_bags = ((n_tot as f64 * bag_density) as usize).max(8).min(n_tot - n_coins - n_cheese);

        let mut coins = HashMap::with_capacity_and_hasher(n_coins, DetHash::default());
        let mut cheese = HashMap::with_capacity_and_hasher(n_cheese, DetHash::default());
        let mut bags = HashMap::with_capacity_and_hasher(n_bags, DetHash::default());

        let mut li = 0;
        for &(x, y) in &loot_cells[li..li + n_coins] {
            coins.insert((y * size + x) as usize, 1);
        }
        li += n_coins;
        for &(x, y) in &loot_cells[li..li + n_cheese] {
            cheese.insert((y * size + x) as usize, 1);
        }
        li += n_cheese;
        for &(x, y) in &loot_cells[li..li + n_bags] {
            let bc = [0, 1, 1, 2, 2, 3][rng.usize(6)];
            let bch = [0, 0, 1, 1][rng.usize(4)];
            let eq = rng.usize(5);
            bags.insert((y * size + x) as usize, LootBag {
                x, y, coins: bc, cheese: bch,
                boots: if eq == 0 { 1 } else { 0 },
                belt: if eq == 1 { 1 } else { 0 },
                armor: if eq == 2 { 1 } else { 0 },
                cap: if eq == 3 { 1 } else { 0 },
            });
        }

        let mut spawn_indices: Vec<usize> = (0..spawn_zones.len()).collect();
        rng.shuffle(&mut spawn_indices);
        let mut teams = Vec::with_capacity(num_teams);
        for tid in 0..num_teams {
            let sid = spawn_indices[tid % spawn_zones.len()];
            teams.push(TeamState {
                mice: Vec::with_capacity(SQUAD_SIZE),
                spawn_id: sid,
                score: 0,
                kills: 0,
                total_losses: 0,
                exp_losses: 0,
                exp_start_turn: 0,
                respawn_ready_turn: 0,
                seq: 0,
                last_moves: Vec::new(),
                last_ball_mids: Vec::new(),
                evac_mice: 0,
                evac_coins: 0,
                ball_hits: 0,
                caps_spent: 0,
                real_ball_deaths: 0,
                wall_hits: 0,
                coll0_hits: 0,
            });
        }

        let mut sim = Self {
            rng,
            turn_no: 0,
            max_turns,
            maze: Maze {
                size,
                cx,
                cy,
                radius: r_val,
                grid,
                spawn_id,
                spawn_zones,
                exit_cells,
                floor_cells: walkable,
            },
            teams,
            traps,
            balls,
            coins,
            cheese,
            boots: HashMap::default(),
            belts: HashMap::default(),
            armors: HashMap::default(),
            caps: HashMap::default(),
            bags,
            coin_density,
            replenish_interval: 150,
            replenish_frac: 0.15,
            mouse_occ: vec![0u8; n],
            vis_stamp: vec![0u32; n],
            stamp_gen: 0,
        };

        for tid in 0..num_teams {
            sim.try_spawn_team(tid);
        }
        sim
    }

    fn try_spawn_team(&mut self, tid: usize) {
        let sid = self.teams[tid].spawn_id;
        let zone = &self.maze.spawn_zones[sid];
        let mut occ = Vec::new();
        for t in &self.teams {
            for m in &t.mice {
                if m.alive {
                    occ.push((m.x, m.y));
                }
            }
        }
        let mut free: Vec<(i32, i32)> = zone.iter().copied().filter(|p| !occ.contains(p)).collect();
        self.rng.shuffle(&mut free);
        if free.len() < SQUAD_SIZE {
            return;
        }
        self.teams[tid].mice.clear();
        self.teams[tid].exp_losses = 0;
        self.teams[tid].exp_start_turn = self.turn_no;
        self.teams[tid].respawn_ready_turn = -1;
        let facing = self.rng.usize(4);
        for &(x, y) in free.iter().take(SQUAD_SIZE) {
            self.teams[tid].seq += 1;
            let mid = (tid as u32) * 1000 + self.teams[tid].seq;
            self.teams[tid].mice.push(MouseState {
                id: mid,
                team: tid,
                x,
                y,
                facing,
                hp: MAX_HP,
                coins: 0,
                cheese: 0,
                boots: 0,
                belt: 0,
                armor: 0,
                cap: 0,
                dash_cd: 0,
                imm: 0,
                in_spawn: true,
                alive: true,
            });
        }
    }

    #[inline]
    fn ray_clear(&self, ox: i32, oy: i32, tx: i32, ty: i32) -> bool {
        let size = self.maze.size;
        let dx = tx - ox;
        let dy = ty - oy;
        if dx == 0 && dy == 0 {
            return true;
        }
        let sx = dx.signum();
        let sy = dy.signum();
        let adx = dx.abs();
        let ady = dy.abs();

        let is_opaque = |x: i32, y: i32| -> bool {
            let idx = (y * size + x) as usize;
            let c = self.maze.grid[idx];
            c == CELL_WALL || c == CELL_VOID || self.mouse_occ[idx] != 0
        };

        if adx == 0 {
            let mut y = oy + sy;
            while y != ty {
                if is_opaque(ox, y) {
                    return false;
                }
                y += sy;
            }
            return true;
        }
        if ady == 0 {
            let mut x = ox + sx;
            while x != tx {
                if is_opaque(x, oy) {
                    return false;
                }
                x += sx;
            }
            return true;
        }
        let mut t_max_x = ady;
        let mut t_max_y = adx;
        let t_delta_x = 2 * ady;
        let t_delta_y = 2 * adx;
        let mut cx = ox;
        let mut cy = oy;
        while cx != tx || cy != ty {
            if t_max_x < t_max_y {
                cx += sx;
                t_max_x += t_delta_x;
            } else if t_max_y < t_max_x {
                cy += sy;
                t_max_y += t_delta_y;
            } else {
                cx += sx;
                cy += sy;
                t_max_x += t_delta_x;
                t_max_y += t_delta_y;
            }
            if cx == tx && cy == ty {
                return true;
            }
            if is_opaque(cx, cy) {
                return false;
            }
        }
        true
    }

    pub fn refresh_mouse_occ(&mut self) {
        self.mouse_occ.fill(0);
        let size = self.maze.size;
        for t in &self.teams {
            for m in &t.mice {
                if m.alive {
                    self.mouse_occ[(m.y * size + m.x) as usize] = 1;
                }
            }
        }
    }

    pub fn build_obs(&mut self, tid: usize, collect_full_cells: bool) -> Obs {
        let size = self.maze.size;
        let alive_own: Vec<MouseState> = self.teams[tid].mice.iter().filter(|m| m.alive).cloned().collect();
        self.stamp_gen = self.stamp_gen.wrapping_add(1).max(1);
        let gen = self.stamp_gen;

        let mut cells = Vec::new();
        let mut walls = Vec::new();
        let mut exits = Vec::new();

        // Track per-mouse FOV origins for corner-peek too
        let mut origins: Vec<(u32, i32, i32, usize, Option<(i32, i32)>)> = Vec::with_capacity(alive_own.len());
        for m in &alive_own {
            let (fdx, fdy) = DIR_VEC[m.facing];
            let (ldx, ldy) = if m.facing == 0 { (-1, 0) } else if m.facing == 1 { (0, -1) } else if m.facing == 2 { (1, 0) } else { (0, 1) };
            let (rdx, rdy) = (-ldx, -ldy);
            let nx = m.x + fdx;
            let ny = m.y + fdy;
            let mut peek = None;
            if nx >= 0 && nx < size && ny >= 0 && ny < size {
                let nc = self.maze.grid[(ny * size + nx) as usize];
                if nc != CELL_WALL && nc != CELL_VOID {
                    let has_l = {
                        let lx = m.x + ldx;
                        let ly = m.y + ldy;
                        lx >= 0 && lx < size && ly >= 0 && ly < size && self.maze.grid[(ly * size + lx) as usize] == CELL_WALL
                    };
                    let has_r = {
                        let rx = m.x + rdx;
                        let ry = m.y + rdy;
                        rx >= 0 && rx < size && ry >= 0 && ry < size && self.maze.grid[(ry * size + rx) as usize] == CELL_WALL
                    };
                    if has_l || has_r {
                        peek = Some((nx, ny));
                    }
                }
            }
            origins.push((m.id, m.x, m.y, m.facing, peek));
        }

        if collect_full_cells {
            for &(_, ox, oy, fdir, peek) in &origins {
                self.mouse_occ[(oy * size + ox) as usize] = 0;
                let mut check_from = |fx: i32, fy: i32| {
                    let (fdx, fdy) = DIR_VEC[fdir];
                    let x0 = if fdx == 1 { fx } else { (fx - FOV_RANGE).max(0) };
                    let x1 = if fdx == -1 { fx } else { (fx + FOV_RANGE).min(size - 1) };
                    let y0 = if fdy == 1 { fy } else { (fy - FOV_RANGE).max(0) };
                    let y1 = if fdy == -1 { fy } else { (fy + FOV_RANGE).min(size - 1) };
                    for y in y0..=y1 {
                        for x in x0..=x1 {
                            let idx = (y * size + x) as usize;
                            if self.vis_stamp[idx] == gen {
                                continue;
                            }
                            let c = self.maze.grid[idx];
                            if c == CELL_VOID {
                                continue;
                            }
                            if self.ray_clear(fx, fy, x, y) {
                                self.vis_stamp[idx] = gen;
                                match c {
                                    CELL_WALL => walls.push((x, y)),
                                    CELL_EXIT => {
                                        exits.push((x, y));
                                        cells.push((x, y));
                                    }
                                    _ => cells.push((x, y)),
                                }
                            }
                        }
                    }
                };
                check_from(ox, oy);
                if let Some((px, py)) = peek {
                    check_from(px, py);
                }
                self.mouse_occ[(oy * size + ox) as usize] = 1;
            }
        }

        let can_see = |sim: &mut WorldSim, tx: i32, ty: i32| -> bool {
            if collect_full_cells {
                return sim.vis_stamp[(ty * size + tx) as usize] == gen;
            }
            for &(_, ox, oy, fdir, peek) in &origins {
                let (fdx, fdy) = DIR_VEC[fdir];
                if (tx - ox).abs() <= FOV_RANGE && (ty - oy).abs() <= FOV_RANGE && (tx - ox) * fdx + (ty - oy) * fdy >= 0 {
                    sim.mouse_occ[(oy * size + ox) as usize] = 0;
                    let ok = sim.ray_clear(ox, oy, tx, ty);
                    sim.mouse_occ[(oy * size + ox) as usize] = 1;
                    if ok {
                        return true;
                    }
                }
                if let Some((px, py)) = peek {
                    if (tx - px).abs() <= FOV_RANGE && (ty - py).abs() <= FOV_RANGE && (tx - px) * fdx + (ty - py) * fdy >= 0 {
                        sim.mouse_occ[(oy * size + ox) as usize] = 0;
                        let ok = sim.ray_clear(px, py, tx, ty);
                        sim.mouse_occ[(oy * size + ox) as usize] = 1;
                        if ok {
                            return true;
                        }
                    }
                }
            }
            false
        };

        let mut enemies = Vec::new();
        for (etid, team) in self.teams.iter().enumerate() {
            if etid == tid {
                continue;
            }
            for em in &team.mice {
                if !em.alive {
                    continue;
                }
                let mut seen_by = Vec::new();
                for &(mid, ox, oy, fdir, peek) in &origins {
                    if (em.x - ox).abs() <= FOV_RANGE && (em.y - oy).abs() <= FOV_RANGE {
                        let (fdx, fdy) = DIR_VEC[fdir];
                        let mut ok = (em.x - ox) * fdx + (em.y - oy) * fdy >= 0;
                        if ok {
                            self.mouse_occ[(oy * size + ox) as usize] = 0;
                            ok = self.ray_clear(ox, oy, em.x, em.y);
                            self.mouse_occ[(oy * size + ox) as usize] = 1;
                        }
                        if !ok {
                            if let Some((px, py)) = peek {
                                if (em.x - px).abs() <= FOV_RANGE && (em.y - py).abs() <= FOV_RANGE && (em.x - px) * fdx + (em.y - py) * fdy >= 0 {
                                    self.mouse_occ[(oy * size + ox) as usize] = 0;
                                    ok = self.ray_clear(px, py, em.x, em.y);
                                    self.mouse_occ[(oy * size + ox) as usize] = 1;
                                }
                            }
                        }
                        if ok {
                            seen_by.push(mid);
                        }
                    }
                }
                if !seen_by.is_empty() {
                    enemies.push(EnemyView {
                        id: em.id,
                        x: em.x,
                        y: em.y,
                        facing: em.facing,
                        hp: em.hp,
                        dash_cd: em.dash_cd,
                        imm: em.imm,
                        coins: em.coins,
                        boots: em.boots,
                        belt: em.belt,
                        armor: em.armor,
                        cap: em.cap,
                        cheese: em.cheese,
                        seen_by,
                    });
                }
            }
        }

        // Real server & Python sim/engine.py NEVER expose stationary hatches/teleports in obs.traps — ONLY rolling balls!
        let mut traps_v = Vec::new();
        let balls_copy = self.balls.clone();
        for b in balls_copy {
            if can_see(self, b.x, b.y) {
                traps_v.push(TrapView {
                    x: b.x,
                    y: b.y,
                    kind: TrapKind::Hatch,
                    facing: b.facing,
                    is_ball: true,
                    active: self.turn_no >= b.active_from,
                });
            }
        }

        let mut coins_v = Vec::new();
        let mut cheese_v = Vec::new();
        let mut boots_v = Vec::new();
        let mut belts_v = Vec::new();
        let mut armors_v = Vec::new();
        let mut caps_v = Vec::new();
        let mut bags_v = Vec::new();

        let keys_c: Vec<(usize, i32)> = self.coins.iter().map(|(&k, &v)| (k, v)).collect();
        for (idx, amt) in keys_c {
            let (x, y) = ((idx as i32) % size, (idx as i32) / size);
            if can_see(self, x, y) {
                coins_v.push((x, y, amt));
            }
        }
        let keys_ch: Vec<usize> = self.cheese.keys().copied().collect();
        for idx in keys_ch {
            let (x, y) = ((idx as i32) % size, (idx as i32) / size);
            if can_see(self, x, y) {
                cheese_v.push((x, y));
            }
        }
        let keys_bags: Vec<(usize, LootBag)> = self.bags.iter().map(|(&k, &v)| (k, v)).collect();
        for (_, bg) in keys_bags {
            if can_see(self, bg.x, bg.y) {
                bags_v.push(BagView { x: bg.x, y: bg.y, coins: bg.coins });
            }
        }
        if collect_full_cells {
            for &idx in self.boots.keys() {
                if self.vis_stamp[idx] == gen { boots_v.push(((idx as i32) % size, (idx as i32) / size)); }
            }
            for &idx in self.belts.keys() {
                if self.vis_stamp[idx] == gen { belts_v.push(((idx as i32) % size, (idx as i32) / size)); }
            }
            for &idx in self.armors.keys() {
                if self.vis_stamp[idx] == gen { armors_v.push(((idx as i32) % size, (idx as i32) / size)); }
            }
            for &idx in self.caps.keys() {
                if self.vis_stamp[idx] == gen { caps_v.push(((idx as i32) % size, (idx as i32) / size)); }
            }
        }

        let mice_v = alive_own
            .iter()
            .map(|m| MouseView {
                id: m.id, x: m.x, y: m.y, facing: m.facing, hp: m.hp, speed: m.speed(),
                coins: m.coins, cheese: m.cheese, boots: m.boots, belt: m.belt,
                armor: m.armor, cap: m.cap, dash_cd: m.dash_cd, imm: m.imm,
            })
            .collect();

        Obs {
            turn_no: self.turn_no,
            max_turns: self.max_turns,
            size,
            mice: mice_v,
            enemies,
            cells,
            walls,
            exits,
            traps: traps_v,
            coins: coins_v,
            cheese: cheese_v,
            boots: boots_v,
            belts: belts_v,
            armors: armors_v,
            caps: caps_v,
            bags: bags_v,
            moves: self.teams[tid].last_moves.clone(),
        }
    }

    fn drop_bag(&mut self, m: &MouseState) {
        if m.coins == 0 && m.cheese == 0 && m.boots == 0 && m.belt == 0 && m.armor == 0 && m.cap == 0 {
            return;
        }
        let idx = (m.y * self.maze.size + m.x) as usize;
        let entry = self.bags.entry(idx).or_insert(LootBag { x: m.x, y: m.y, ..Default::default() });
        entry.coins += m.coins;
        entry.cheese += m.cheese;
        entry.boots += m.boots;
        entry.belt += m.belt;
        entry.armor += m.armor;
        entry.cap += m.cap;
    }

    fn occupied_cells(&self) -> HashSet<(i32, i32)> {
        let mut occ = HashSet::default();
        for t in &self.teams {
            for m in &t.mice {
                if m.alive {
                    occ.insert((m.x, m.y));
                }
            }
        }
        occ
    }

    fn trigger_stationary_trap(&mut self, tid: usize, mi: usize, trap_idx: usize, turn: i32) -> MoveReason {
        let (kind, tx, ty) = match self.traps.get_mut(&trap_idx) {
            Some(tr) => {
                tr.active_from = turn + tr.kind.rearm_turns();
                (tr.kind, tr.x, tr.y)
            }
            None => return MoveReason::None,
        };
        if kind == TrapKind::Hatch {
            let mm = &mut self.teams[tid].mice[mi];
            if mm.cap > 0 {
                mm.cap = 0;
                return MoveReason::Trap;
            }
            mm.hp -= HATCH_DMG;
            if mm.hp <= 0 {
                mm.hp = 0;
                mm.alive = false;
                self.teams[tid].total_losses += 1;
                self.teams[tid].exp_losses += 1;
                let mc_copy = self.teams[tid].mice[mi].clone();
                self.drop_bag(&mc_copy);
                let mref = &mut self.teams[tid].mice[mi];
                mref.coins = 0; mref.cheese = 0; mref.boots = 0; mref.belt = 0; mref.armor = 0; mref.cap = 0;
                return MoveReason::Dead;
            }
            MoveReason::Trap
        } else {
            let occ = self.occupied_cells();
            let size = self.maze.size;
            let mut cands = Vec::new();
            for dy in -TELEPORT_RADIUS..=TELEPORT_RADIUS {
                for dx in -TELEPORT_RADIUS..=TELEPORT_RADIUS {
                    if dx * dx + dy * dy <= TELEPORT_RADIUS * TELEPORT_RADIUS {
                        let nx = tx + dx;
                        let ny = ty + dy;
                        if nx >= 0 && nx < size && ny >= 0 && ny < size {
                            if self.maze.grid[(ny * size + nx) as usize] == CELL_FLOOR && !occ.contains(&(nx, ny)) {
                                cands.push((nx, ny));
                            }
                        }
                    }
                }
            }
            if !cands.is_empty() {
                let (nx, ny) = cands[self.rng.usize(cands.len())];
                let mm = &mut self.teams[tid].mice[mi];
                mm.x = nx;
                mm.y = ny;
                mm.in_spawn = false;
            }
            MoveReason::Teleport
        }
    }

    pub fn step(&mut self, cmds: &[TeamCmd]) {
        let size = self.maze.size;
        let turn = self.turn_no;
        let mut move_res: HashMap<u32, MoveResult> = HashMap::default();

        let mut alive_at_start = vec![0usize; self.teams.len()];
        let mut start_pos_all: HashMap<u32, (usize, usize, i32, i32)> = HashMap::default();
        for (tid, t) in self.teams.iter_mut().enumerate() {
            t.last_moves.clear();
            t.last_ball_mids.clear();
            for (mi, m) in t.mice.iter().enumerate() {
                if m.alive {
                    alive_at_start[tid] += 1;
                    start_pos_all.insert(m.id, (tid, mi, m.x, m.y));
                }
            }
        }

        let mut cmd_map: HashMap<u32, &MouseCmd> = HashMap::default();
        let mut recall_req = vec![false; self.teams.len()];
        for (tid, tc) in cmds.iter().enumerate() {
            if tc.recall && alive_at_start[tid] > 0 && alive_at_start[tid] <= RECALL_MAX_ALIVE {
                recall_req[tid] = true;
            }
            for mc in &tc.mice {
                cmd_map.insert(mc.id, mc);
            }
        }

        let mut interrupted: HashSet<u32> = HashSet::default();

        // ==================== PHASE 1: Active stationary traps under standing mice ====================
        for tid in 0..self.teams.len() {
            for mi in 0..self.teams[tid].mice.len() {
                if !self.teams[tid].mice[mi].alive { continue; }
                let mx = self.teams[tid].mice[mi].x;
                let my = self.teams[tid].mice[mi].y;
                let mid = self.teams[tid].mice[mi].id;
                let idx = (my * size + mx) as usize;
                let active_trap = self.traps.get(&idx).map(|tr| turn >= tr.active_from).unwrap_or(false);
                if active_trap {
                    let reason = self.trigger_stationary_trap(tid, mi, idx, turn);
                    interrupted.insert(mid);
                    if reason == MoveReason::Dead {
                        let mm = &self.teams[tid].mice[mi];
                        move_res.insert(mid, MoveResult { mouse_id: mid, steps: 0, alive: false, reason: MoveReason::Dead, x: mm.x, y: mm.y });
                    }
                }
            }
        }

        // ==================== PHASE 2: Spawn delay damage (turn - exp_start >= 10) ====================
        for tid in 0..self.teams.len() {
            let turns_in_exp = turn - self.teams[tid].exp_start_turn;
            if turns_in_exp >= SPAWN_FREE_TURNS {
                for mi in 0..self.teams[tid].mice.len() {
                    if !self.teams[tid].mice[mi].alive { continue; }
                    let mx = self.teams[tid].mice[mi].x;
                    let my = self.teams[tid].mice[mi].y;
                    let mid = self.teams[tid].mice[mi].id;
                    if self.maze.grid[(my * size + mx) as usize] == CELL_SPAWN {
                        self.teams[tid].mice[mi].hp -= SPAWN_DELAY_DMG;
                        if self.teams[tid].mice[mi].hp <= 0 {
                            self.teams[tid].mice[mi].hp = 0;
                            self.teams[tid].mice[mi].alive = false;
                            self.teams[tid].total_losses += 1;
                            self.teams[tid].exp_losses += 1;
                            let mc_copy = self.teams[tid].mice[mi].clone();
                            self.drop_bag(&mc_copy);
                            let mref = &mut self.teams[tid].mice[mi];
                            mref.coins = 0; mref.cheese = 0; mref.boots = 0; mref.belt = 0; mref.armor = 0; mref.cap = 0;
                            move_res.insert(mid, MoveResult { mouse_id: mid, steps: 0, alive: false, reason: MoveReason::Dead, x: mx, y: my });
                        }
                    }
                }
            }
        }

        // ==================== PHASE 3: Turn in place & Heal ====================
        let mut acted_phase3: HashSet<u32> = HashSet::default();
        for tid in 0..self.teams.len() {
            if recall_req[tid] { continue; }
            for m in &mut self.teams[tid].mice {
                if !m.alive { continue; }
                if let Some(&mc) = cmd_map.get(&m.id) {
                    if mc.target.is_some() || !mc.path.is_empty() {
                        continue;
                    }
                    if mc.heal > 0 {
                        acted_phase3.insert(m.id);
                        if m.hp < MAX_HP && m.cheese > 0 {
                            let used = mc.heal.min(m.cheese);
                            m.cheese -= used;
                            m.hp = (m.hp + used * CHEESE_HEAL_HP).min(MAX_HP);
                        }
                        move_res.insert(m.id, MoveResult { mouse_id: m.id, steps: 0, alive: true, reason: MoveReason::None, x: m.x, y: m.y });
                    } else if let Some(f) = mc.facing {
                        acted_phase3.insert(m.id);
                        m.facing = f;
                        move_res.insert(m.id, MoveResult { mouse_id: m.id, steps: 0, alive: true, reason: MoveReason::None, x: m.x, y: m.y });
                    }
                }
            }
        }

        // ==================== PHASE 4: Attacking dashes ====================
        let mut dash_paths: HashMap<u32, Vec<(i32, i32)>> = HashMap::default();
        let mut dash_starts: HashMap<u32, (i32, i32)> = HashMap::default();
        // (tid, mi, tgt_id, strike_cell, trunc_reason)
        let mut dash_meta: Vec<(u32, usize, usize, u32, (i32, i32), MoveReason)> = Vec::new();
        let mut dash_standing: HashSet<(i32, i32)> = HashSet::default();
        let mut acted_dash: HashSet<u32> = HashSet::default();

        for tid in 0..self.teams.len() {
            for mi in 0..self.teams[tid].mice.len() {
                let m = &self.teams[tid].mice[mi];
                if !m.alive { continue; }
                let mc_opt = if recall_req[tid] { None } else { cmd_map.get(&m.id).copied() };
                let mc = match mc_opt {
                    Some(c) if c.target.is_some() => c,
                    _ => {
                        dash_standing.insert((m.x, m.y));
                        continue;
                    }
                };
                acted_dash.insert(m.id);
                if m.dash_cd > 0 || (mc.boost && m.cheese < DASH_BOOST_COST) || mc.path.is_empty() {
                    dash_standing.insert((m.x, m.y));
                    continue;
                }
                let tgt_id = mc.target.unwrap();
                let &(tt, _tmi, tx0, ty0) = match start_pos_all.get(&tgt_id) {
                    Some(x) => x,
                    None => { dash_standing.insert((m.x, m.y)); continue; }
                };
                if tt == tid {
                    dash_standing.insert((m.x, m.y));
                    continue;
                }
                let max_r = (m.dash_range() + if mc.boost { DASH_BOOST_BONUS } else { 0 }) as usize;
                let move_pts = &mc.path[..mc.path.len() - 1];
                let strike_cell = mc.path[mc.path.len() - 1];
                let (fdx, fdy) = DIR_VEC[m.facing];
                let stop_cell = move_pts.last().copied().unwrap_or((m.x, m.y));
                let mut valid = move_pts.len() <= max_r
                    && strike_cell == (tx0, ty0)
                    && (strike_cell.0 - stop_cell.0, strike_cell.1 - stop_cell.1) == (fdx, fdy);
                if valid {
                    let mut prev = (m.x, m.y);
                    for &(px, py) in move_pts {
                        if (px - prev.0).abs() + (py - prev.1).abs() != 1 {
                            valid = false;
                            break;
                        }
                        prev = (px, py);
                    }
                }
                if !valid {
                    dash_standing.insert((m.x, m.y));
                    continue;
                }

                // Consume boost cheese & set cooldown (even if interrupted by trap)
                if mc.boost {
                    self.teams[tid].mice[mi].cheese -= DASH_BOOST_COST;
                }
                self.teams[tid].mice[mi].dash_cd = DASH_COOLDOWN;

                let mid = self.teams[tid].mice[mi].id;
                let mx0 = self.teams[tid].mice[mi].x;
                let my0 = self.teams[tid].mice[mi].y;
                let in_sp = self.teams[tid].mice[mi].in_spawn;
                if interrupted.contains(&mid) {
                    dash_standing.insert((mx0, my0));
                    move_res.insert(mid, MoveResult { mouse_id: mid, steps: 0, alive: true, reason: MoveReason::Trap, x: mx0, y: my0 });
                    continue;
                }

                let mut trunc: Vec<(i32, i32)> = Vec::with_capacity(move_pts.len());
                let mut trunc_reason = MoveReason::None;
                for &(px, py) in move_pts {
                    if px < 0 || px >= size || py < 0 || py >= size {
                        trunc_reason = MoveReason::Wall; break;
                    }
                    let idx = (py * size + px) as usize;
                    let g = self.maze.grid[idx];
                    if g == CELL_WALL || g == CELL_VOID {
                        trunc_reason = MoveReason::Wall; break;
                    }
                    if g == CELL_SPAWN && !in_sp {
                        trunc_reason = MoveReason::Spawn; break;
                    }
                    trunc.push((px, py));
                    if self.traps.get(&idx).map(|tr| turn >= tr.active_from).unwrap_or(false) {
                        trunc_reason = MoveReason::Trap;
                        break;
                    }
                }
                dash_paths.insert(mid, trunc);
                dash_starts.insert(mid, (mx0, my0));
                dash_meta.push((mid, tid, mi, tgt_id, strike_cell, trunc_reason));
            }
        }

        let (resolved_dash, dash_collided) = resolve_collisions(&dash_paths, &dash_starts, &dash_standing);
        let mut mouse_segs: HashMap<u32, Vec<(i32, i32)>> = HashMap::default();
        let mut pending_strikes: Vec<(usize, usize, u32)> = Vec::new(); // (atk_tid, atk_mi, tgt_id)

        for (mid, tid, mi, tgt_id, strike_cell, trunc_reason) in dash_meta {
            let final_path = &resolved_dash[&mid];
            let steps = final_path.len();
            let mut seg = Vec::with_capacity(steps + 1);
            seg.push((self.teams[tid].mice[mi].x, self.teams[tid].mice[mi].y));
            let mut hit_trap_reason = MoveReason::None;
            if !final_path.is_empty() {
                for &(px, py) in final_path {
                    seg.push((px, py));
                    if self.teams[tid].mice[mi].in_spawn && self.maze.grid[(py * size + px) as usize] != CELL_SPAWN {
                        self.teams[tid].mice[mi].in_spawn = false;
                        self.teams[tid].mice[mi].imm = SPAWN_IMMUNITY_TURNS;
                    }
                }
                let &(lx, ly) = final_path.last().unwrap();
                self.teams[tid].mice[mi].x = lx;
                self.teams[tid].mice[mi].y = ly;
                let idx = (ly * size + lx) as usize;
                if self.traps.get(&idx).map(|tr| turn >= tr.active_from).unwrap_or(false) {
                    hit_trap_reason = self.trigger_stationary_trap(tid, mi, idx, turn);
                    if hit_trap_reason == MoveReason::Teleport {
                        seg.push((self.teams[tid].mice[mi].x, self.teams[tid].mice[mi].y));
                    }
                }
            }
            mouse_segs.insert(mid, seg);

            let mm = &mut self.teams[tid].mice[mi];
            let (fdx, fdy) = DIR_VEC[mm.facing];
            let can_strike = mm.alive
                && hit_trap_reason == MoveReason::None
                && trunc_reason == MoveReason::None
                && !dash_collided.contains(&mid)
                && (mm.x + fdx, mm.y + fdy) == strike_cell;
            if can_strike {
                mm.imm = 0;
                pending_strikes.push((tid, mi, tgt_id));
            }
            let reason = if hit_trap_reason != MoveReason::None {
                hit_trap_reason
            } else if dash_collided.contains(&mid) {
                MoveReason::Collision
            } else {
                trunc_reason
            };
            move_res.insert(mid, MoveResult { mouse_id: mid, steps, alive: mm.alive, reason, x: mm.x, y: mm.y });
        }

        // ==================== PHASE 5: Simultaneous dash hits ====================
        let mut hits_by_target: HashMap<u32, Vec<(usize, i32)>> = HashMap::default();
        let mut target_order: Vec<u32> = Vec::new();
        for (atk_tid, atk_mi, tgt_id) in pending_strikes {
            let &(tt, tmi, _, _) = match start_pos_all.get(&tgt_id) {
                Some(x) => x,
                None => continue,
            };
            let tgt = &self.teams[tt].mice[tmi];
            if !tgt.alive || tgt.imm > 0 { continue; }
            let raw_dmg = dash_dmg(self.teams[atk_tid].mice[atk_mi].facing, tgt.facing);
            let entry = hits_by_target.entry(tgt_id).or_insert_with(|| {
                target_order.push(tgt_id);
                Vec::new()
            });
            entry.push((atk_tid, raw_dmg));
        }

        for tgt_id in target_order {
            let hits = &hits_by_target[&tgt_id];
            let &(tt, tmi, _, _) = &start_pos_all[&tgt_id];
            let mut dmg_by_team: HashMap<usize, i32> = HashMap::default();
            let mut total_dmg = 0i32;
            for &(atk_tid, raw_dmg) in hits {
                let dealt = if self.teams[tt].mice[tmi].armor > 0 {
                    self.teams[tt].mice[tmi].armor = 0;
                    0
                } else {
                    raw_dmg
                };
                total_dmg += dealt;
                if dealt > 0 {
                    *dmg_by_team.entry(atk_tid).or_insert(0) += dealt;
                }
            }
            if total_dmg > 0 {
                self.teams[tt].mice[tmi].hp -= total_dmg;
                if self.teams[tt].mice[tmi].hp <= 0 {
                    self.teams[tt].mice[tmi].hp = 0;
                    self.teams[tt].mice[tmi].alive = false;
                    self.teams[tt].total_losses += 1;
                    self.teams[tt].exp_losses += 1;
                    let tgt_copy = self.teams[tt].mice[tmi].clone();
                    self.drop_bag(&tgt_copy);
                    let tref = &mut self.teams[tt].mice[tmi];
                    tref.coins = 0; tref.cheese = 0; tref.boots = 0; tref.belt = 0; tref.armor = 0; tref.cap = 0;
                    move_res.insert(tref.id, MoveResult { mouse_id: tref.id, steps: 0, alive: false, reason: MoveReason::Dead, x: tref.x, y: tref.y });
                    if let Some(&max_d) = dmg_by_team.values().max() {
                        let winners: Vec<usize> = dmg_by_team.iter().filter(|&(_, &v)| v == max_d).map(|(&k, _)| k).collect();
                        if winners.len() == 1 {
                            let wt = winners[0];
                            self.teams[wt].kills += 1;
                            self.teams[wt].score += SCORE_KILL;
                        }
                    }
                }
            }
        }

        // ==================== PHASE 6: Recall surviving mice ====================
        for tid in 0..self.teams.len() {
            if !recall_req[tid] { continue; }
            let mut rec_losses = 0i32;
            for m in &mut self.teams[tid].mice {
                if m.alive {
                    m.alive = false;
                    m.coins = 0; m.cheese = 0; m.boots = 0; m.belt = 0; m.armor = 0; m.cap = 0;
                    rec_losses += 1;
                    move_res.insert(m.id, MoveResult { mouse_id: m.id, steps: 0, alive: false, reason: MoveReason::Recalled, x: m.x, y: m.y });
                }
            }
            self.teams[tid].total_losses += rec_losses;
            self.teams[tid].exp_losses += rec_losses;
        }

        // ==================== PHASE 7: Normal movement + Traps + Rolling Balls ====================
        let mut move_paths: HashMap<u32, Vec<(i32, i32)>> = HashMap::default();
        let mut move_starts: HashMap<u32, (i32, i32)> = HashMap::default();
        let mut move_meta: Vec<(u32, usize, usize, MoveReason)> = Vec::new();
        let mut move_standing: HashSet<(i32, i32)> = HashSet::default();

        for tid in 0..self.teams.len() {
            for mi in 0..self.teams[tid].mice.len() {
                let m = &self.teams[tid].mice[mi];
                if !m.alive { continue; }
                if acted_phase3.contains(&m.id) || acted_dash.contains(&m.id) {
                    move_standing.insert((m.x, m.y));
                    mouse_segs.entry(m.id).or_insert_with(|| vec![(m.x, m.y)]);
                    continue;
                }
                let mc = match cmd_map.get(&m.id) {
                    Some(&c) if !c.path.is_empty() => c,
                    _ => {
                        move_standing.insert((m.x, m.y));
                        mouse_segs.insert(m.id, vec![(m.x, m.y)]);
                        continue;
                    }
                };
                if interrupted.contains(&m.id) {
                    move_standing.insert((m.x, m.y));
                    mouse_segs.insert(m.id, vec![(m.x, m.y)]);
                    move_res.insert(m.id, MoveResult { mouse_id: m.id, steps: 0, alive: true, reason: MoveReason::Trap, x: m.x, y: m.y });
                    continue;
                }
                let spd = m.speed() as usize;
                let mut valid = mc.path.len() <= spd;
                if valid {
                    let mut prev = (m.x, m.y);
                    for &(px, py) in &mc.path {
                        if (px - prev.0).abs() + (py - prev.1).abs() != 1 {
                            valid = false;
                            break;
                        }
                        prev = (px, py);
                    }
                }
                if !valid {
                    move_standing.insert((m.x, m.y));
                    mouse_segs.insert(m.id, vec![(m.x, m.y)]);
                    continue;
                }
                let mut trunc: Vec<(i32, i32)> = Vec::with_capacity(mc.path.len());
                let mut trunc_reason = MoveReason::None;
                for &(px, py) in &mc.path {
                    if px < 0 || px >= size || py < 0 || py >= size {
                        trunc_reason = MoveReason::Wall; break;
                    }
                    let idx = (py * size + px) as usize;
                    let g = self.maze.grid[idx];
                    if g == CELL_WALL || g == CELL_VOID {
                        trunc_reason = MoveReason::Wall; break;
                    }
                    if g == CELL_SPAWN && !m.in_spawn {
                        trunc_reason = MoveReason::Spawn; break;
                    }
                    trunc.push((px, py));
                    if self.traps.get(&idx).map(|tr| turn >= tr.active_from).unwrap_or(false) {
                        trunc_reason = MoveReason::Trap;
                        break;
                    }
                }
                move_paths.insert(m.id, trunc);
                move_starts.insert(m.id, (m.x, m.y));
                move_meta.push((m.id, tid, mi, trunc_reason));
            }
        }

        let (resolved_move, move_collided) = resolve_collisions(&move_paths, &move_starts, &move_standing);

        for (mid, tid, mi, trunc_reason) in move_meta {
            let final_path = &resolved_move[&mid];
            let steps = final_path.len();
            let mut seg = Vec::with_capacity(steps + 1);
            let sx = self.teams[tid].mice[mi].x;
            let sy = self.teams[tid].mice[mi].y;
            seg.push((sx, sy));

            if !final_path.is_empty() {
                let prev = if steps == 1 { (sx, sy) } else { final_path[steps - 2] };
                let last = final_path[steps - 1];
                let dx = last.0 - prev.0;
                let dy = last.1 - prev.1;
                let nf = if dy == -1 { 0 } else if dx == 1 { 1 } else if dy == 1 { 2 } else { 3 };
                self.teams[tid].mice[mi].facing = nf;
                for &(px, py) in final_path {
                    seg.push((px, py));
                    if self.teams[tid].mice[mi].in_spawn && self.maze.grid[(py * size + px) as usize] != CELL_SPAWN {
                        self.teams[tid].mice[mi].in_spawn = false;
                        self.teams[tid].mice[mi].imm = SPAWN_IMMUNITY_TURNS;
                    }
                }
                self.teams[tid].mice[mi].x = last.0;
                self.teams[tid].mice[mi].y = last.1;
            }

            let cur_x = self.teams[tid].mice[mi].x;
            let cur_y = self.teams[tid].mice[mi].y;
            let idx = (cur_y * size + cur_x) as usize;
            let mut hit_trap_reason = MoveReason::None;
            if self.traps.get(&idx).map(|tr| turn >= tr.active_from).unwrap_or(false) {
                hit_trap_reason = self.trigger_stationary_trap(tid, mi, idx, turn);
                if hit_trap_reason == MoveReason::Teleport {
                    seg.push((self.teams[tid].mice[mi].x, self.teams[tid].mice[mi].y));
                }
            }
            mouse_segs.insert(mid, seg);

            let reason = if hit_trap_reason != MoveReason::None {
                hit_trap_reason
            } else if move_collided.contains(&mid) {
                MoveReason::Collision
            } else {
                trunc_reason
            };
            let (alive_now, fx, fy) = {
                let mm = &self.teams[tid].mice[mi];
                (mm.alive, mm.x, mm.y)
            };
            if alive_now {
                if reason == MoveReason::Wall { self.teams[tid].wall_hits += 1; }
                else if reason == MoveReason::Collision && steps == 0 { self.teams[tid].coll0_hits += 1; }
            }
            move_res.insert(mid, MoveResult { mouse_id: mid, steps, alive: alive_now, reason, x: fx, y: fy });
        }

        // Rolling balls
        let mut ball_set: HashSet<usize> = HashSet::default();
        for bi in 0..self.balls.len() {
            ball_set.clear();
            let mut bx = self.balls[bi].x;
            let mut by = self.balls[bi].y;
            let mut fd = self.balls[bi].facing;
            ball_set.insert((by * size + bx) as usize);
            for _ in 0..BALL_SPEED {
                let (dx, dy) = DIR_VEC[fd];
                let mut nx = bx + dx;
                let mut ny = by + dy;
                if nx < 0 || nx >= size || ny < 0 || ny >= size || self.maze.grid[(ny * size + nx) as usize] != CELL_FLOOR {
                    fd = OPP_DIR[fd];
                    let (dx2, dy2) = DIR_VEC[fd];
                    nx = bx + dx2;
                    ny = by + dy2;
                    if nx < 0 || nx >= size || ny < 0 || ny >= size || self.maze.grid[(ny * size + nx) as usize] != CELL_FLOOR {
                        break;
                    }
                }
                bx = nx; by = ny;
                ball_set.insert((by * size + bx) as usize);
            }
            self.balls[bi].x = bx;
            self.balls[bi].y = by;
            self.balls[bi].facing = fd;

            if turn < self.balls[bi].active_from { continue; }
            for tid in 0..self.teams.len() {
                for mi in 0..self.teams[tid].mice.len() {
                    if !self.teams[tid].mice[mi].alive { continue; }
                    let m_id = self.teams[tid].mice[mi].id;
                    let mx = self.teams[tid].mice[mi].x;
                    let my = self.teams[tid].mice[mi].y;
                    let hit = if let Some(seg) = mouse_segs.get(&m_id) {
                        seg.iter().any(|&(sx, sy)| ball_set.contains(&((sy * size + sx) as usize)))
                    } else {
                        ball_set.contains(&((my * size + mx) as usize))
                    };
                    if hit {
                        self.teams[tid].ball_hits += 1;
                        self.teams[tid].last_ball_mids.push(m_id);
                        if self.teams[tid].mice[mi].cap > 0 {
                            self.teams[tid].mice[mi].cap = 0;
                            self.teams[tid].caps_spent += 1;
                        } else {
                            self.teams[tid].mice[mi].hp -= BALL_DMG;
                            if self.teams[tid].mice[mi].hp <= 0 {
                                self.teams[tid].mice[mi].hp = 0;
                                self.teams[tid].mice[mi].alive = false;
                                self.teams[tid].total_losses += 1;
                                self.teams[tid].exp_losses += 1;
                                self.teams[tid].real_ball_deaths += 1;
                                let mc_copy = self.teams[tid].mice[mi].clone();
                                self.drop_bag(&mc_copy);
                                let mref = &mut self.teams[tid].mice[mi];
                                mref.coins = 0; mref.cheese = 0; mref.boots = 0; mref.belt = 0; mref.armor = 0; mref.cap = 0;
                                move_res.insert(m_id, MoveResult { mouse_id: m_id, steps: 0, alive: false, reason: MoveReason::Dead, x: mx, y: my });
                            }
                        }
                    }
                }
            }
        }

        // ==================== PHASE 8: Loot pickup (incl. ground gear) & Evacuation ====================
        for tid in 0..self.teams.len() {
            for mi in 0..self.teams[tid].mice.len() {
                if !self.teams[tid].mice[mi].alive { continue; }
                let idx = (self.teams[tid].mice[mi].y * size + self.teams[tid].mice[mi].x) as usize;
                let mm = &mut self.teams[tid].mice[mi];
                if let Some(&amt) = self.coins.get(&idx) {
                    let take = amt.min(mm.coin_cap() - mm.coins);
                    if take > 0 {
                        mm.coins += take;
                        if take >= amt { self.coins.remove(&idx); }
                        else { self.coins.insert(idx, amt - take); }
                    }
                }
                if self.cheese.contains_key(&idx) && mm.cheese < mm.cheese_cap() {
                    mm.cheese += 1;
                    self.cheese.remove(&idx);
                }
                if self.boots.contains_key(&idx) && mm.boots == 0 {
                    mm.boots = 1;
                    self.boots.remove(&idx);
                }
                if self.belts.contains_key(&idx) && mm.belt == 0 {
                    mm.belt = 1;
                    self.belts.remove(&idx);
                }
                if self.armors.contains_key(&idx) && mm.armor == 0 {
                    mm.armor = 1;
                    self.armors.remove(&idx);
                }
                if self.caps.contains_key(&idx) && mm.cap == 0 {
                    mm.cap = 1;
                    self.caps.remove(&idx);
                }
                if let Some(bg) = self.bags.get_mut(&idx) {
                    if bg.belt > 0 && mm.belt == 0 { mm.belt = 1; bg.belt -= 1; }
                    if bg.boots > 0 && mm.boots == 0 { mm.boots = 1; bg.boots -= 1; }
                    if bg.cap > 0 && mm.cap == 0 { mm.cap = 1; bg.cap -= 1; }
                    if bg.armor > 0 && mm.armor == 0 { mm.armor = 1; bg.armor -= 1; }
                    if bg.coins > 0 && mm.coins < mm.coin_cap() {
                        let tk = bg.coins.min(mm.coin_cap() - mm.coins);
                        mm.coins += tk; bg.coins -= tk;
                    }
                    if bg.cheese > 0 && mm.cheese < mm.cheese_cap() {
                        let tk = bg.cheese.min(mm.cheese_cap() - mm.cheese);
                        mm.cheese += tk; bg.cheese -= tk;
                    }
                    if bg.coins == 0 && bg.cheese == 0 && bg.boots == 0 && bg.belt == 0 && bg.armor == 0 && bg.cap == 0 {
                        self.bags.remove(&idx);
                    }
                }
                if self.maze.grid[idx] == CELL_EXIT {
                    let ev_c = self.teams[tid].mice[mi].coins;
                    let gained = SCORE_EVAC_MOUSE + ev_c * SCORE_EVAC_COIN;
                    {
                        let mm = &mut self.teams[tid].mice[mi];
                        mm.alive = false;
                        mm.coins = 0; mm.cheese = 0; mm.boots = 0; mm.belt = 0; mm.armor = 0; mm.cap = 0;
                    }
                    self.teams[tid].score += gained;
                    self.teams[tid].evac_mice += 1;
                    self.teams[tid].evac_coins += ev_c;
                }
            }
        }

        self.turn_no += 1;
        let is_last = self.turn_no >= self.max_turns;
        for tid in 0..self.teams.len() {
            let mut last_mvs = Vec::new();
            let mut alive_now = 0usize;
            for m in &mut self.teams[tid].mice {
                if let Some(&mr) = move_res.get(&m.id) {
                    last_mvs.push(mr);
                }
                if m.alive {
                    alive_now += 1;
                    if m.dash_cd > 0 { m.dash_cd -= 1; }
                    if m.imm > 0 { m.imm -= 1; }
                }
            }
            self.teams[tid].last_moves = last_mvs;
            if alive_now == 0 && self.teams[tid].respawn_ready_turn < 0 && !self.teams[tid].mice.is_empty() {
                if self.teams[tid].exp_losses > 0 && self.teams[tid].score > 0 {
                    let pen = ((self.teams[tid].score as f64) * 0.005 * (self.teams[tid].exp_losses as f64)).ceil() as i32;
                    self.teams[tid].score = (self.teams[tid].score - pen).max(0);
                }
                self.teams[tid].exp_losses = 0;
                self.teams[tid].respawn_ready_turn = self.turn_no + RESPAWN_WAIT_TURNS;
            }
            if is_last && alive_now > 0 && self.teams[tid].exp_losses > 0 && self.teams[tid].score > 0 {
                let pen = ((self.teams[tid].score as f64) * 0.005 * (self.teams[tid].exp_losses as f64)).ceil() as i32;
                self.teams[tid].score = (self.teams[tid].score - pen).max(0);
                self.teams[tid].exp_losses = 0;
            }
            if !is_last && alive_now == 0 && self.teams[tid].respawn_ready_turn >= 0 && self.teams[tid].respawn_ready_turn <= self.turn_no {
                self.try_spawn_team(tid);
            }
        }

        if !is_last && self.replenish_interval > 0 && self.turn_no % self.replenish_interval == 0 {
            let target_coins = (self.maze.floor_cells.len() as f64 * self.coin_density) as usize;
            let deficit = target_coins.saturating_sub(self.coins.len());
            let mut to_add = deficit.min(((target_coins as f64 * self.replenish_frac) as usize).max(2));
            let n_fl = self.maze.floor_cells.len();
            for _ in 0..(to_add * 3) {
                if to_add == 0 || n_fl == 0 { break; }
                let (px, py) = self.maze.floor_cells[self.rng.usize(n_fl)];
                let idx = (py * size + px) as usize;
                if !self.coins.contains_key(&idx) && !self.traps.contains_key(&idx) {
                    self.coins.insert(idx, if self.rng.f64() < 0.35 { 2 } else { 1 });
                    to_add -= 1;
                }
            }
        }
    }
}

fn resolve_collisions(
    paths: &HashMap<u32, Vec<(i32, i32)>>,
    starts: &HashMap<u32, (i32, i32)>,
    standing: &HashSet<(i32, i32)>,
) -> (HashMap<u32, Vec<(i32, i32)>>, HashSet<u32>) {
    let mut cur: HashMap<u32, Vec<(i32, i32)>> = paths.clone();
    let mut collided: HashSet<u32> = HashSet::default();
    let mut mids_sorted: Vec<u32> = cur.keys().copied().collect();
    mids_sorted.sort_unstable();

    for _ in 0..32 {
        let mut cell_to_mids: HashMap<(i32, i32), Vec<u32>> = HashMap::default();
        for &mid in &mids_sorted {
            let p = &cur[&mid];
            let end = p.last().copied().unwrap_or_else(|| starts[&mid]);
            cell_to_mids.entry(end).or_default().push(mid);
        }
        let mut to_shorten: HashSet<u32> = HashSet::default();
        for (cell, mids) in &cell_to_mids {
            if standing.contains(cell) {
                for &mid in mids {
                    if !cur[&mid].is_empty() {
                        to_shorten.insert(mid);
                    }
                }
                continue;
            }
            if mids.len() <= 1 {
                continue;
            }
            let min_len = mids.iter().map(|m| cur[m].len()).min().unwrap_or(0);
            let shortest_cnt = mids.iter().filter(|m| cur[m].len() == min_len).count();
            if shortest_cnt == 1 {
                for &m in mids {
                    if cur[&m].len() > min_len {
                        to_shorten.insert(m);
                    }
                }
            } else {
                for &m in mids {
                    if !cur[&m].is_empty() {
                        to_shorten.insert(m);
                    }
                }
            }
        }
        if to_shorten.is_empty() {
            break;
        }
        for mid in to_shorten {
            if let Some(p) = cur.get_mut(&mid) {
                p.pop();
            }
            collided.insert(mid);
        }
    }
    (cur, collided)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::{FastBotAgent, RedCityRustAgent};
    use crate::genome::Genome;

    fn make_two_mouse_world(seed: u64, m0_pos: (i32, i32), m1_pos: (i32, i32)) -> WorldSim {
        let size = 120i32;
        let n = (size * size) as usize;
        let mut grid = vec![CELL_WALL; n];
        let spawn_id = vec![-1i16; n];
        let mut floor_cells = Vec::new();
        for y in 45..=65 {
            for x in 45..=65 {
                grid[(y * size + x) as usize] = CELL_FLOOR;
                floor_cells.push((x, y));
            }
        }
        for y in 70..=112 {
            for x in 70..=112 {
                grid[(y * size + x) as usize] = CELL_FLOOR;
                floor_cells.push((x, y));
            }
        }
        let mk_mouse = |id: u32, team: usize, pos: (i32, i32)| MouseState {
            id, team, x: pos.0, y: pos.1, facing: 1, hp: 100,
            coins: 0, cheese: 0, boots: 0, belt: 0, armor: 0, cap: 0,
            dash_cd: 0, imm: 0, in_spawn: false, alive: true,
        };
        let mk_team = |sid: usize, m: MouseState| TeamState {
            mice: vec![m], spawn_id: sid, score: 0, kills: 0, total_losses: 0, exp_losses: 0,
            exp_start_turn: 0, respawn_ready_turn: -1, seq: 1, last_moves: Vec::new(),
            last_ball_mids: Vec::new(), evac_mice: 0, evac_coins: 0, ball_hits: 0,
            caps_spent: 0, real_ball_deaths: 0, wall_hits: 0, coll0_hits: 0,
        };
        WorldSim {
            rng: Rng::new(seed),
            turn_no: 0,
            max_turns: 100,
            maze: Maze {
                size, cx: 60, cy: 60, radius: 55, grid, spawn_id,
                spawn_zones: vec![vec![(45, 45)], vec![(65, 65)]],
                exit_cells: Vec::new(), floor_cells,
            },
            teams: vec![mk_team(0, mk_mouse(1, 0, m0_pos)), mk_team(1, mk_mouse(1001, 1, m1_pos))],
            traps: HashMap::default(),
            balls: Vec::new(),
            coins: HashMap::default(),
            cheese: HashMap::default(),
            boots: HashMap::default(),
            belts: HashMap::default(),
            armors: HashMap::default(),
            caps: HashMap::default(),
            bags: HashMap::default(),
            coin_density: 0.0,
            replenish_interval: 0,
            replenish_frac: 0.0,
            mouse_occ: vec![0u8; n],
            vis_stamp: vec![0u32; n],
            stamp_gen: 0,
        }
    }

    fn cmd_move(id: u32, path: Vec<(i32, i32)>) -> TeamCmd {
        TeamCmd { recall: false, mice: vec![MouseCmd { id, path, target: None, boost: false, heal: 0, facing: None }] }
    }

    #[test]
    fn generated_ball_lanes_exclude_other_traps() {
        let w = WorldSim::new(78, 25, 900);
        assert!(!w.balls.is_empty());
        let size = w.maze.size;
        let mut occupied = vec![false; w.maze.grid.len()];
        for ball in &w.balls {
            let (dx, dy) = DIR_VEC[ball.facing];
            for sign in [-1, 1] {
                let offset = if sign < 0 { 0 } else { 1 };
                let (mut x, mut y) = (ball.x + offset * dx, ball.y + offset * dy);
                while x >= 0 && x < size && y >= 0 && y < size {
                    let i = (y * size + x) as usize;
                    if w.maze.grid[i] != CELL_FLOOR { break; }
                    assert!(!w.traps.contains_key(&i) && !occupied[i]);
                    occupied[i] = true;
                    x += sign * dx;
                    y += sign * dy;
                }
            }
        }
    }

    #[test]
    fn test_01_move() {
        let mut w = make_two_mouse_world(1, (55, 55), (60, 55));
        w.step(&[cmd_move(1, vec![(56, 55)]), TeamCmd::default()]);
        assert_eq!((w.teams[0].mice[0].x, w.teams[0].mice[0].y), (56, 55));
    }

    #[test]
    fn test_02_heal() {
        let mut w = make_two_mouse_world(1, (55, 55), (60, 55));
        w.teams[0].mice[0].hp = 25;
        w.teams[0].mice[0].cheese = 1;
        w.step(&[TeamCmd { recall: false, mice: vec![MouseCmd { id: 1, path: vec![], target: None, boost: false, heal: 1, facing: None }] }, TeamCmd::default()]);
        assert_eq!(w.teams[0].mice[0].hp, 75);
        assert_eq!(w.teams[0].mice[0].cheese, 0);
    }

    #[test]
    fn test_03_dash_adjacent() {
        let mut w = make_two_mouse_world(1, (55, 55), (56, 55));
        // Both facing right (1) -> backstab = 50 dmg
        w.step(&[TeamCmd { recall: false, mice: vec![MouseCmd { id: 1, path: vec![(56, 55)], target: Some(1001), boost: false, heal: 0, facing: None }] }, TeamCmd::default()]);
        assert_eq!((w.teams[0].mice[0].x, w.teams[0].mice[0].y), (55, 55));
        assert_eq!(w.teams[1].mice[0].hp, 50);
    }

    #[test]
    fn test_04_dash_runup() {
        let mut w = make_two_mouse_world(1, (55, 55), (57, 55));
        w.step(&[TeamCmd { recall: false, mice: vec![MouseCmd { id: 1, path: vec![(56, 55), (57, 55)], target: Some(1001), boost: false, heal: 0, facing: None }] }, TeamCmd::default()]);
        assert_eq!((w.teams[0].mice[0].x, w.teams[0].mice[0].y), (56, 55));
        assert_eq!(w.teams[1].mice[0].hp, 50);
    }

    #[test]
    fn test_05_contested() {
        let mut w = make_two_mouse_world(1, (55, 55), (57, 55));
        w.step(&[cmd_move(1, vec![(56, 55)]), cmd_move(1001, vec![(56, 55)])]);
        assert_eq!((w.teams[0].mice[0].x, w.teams[0].mice[0].y), (55, 55));
        assert_eq!((w.teams[1].mice[0].x, w.teams[1].mice[0].y), (57, 55));
    }

    #[test]
    fn test_06_swap() {
        let mut w = make_two_mouse_world(1, (55, 55), (56, 55));
        w.step(&[cmd_move(1, vec![(56, 55)]), cmd_move(1001, vec![(55, 55)])]);
        assert_eq!((w.teams[0].mice[0].x, w.teams[0].mice[0].y), (56, 55));
        assert_eq!((w.teams[1].mice[0].x, w.teams[1].mice[0].y), (55, 55));
    }

    #[test]
    fn test_07_spawn_delay() {
        let mut w = make_two_mouse_world(1, (55, 55), (60, 55));
        let idx = (55 * w.maze.size + 55) as usize;
        w.maze.grid[idx] = CELL_SPAWN;
        w.teams[0].mice[0].in_spawn = true;
        w.turn_no = 11;
        w.teams[0].exp_start_turn = 0;
        w.step(&[TeamCmd::default(), TeamCmd::default()]);
        assert_eq!(w.teams[0].mice[0].hp, 90);
    }

    #[test]
    fn test_08_hatch_standing() {
        let mut w = make_two_mouse_world(1, (55, 55), (60, 55));
        let idx = (55 * w.maze.size + 55) as usize;
        w.traps.insert(idx, StatTrap { x: 55, y: 55, kind: TrapKind::Hatch, active_from: 0 });
        w.step(&[TeamCmd::default(), TeamCmd::default()]);
        assert_eq!(w.teams[0].mice[0].hp, 50);
    }

    #[test]
    fn test_09_hatch_enter() {
        let mut w = make_two_mouse_world(1, (55, 55), (60, 55));
        let idx = (55 * w.maze.size + 56) as usize;
        w.traps.insert(idx, StatTrap { x: 56, y: 55, kind: TrapKind::Hatch, active_from: 0 });
        w.step(&[cmd_move(1, vec![(56, 55)]), TeamCmd::default()]);
        assert_eq!((w.teams[0].mice[0].x, w.teams[0].mice[0].y), (56, 55));
        assert_eq!(w.teams[0].mice[0].hp, 50);
    }

    #[test]
    fn test_10_teleport_32_trials() {
        for seed in 1..=32u64 {
            let mut w = make_two_mouse_world(seed, (55, 55), (60, 55));
            let idx = (55 * w.maze.size + 56) as usize;
            w.traps.insert(idx, StatTrap { x: 56, y: 55, kind: TrapKind::Teleport, active_from: 0 });
            w.step(&[cmd_move(1, vec![(56, 55)]), TeamCmd::default()]);
            let mx = w.teams[0].mice[0].x;
            let my = w.teams[0].mice[0].y;
            let d2 = (mx - 56) * (mx - 56) + (my - 55) * (my - 55);
            assert!(d2 <= TELEPORT_RADIUS * TELEPORT_RADIUS, "seed={} teleported to ({},{}) dist2={}", seed, mx, my, d2);
        }
    }

    #[test]
    fn test_11_boots_pickup() {
        let mut w = make_two_mouse_world(1, (55, 55), (60, 55));
        assert_eq!((w.teams[0].mice[0].speed(), w.teams[0].mice[0].dash_range()), (8, 11));
        let idx = (55 * w.maze.size + 56) as usize;
        w.boots.insert(idx, true);
        w.step(&[cmd_move(1, vec![(56, 55)]), TeamCmd::default()]);
        assert_eq!((w.teams[0].mice[0].x, w.teams[0].mice[0].y), (56, 55));
        assert_eq!(w.teams[0].mice[0].boots, 1);
        assert_eq!((w.teams[0].mice[0].speed(), w.teams[0].mice[0].dash_range()), (10, 13));
        assert!(!w.boots.contains_key(&idx));
    }

    #[test]
    fn test_12_exit_evac() {
        let mut w = make_two_mouse_world(1, (55, 55), (60, 55));
        let idx = (55 * w.maze.size + 56) as usize;
        w.maze.grid[idx] = CELL_EXIT;
        w.teams[0].mice[0].coins = 2;
        w.step(&[cmd_move(1, vec![(56, 55)]), TeamCmd::default()]);
        assert!(!w.teams[0].mice[0].alive);
        assert_eq!(w.teams[0].score, 31);
    }

    #[test]
    fn test_13_exit_cross() {
        let mut w = make_two_mouse_world(1, (55, 55), (60, 55));
        let idx = (55 * w.maze.size + 56) as usize;
        w.maze.grid[idx] = CELL_EXIT;
        w.teams[0].mice[0].coins = 2;
        w.step(&[cmd_move(1, vec![(56, 55), (57, 55)]), TeamCmd::default()]);
        assert!(w.teams[0].mice[0].alive);
        assert_eq!((w.teams[0].mice[0].x, w.teams[0].mice[0].y), (57, 55));
        assert_eq!(w.teams[0].score, 0);
    }

    #[test]
    fn test_14_genome_json_roundtrip() {
        let g = Genome::founders()[0].clone();
        let s = g.to_json();
        let g2 = Genome::from_json_str(&s).expect("should parse");
        assert!((g.dist(&g2)) < 1e-9, "dist={}", g.dist(&g2));
    }

    #[test]
    fn rolling_ball_hits_each_turn_after_spending_a_cap() {
        let mut world = make_two_mouse_world(73, (55, 55), (64, 64));
        let size = world.maze.size as usize;
        world.maze.grid[55 * size + 54] = CELL_WALL;
        world.maze.grid[55 * size + 57] = CELL_WALL;
        world.balls.push(Ball { x: 55, y: 55, facing: 1, active_from: 0 });
        world.teams[0].mice[0].cap = 1;
        for expected_hp in [100, 25] {
            world.step(&[TeamCmd::default(), TeamCmd::default()]);
            assert_eq!(world.teams[0].mice[0].hp, expected_hp);
            assert_eq!(world.teams[0].mice[0].cap, 0);
        }
        assert_eq!(world.teams[0].ball_hits, 2);
    }

    #[test]
    fn test_15_determinism_fixed_seed() {
        let run = |seed: u64| {
            let mut w = WorldSim::new(seed, 6, 40);
            let sz = w.maze.size;
            let mut a0 = RedCityRustAgent::new(Genome::default(), sz);
            let mut fopps: Vec<FastBotAgent> = (1..6)
                .map(|tid| FastBotAgent::new(tid % 3, sz, seed ^ ((tid as u64 + 1).wrapping_mul(0x517cc1b727220a95))))
                .collect();
            let mut cmds = vec![TeamCmd::default(); 6];
            for _ in 0..40 {
                w.refresh_mouse_occ();
                let obs0 = w.build_obs(0, true);
                cmds[0] = a0.act(&obs0);
                for (i, fo) in fopps.iter_mut().enumerate() {
                    let ob = w.build_obs(1 + i, false);
                    cmds[1 + i] = fo.act(&ob);
                }
                w.step(&cmds);
            }
            let t = &w.teams[0];
            (t.score, t.evac_mice, t.evac_coins, t.total_losses, t.wall_hits, t.coll0_hits, t.mice.iter().map(|m| (m.x, m.y, m.hp)).collect::<Vec<_>>())
        };
        let r1 = run(95701);
        let r2 = run(95701);
        assert_eq!(r1, r2);
    }
}
