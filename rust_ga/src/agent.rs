use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};
use crate::sim::{HashMap, HashSet};

use crate::genome::{Genome, Rng};
use crate::sim::{
    dash_dmg, EnemyView, MouseCmd, MouseView, MoveReason, Obs, TeamCmd, TrapKind,
    BALL_SPEED, BASE_CHEESE_CAP, BASE_COIN_CAP, BELT_BONUS, CELL_EXIT, CELL_FLOOR, CELL_SPAWN,
    CELL_VOID, CELL_WALL, DASH_BASE_RANGE, DASH_BOOST_BONUS, DASH_BOOST_COST, DIR_VEC, OPP_DIR,
    RECALL_MAX_ALIVE,
};

#[derive(Copy, Clone)]
struct AStarNode {
    f: f32,
    g: f32,
    idx: usize,
}
impl PartialEq for AStarNode {
    fn eq(&self, o: &Self) -> bool {
        self.f == o.f && self.idx == o.idx
    }
}
impl Eq for AStarNode {}
impl Ord for AStarNode {
    fn cmp(&self, o: &Self) -> Ordering {
        o.f.partial_cmp(&self.f).unwrap_or(Ordering::Equal).then_with(|| self.idx.cmp(&o.idx))
    }
}
impl PartialOrd for AStarNode {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

pub struct AStarWorkspace {
    size: usize,
    g_score: Vec<f32>,
    parent: Vec<i32>,
    closed: Vec<u32>,
    epoch: u32,
    heap: BinaryHeap<AStarNode>,
}

impl AStarWorkspace {
    pub fn new(size: usize) -> Self {
        let n = size * size;
        Self {
            size,
            g_score: vec![0.0; n],
            parent: vec![-1; n],
            closed: vec![0; n],
            epoch: 0,
            heap: BinaryHeap::with_capacity(4096),
        }
    }

    pub fn plan(
        &mut self,
        grid: &[u8],
        pen: &[f32],
        start: (i32, i32),
        target: (i32, i32),
        allow_own_spawn: bool,
        unknown_cost: f32,
        h_weight: f32,
        max_exp: usize,
        cx: f32,
        cy: f32,
        radius: f32,
        soft_outer_r: f32,
    ) -> Vec<(i32, i32)> {
        if start == target {
            return Vec::new();
        }
        let s = self.size as i32;
        if start.0 < 0 || start.0 >= s || start.1 < 0 || start.1 >= s {
            return Vec::new();
        }
        self.epoch = self.epoch.wrapping_add(2);
        let seen_e = self.epoch;
        let closed_e = self.epoch + 1;
        let max_g = 1.0e8f32;
        self.heap.clear();

        let s_idx = (start.1 * s + start.0) as usize;
        let t_idx = (target.1 * s + target.0) as usize;
        self.closed[s_idx] = seen_e;
        self.g_score[s_idx] = 0.0;
        self.parent[s_idx] = -1;

        let h0 = ((target.0 - start.0).abs() + (target.1 - start.1).abs()) as f32 * h_weight;
        self.heap.push(AStarNode { f: h0, g: 0.0, idx: s_idx });

        let mut best_idx = s_idx;
        let mut best_h = (target.0 - start.0).abs() + (target.1 - start.1).abs();
        let mut exp = 0usize;
        let soft_r2 = soft_outer_r * soft_outer_r;

        while let Some(cur) = self.heap.pop() {
            if self.closed[cur.idx] == closed_e {
                continue;
            }
            self.closed[cur.idx] = closed_e;
            if cur.idx == t_idx {
                best_idx = t_idx;
                break;
            }
            exp += 1;
            if exp >= max_exp {
                break;
            }
            let x = (cur.idx as i32) % s;
            let y = (cur.idx as i32) / s;
            let h_cur = (target.0 - x).abs() + (target.1 - y).abs();
            if h_cur < best_h {
                best_h = h_cur;
                best_idx = cur.idx;
            }

            for &(dx, dy) in &DIR_VEC {
                let nx = x + dx;
                let ny = y + dy;
                if nx < 0 || nx >= s || ny < 0 || ny >= s {
                    continue;
                }
                let nidx = (ny * s + nx) as usize;
                if self.closed[nidx] == closed_e {
                    continue;
                }
                let c = grid[nidx];
                if c == CELL_WALL {
                    continue;
                }
                if c == CELL_SPAWN && (!allow_own_spawn || (nx - start.0).abs() + (ny - start.1).abs() > 8) {
                    continue;
                }
                let p_cell = pen[nidx];
                if p_cell >= 5.0e5 {
                    continue;
                }
                let mut step_c = if c == CELL_VOID { unknown_cost } else { 1.0 } + p_cell;
                if soft_outer_r > 0.0 {
                    let dfx = nx as f32 - cx;
                    let dfy = ny as f32 - cy;
                    if dfx * dfx + dfy * dfy > soft_r2 {
                        step_c += 18.0;
                    }
                }
                let ng = cur.g + step_c;
                if ng >= max_g {
                    continue;
                }
                if self.closed[nidx] != seen_e || ng < self.g_score[nidx] {
                    self.closed[nidx] = seen_e;
                    self.g_score[nidx] = ng;
                    self.parent[nidx] = cur.idx as i32;
                    let nh = ((target.0 - nx).abs() + (target.1 - ny).abs()) as f32 * h_weight;
                    self.heap.push(AStarNode { f: ng + nh, g: ng, idx: nidx });
                }
            }
        }

        if best_idx == s_idx {
            return Vec::new();
        }
        let mut path = Vec::new();
        let mut ci = best_idx as i32;
        while ci >= 0 && ci != s_idx as i32 {
            let x = ci % s;
            let y = ci / s;
            path.push((x, y));
            ci = self.parent[ci as usize];
        }
        path.reverse();
        let _ = radius;
        path
    }
}

#[derive(Clone, Copy)]
struct TrackedBall {
    x: i32,
    y: i32,
    facing: usize,
    seen_turn: i32,
    active: bool,
}

#[inline]
fn boost_worth_it(m: &MouseView, em: &EnemyView, is_kill: bool) -> bool {
    if !is_kill {
        return false;
    }
    if m.cheese >= 2 && m.hp >= 75 {
        return true;
    }
    if m.cheese >= 1 && m.hp >= 80 && m.coins <= 2 && em.coins >= 2 {
        return true;
    }
    false
}

pub struct RedCityRustAgent {
    pub g: Genome,
    size: i32,
    world_grid: Vec<u8>,
    world_pen: Vec<f32>,
    untested_pen: Vec<f32>,
    dirty_pen: Vec<usize>,
    proven_safe: HashSet<(i32, i32)>,
    astar: AStarWorkspace,

    // Memory
    exits: HashSet<(i32, i32)>,
    traps: HashMap<(i32, i32), (TrapKind, i32)>, // (kind, active_from)
    coins: HashMap<(i32, i32), i32>,
    cheese: HashSet<(i32, i32)>,
    boots: HashSet<(i32, i32)>,
    belts: HashSet<(i32, i32)>,
    armors: HashSet<(i32, i32)>,
    caps: HashSet<(i32, i32)>,
    bags: HashMap<(i32, i32), i32>,

    cur_spawn_zone: HashSet<(i32, i32)>,
    old_spawns: HashSet<(i32, i32)>,
    forbidden: HashSet<(i32, i32)>,
    temp_blocked: HashMap<(i32, i32), i32>,
    last_cmd_paths: HashMap<u32, Vec<(i32, i32)>>,
    mouse_last_pos: HashMap<u32, (i32, i32)>,
    mouse_stuck: HashMap<u32, i32>,

    tracked_balls: Vec<TrackedBall>,
    ball_danger: HashSet<(i32, i32)>,
    ball_lane_mem: HashMap<(i32, i32), i32>,
    death_zones: HashMap<(i32, i32), i32>,
    death_mids_recorded: HashSet<u32>,

    prev_alive: usize,
    prev_mice_ids: HashSet<u32>,
    evac_this_wave: i32,
    wave_start_turn: i32,
    path_cache: HashMap<u32, ((i32, i32), Vec<(i32, i32)>)>,
    recent_pos: HashMap<u32, VecDeque<(i32, i32)>>,
    visited_bags: HashMap<u32, HashSet<(i32, i32)>>,
    bag_depleted_eq: HashSet<(i32, i32)>,
    best_r: HashMap<u32, f64>,
    last_prog_turn: HashMap<u32, i32>,
    force_center_until: HashMap<u32, i32>,
    loot_blacklist: HashMap<(u32, (i32, i32)), i32>,
    bfs_par: Vec<i32>,
    bfs_vis: Vec<u32>,
    bfs_epoch: u32,
}

impl RedCityRustAgent {
    pub fn new(g: Genome, size: i32) -> Self {
        let n = (size * size) as usize;
        Self {
            g,
            size,
            world_grid: vec![CELL_VOID; n],
            world_pen: vec![0.0; n],
            untested_pen: vec![0.0; n],
            dirty_pen: Vec::with_capacity(2048),
            proven_safe: HashSet::default(),
            astar: AStarWorkspace::new(size as usize),
            exits: HashSet::default(),
            traps: HashMap::default(),
            coins: HashMap::default(),
            cheese: HashSet::default(),
            boots: HashSet::default(),
            belts: HashSet::default(),
            armors: HashSet::default(),
            caps: HashSet::default(),
            bags: HashMap::default(),
            cur_spawn_zone: HashSet::default(),
            old_spawns: HashSet::default(),
            forbidden: HashSet::default(),
            temp_blocked: HashMap::default(),
            last_cmd_paths: HashMap::default(),
            mouse_last_pos: HashMap::default(),
            mouse_stuck: HashMap::default(),
            tracked_balls: Vec::new(),
            ball_danger: HashSet::default(),
            ball_lane_mem: HashMap::default(),
            death_zones: HashMap::default(),
            death_mids_recorded: HashSet::default(),
            prev_alive: 0,
            prev_mice_ids: HashSet::default(),
            evac_this_wave: 0,
            wave_start_turn: 0,
            path_cache: HashMap::default(),
            recent_pos: HashMap::default(),
            visited_bags: HashMap::default(),
            bag_depleted_eq: HashSet::default(),
            best_r: HashMap::default(),
            last_prog_turn: HashMap::default(),
            force_center_until: HashMap::default(),
            loot_blacklist: HashMap::default(),
            bfs_par: vec![-1; n],
            bfs_vis: vec![0; n],
            bfs_epoch: 0,
        }
    }

    #[inline]
    fn set_pen(&mut self, x: i32, y: i32, v: f32) {
        if x >= 0 && x < self.size && y >= 0 && y < self.size {
            let idx = (y * self.size + x) as usize;
            if v > self.world_pen[idx] {
                if self.world_pen[idx] <= self.untested_pen[idx] {
                    self.dirty_pen.push(idx);
                }
                self.world_pen[idx] = v;
            }
        }
    }

    #[inline]
    fn mark_proven_safe(&mut self, x: i32, y: i32) {
        if x >= 0 && x < self.size && y >= 0 && y < self.size && !self.traps.contains_key(&(x, y)) {
            if self.proven_safe.insert((x, y)) {
                let idx = (y * self.size + x) as usize;
                self.untested_pen[idx] = 0.0;
                if self.world_pen[idx] <= 0.36 {
                    self.world_pen[idx] = 0.0;
                }
            }
        }
    }

    #[inline]
    fn is_in_own_spawn(&self, x: i32, y: i32, turn: i32) -> bool {
        if self.cur_spawn_zone.contains(&(x, y)) {
            return true;
        }
        let idx = (y * self.size + x) as usize;
        if self.world_grid[idx] == CELL_SPAWN {
            return true;
        }
        if turn - self.wave_start_turn <= 18 && !self.cur_spawn_zone.is_empty() {
            return self.cur_spawn_zone.iter().any(|&(sx, sy)| (x - sx).abs() + (y - sy).abs() <= 3);
        }
        false
    }

    fn update_memory(&mut self, obs: &Obs) {
        let s = self.size;
        let turn = obs.turn_no;
        let (cx, cy) = (s / 2, s / 2);

        if obs.mice.is_empty() {
            self.old_spawns.extend(self.cur_spawn_zone.iter().copied());
            self.cur_spawn_zone.clear();
        } else if self.prev_alive == 0 {
            self.death_mids_recorded.clear();
            self.old_spawns.extend(self.cur_spawn_zone.iter().copied());
            self.cur_spawn_zone.clear();
            for m in &obs.mice {
                self.cur_spawn_zone.insert((m.x, m.y));
            }
        } else if turn - self.wave_start_turn <= 10 {
            for m in &obs.mice {
                if self.cur_spawn_zone.iter().any(|&(sx, sy)| (m.x - sx).abs() + (m.y - sy).abs() <= 4) {
                    self.cur_spawn_zone.insert((m.x, m.y));
                }
            }
        }

        for &(wx, wy) in &obs.walls {
            let idx = (wy * s + wx) as usize;
            self.world_grid[idx] = CELL_WALL;
        }
        for &(fx, fy) in &obs.cells {
            let idx = (fy * s + fx) as usize;
            if self.forbidden.contains(&(fx, fy)) {
                self.world_grid[idx] = CELL_SPAWN;
            } else if self.cur_spawn_zone.contains(&(fx, fy)) {
                self.world_grid[idx] = CELL_FLOOR;
            } else if self.world_grid[idx] == CELL_VOID {
                self.world_grid[idx] = CELL_FLOOR;
                if !self.proven_safe.contains(&(fx, fy)) {
                    self.untested_pen[idx] = 0.35;
                    if self.world_pen[idx] < 0.35 {
                        self.world_pen[idx] = 0.35;
                    }
                }
            }
            // Clear picked-up loot in visible cells unless re-populated below
            self.coins.remove(&(fx, fy));
            self.cheese.remove(&(fx, fy));
            self.boots.remove(&(fx, fy));
            self.belts.remove(&(fx, fy));
            self.armors.remove(&(fx, fy));
            self.caps.remove(&(fx, fy));
            self.bags.remove(&(fx, fy));
        }
        for &(ex, ey) in &obs.exits {
            self.exits.insert((ex, ey));
            self.world_grid[(ey * s + ex) as usize] = CELL_EXIT;
        }

        for &(x, y, amt) in &obs.coins { self.coins.insert((x, y), amt); }
        for &(x, y) in &obs.cheese { self.cheese.insert((x, y)); }
        for &(x, y) in &obs.boots { self.boots.insert((x, y)); }
        for &(x, y) in &obs.belts { self.belts.insert((x, y)); }
        for &(x, y) in &obs.armors { self.armors.insert((x, y)); }
        for &(x, y) in &obs.caps { self.caps.insert((x, y)); }
        for b in &obs.bags { self.bags.insert((b.x, b.y), b.coins); }

        for tr in &obs.traps {
            if !tr.is_ball {
                let af = if tr.active { 0 } else { turn + tr.kind.rearm_turns() };
                let prev_af = self.traps.get(&(tr.x, tr.y)).map(|x| x.1).unwrap_or(0);
                self.traps.insert((tr.x, tr.y), (tr.kind, if tr.active { 0 } else { prev_af.max(af) }));
            }
        }

        // Prune expired temp_blocked
        self.temp_blocked.retain(|_, &mut exp| turn < exp);

        // Learn wall / foreign spawn / zero-step collision from last_cmd_paths
        for mv in &obs.moves {
            if let Some(path) = self.last_cmd_paths.get(&mv.mouse_id) {
                if mv.steps < path.len() {
                    let (bx, by) = path[mv.steps];
                    let bidx = (by * s + bx) as usize;
                    match mv.reason {
                        MoveReason::Spawn => {
                            self.forbidden.insert((bx, by));
                            if bx >= 0 && bx < s && by >= 0 && by < s {
                                self.world_grid[bidx] = CELL_SPAWN;
                            }
                            let d_cur = (bx - cx) * (bx - cx) + (by - cy) * (by - cy);
                            for &(ox, oy) in &DIR_VEC {
                                let (nx, ny) = (bx + ox, by + oy);
                                if (nx - cx) * (nx - cx) + (ny - cy) * (ny - cy) > d_cur && nx >= 0 && nx < s && ny >= 0 && ny < s {
                                    let nidx = (ny * s + nx) as usize;
                                    if self.world_grid[nidx] == CELL_FLOOR && obs.mice.iter().all(|m| (m.x, m.y) != (nx, ny)) {
                                        self.forbidden.insert((nx, ny));
                                        self.world_grid[nidx] = CELL_SPAWN;
                                    }
                                }
                            }
                        }
                        MoveReason::Wall => {
                            if bx >= 0 && bx < s && by >= 0 && by < s {
                                self.world_grid[bidx] = CELL_WALL;
                                self.untested_pen[bidx] = 0.0;
                            }
                            self.proven_safe.remove(&(bx, by));
                        }
                        MoveReason::Collision if mv.steps == 0 => {
                            self.temp_blocked.insert((bx, by), turn + 6);
                        }
                        _ => {}
                    }
                }
            }
            if let Some(req) = self.last_cmd_paths.get(&mv.mouse_id).cloned() {
                if mv.steps > 0 {
                    let safe_end = if mv.reason == MoveReason::Trap || mv.reason == MoveReason::Teleport {
                        mv.steps - 1
                    } else {
                        mv.steps
                    };
                    for &(sx, sy) in req.iter().take(safe_end) {
                        self.mark_proven_safe(sx, sy);
                    }
                }
            }
            if mv.reason == MoveReason::Trap {
                self.traps.insert((mv.x, mv.y), (TrapKind::Hatch, turn - 1 + TrapKind::Hatch.rearm_turns()));
                self.proven_safe.remove(&(mv.x, mv.y));
            } else if mv.reason == MoveReason::Teleport {
                if let Some(req) = self.last_cmd_paths.get(&mv.mouse_id) {
                    if mv.steps >= 1 && mv.steps <= req.len() {
                        let tp = req[mv.steps - 1];
                        self.traps.insert(tp, (TrapKind::Teleport, turn - 1 + TrapKind::Teleport.rearm_turns()));
                        self.proven_safe.remove(&tp);
                    }
                }
            }
        }
        for m in &obs.mice {
            self.mark_proven_safe(m.x, m.y);
        }

        // Apply forbidden & old_spawns to world_grid
        for &(fx, fy) in &self.forbidden {
            if !self.cur_spawn_zone.contains(&(fx, fy)) {
                let idx = (fy * s + fx) as usize;
                if self.world_grid[idx] != CELL_WALL {
                    self.world_grid[idx] = CELL_SPAWN;
                }
            }
        }
        for &(sx, sy) in &self.old_spawns {
            let idx = (sy * s + sx) as usize;
            if self.world_grid[idx] != CELL_WALL {
                self.world_grid[idx] = CELL_SPAWN;
            }
        }

        for m in &obs.mice {
            let pos = (m.x, m.y);
            if self.mouse_last_pos.get(&m.id) == Some(&pos) {
                *self.mouse_stuck.entry(m.id).or_insert(0) += 1;
            } else {
                self.mouse_stuck.insert(m.id, 0);
            }
            self.mouse_last_pos.insert(m.id, pos);
        }
    }

    fn update_balls(&mut self, obs: &Obs, turn: i32) {
        let s = self.size;
        let mem_t = self.g.ball_memory_turns;
        let look_t = self.g.ball_lookahead_turns.max(1);

        let mut advanced: Vec<TrackedBall> = Vec::with_capacity(self.tracked_balls.len() + 8);
        for b in &self.tracked_balls {
            if turn - b.seen_turn >= mem_t {
                continue;
            }
            let mut x = b.x;
            let mut y = b.y;
            let mut d = b.facing;
            for _ in 0..BALL_SPEED {
                let (dx, dy) = DIR_VEC[d];
                let mut nx = x + dx;
                let mut ny = y + dy;
                if nx < 0 || nx >= s || ny < 0 || ny >= s || self.world_grid[(ny * s + nx) as usize] == CELL_WALL {
                    d = OPP_DIR[d];
                    let (dx2, dy2) = DIR_VEC[d];
                    nx = x + dx2;
                    ny = y + dy2;
                    if nx < 0 || nx >= s || ny < 0 || ny >= s || self.world_grid[(ny * s + nx) as usize] == CELL_WALL {
                        break;
                    }
                }
                x = nx; y = ny;
            }
            advanced.push(TrackedBall { x, y, facing: d, seen_turn: b.seen_turn, active: b.active });
        }

        for tr in &obs.traps {
            if tr.is_ball {
                advanced.retain(|b| (b.x - tr.x).abs() + (b.y - tr.y).abs() > 4);
                advanced.push(TrackedBall { x: tr.x, y: tr.y, facing: tr.facing, seen_turn: turn, active: tr.active });
            }
        }
        self.tracked_balls = advanced;

        self.ball_danger.clear();
        let lane_exp = turn + self.g.ball_lane_memory_turns;
        let max_steps = BALL_SPEED * look_t + 1;
        for b in &self.tracked_balls {
            if !b.active { continue; }
            let mut x = b.x;
            let mut y = b.y;
            let mut d = b.facing;
            self.ball_danger.insert((x, y));
            let cur_e = self.ball_lane_mem.entry((x, y)).or_insert(0);
            if lane_exp > *cur_e { *cur_e = lane_exp; }
            for step_i in 0..max_steps {
                let (dx, dy) = DIR_VEC[d];
                let mut nx = x + dx;
                let mut ny = y + dy;
                if nx < 0 || nx >= s || ny < 0 || ny >= s || self.world_grid[(ny * s + nx) as usize] == CELL_WALL {
                    d = OPP_DIR[d];
                    let (dx2, dy2) = DIR_VEC[d];
                    nx = x + dx2;
                    ny = y + dy2;
                    if nx < 0 || nx >= s || ny < 0 || ny >= s || self.world_grid[(ny * s + nx) as usize] == CELL_WALL {
                        break;
                    }
                }
                x = nx; y = ny;
                let e = self.ball_lane_mem.entry((x, y)).or_insert(0);
                if lane_exp > *e { *e = lane_exp; }
                if step_i <= BALL_SPEED {
                    self.ball_danger.insert((x, y));
                    if step_i == 0 && self.world_grid[(y * s + x) as usize] == CELL_VOID {
                        let (rdx, rdy) = DIR_VEC[OPP_DIR[d]];
                        for kb in 1..=2 {
                            let (rx, ry) = (b.x + rdx * kb, b.y + rdy * kb);
                            if rx >= 0 && rx < s && ry >= 0 && ry < s && self.world_grid[(ry * s + rx) as usize] != CELL_WALL {
                                self.ball_danger.insert((rx, ry));
                            }
                        }
                    }
                }
            }
        }
    }

    fn local_bfs_path(
        &mut self,
        start: (i32, i32),
        target: (i32, i32),
        max_steps: i32,
        allow_own_spawn: bool,
        avoid_danger: bool,
        avoid_hatches: bool,
        allow_unknown: bool,
        avoid_teleports: bool,
        turn: i32,
    ) -> Option<Vec<(i32, i32)>> {
        if start == target {
            return Some(Vec::new());
        }
        if (target.0 - start.0).abs() + (target.1 - start.1).abs() > max_steps {
            return None;
        }
        let s = self.size;
        self.bfs_epoch = self.bfs_epoch.wrapping_add(1).max(1);
        let ep = self.bfs_epoch;
        let s_idx = (start.1 * s + start.0) as usize;
        let t_idx = (target.1 * s + target.0) as usize;
        self.bfs_vis[s_idx] = ep;
        self.bfs_par[s_idx] = -1;

        let mut q = VecDeque::with_capacity(256);
        q.push_back((start.0, start.1, 0));

        while let Some((x, y, d)) = q.pop_front() {
            if d >= max_steps { continue; }
            let nd = d + 1;
            let p_idx = (y * s + x) as i32;
            for &(dx, dy) in &DIR_VEC {
                let (nx, ny) = (x + dx, y + dy);
                if nx < 0 || nx >= s || ny < 0 || ny >= s { continue; }
                let nidx = (ny * s + nx) as usize;
                if self.bfs_vis[nidx] == ep { continue; }
                let c = self.world_grid[nidx];
                if c == CELL_WALL || (c == CELL_VOID && !allow_unknown) { continue; }
                if c == CELL_SPAWN && (!allow_own_spawn || (nx - start.0).abs() + (ny - start.1).abs() > 8) {
                    continue;
                }
                if nidx != t_idx {
                    if avoid_danger && self.ball_danger.contains(&(nx, ny)) { continue; }
                    if avoid_hatches || avoid_teleports {
                        if let Some(&(tk, af)) = self.traps.get(&(nx, ny)) {
                            if turn >= af - 1 && ((avoid_hatches && tk == TrapKind::Hatch) || (avoid_teleports && tk == TrapKind::Teleport)) {
                                continue;
                            }
                        }
                    }
                }
                self.bfs_vis[nidx] = ep;
                self.bfs_par[nidx] = p_idx;
                if nidx == t_idx {
                    let mut path = Vec::new();
                    let mut cur = t_idx as i32;
                    while cur >= 0 && cur != s_idx as i32 {
                        path.push((cur % s, cur / s));
                        cur = self.bfs_par[cur as usize];
                    }
                    path.reverse();
                    return Some(path);
                }
                q.push_back((nx, ny, nd));
            }
        }
        None
    }

    fn emergency_ball_escape(
        &mut self,
        start: (i32, i32),
        speed: i32,
        allow_own_spawn: bool,
        reserved: &HashSet<(i32, i32)>,
    ) -> Option<Vec<(i32, i32)>> {
        let s = self.size;
        self.bfs_epoch = self.bfs_epoch.wrapping_add(1).max(1);
        let ep = self.bfs_epoch;
        let s_idx = (start.1 * s + start.0) as usize;
        self.bfs_vis[s_idx] = ep;
        self.bfs_par[s_idx] = -1;
        let mut q = VecDeque::with_capacity(64);
        q.push_back((start.0, start.1, 0));

        while let Some((x, y, d)) = q.pop_front() {
            if d > 0 && !self.ball_danger.contains(&(x, y)) && !reserved.contains(&(x, y)) {
                let mut path = Vec::new();
                let mut cur = (y * s + x) as i32;
                while cur >= 0 && cur != s_idx as i32 {
                    path.push((cur % s, cur / s));
                    cur = self.bfs_par[cur as usize];
                }
                path.reverse();
                return Some(path);
            }
            if d >= speed { continue; }
            for &(dx, dy) in &DIR_VEC {
                let (nx, ny) = (x + dx, y + dy);
                if nx < 0 || nx >= s || ny < 0 || ny >= s { continue; }
                let nidx = (ny * s + nx) as usize;
                if self.bfs_vis[nidx] == ep { continue; }
                let c = self.world_grid[nidx];
                if c == CELL_WALL { continue; }
                if c == CELL_SPAWN && (!allow_own_spawn || (nx - start.0).abs() + (ny - start.1).abs() > 8) {
                    continue;
                }
                self.bfs_vis[nidx] = ep;
                self.bfs_par[nidx] = (y * s + x) as i32;
                q.push_back((nx, ny, d + 1));
            }
        }
        None
    }

    fn find_dash_path(&mut self, m: &MouseView, em: &EnemyView, allow_boost: bool, turn: i32) -> Option<(Vec<(i32, i32)>, bool, i32)> {
        if m.dash_cd > 0 || em.imm > 0 || !em.seen_by.contains(&m.id) {
            return None;
        }
        let (fdx, fdy) = DIR_VEC[m.facing];
        let (stop_x, stop_y) = (em.x - fdx, em.y - fdy);
        if stop_x < 0 || stop_x >= self.size || stop_y < 0 || stop_y >= self.size {
            return None;
        }
        let stop_c = self.world_grid[(stop_y * self.size + stop_x) as usize];
        if stop_c == CELL_WALL || stop_c == CELL_VOID || self.ball_danger.contains(&(stop_x, stop_y)) {
            return None;
        }
        if let Some(&(_, af)) = self.traps.get(&(stop_x, stop_y)) {
            if turn >= af - 1 {
                return None;
            }
        }
        let base_r = DASH_BASE_RANGE + if m.boots > 0 { 2 } else { 0 };
        let max_r = base_r + if allow_boost && m.cheese >= DASH_BOOST_COST { DASH_BOOST_BONUS } else { 0 };
        if (stop_x - m.x).abs() + (stop_y - m.y).abs() > max_r {
            return None;
        }
        let in_spawn = self.is_in_own_spawn(m.x, m.y, turn);
        let mut approach = self.local_bfs_path((m.x, m.y), (stop_x, stop_y), max_r, in_spawn, true, true, false, true, turn)?;
        let used_boost = approach.len() as i32 > base_r;
        if used_boost && (!allow_boost || m.cheese < DASH_BOOST_COST) {
            return None;
        }
        approach.push((em.x, em.y));
        let dmg = dash_dmg(m.facing, em.facing);
        Some((approach, used_boost, dmg))
    }

    pub fn act(&mut self, obs: &Obs) -> TeamCmd {
        self.update_memory(obs);
        let turn = obs.turn_no;
        if obs.mice.is_empty() {
            self.evac_this_wave = 0;
            self.prev_alive = 0;
            self.prev_mice_ids.clear();
            self.path_cache.clear();
            return TeamCmd::default();
        }

        let cur_ids: HashSet<u32> = obs.mice.iter().map(|m| m.id).collect();
        if self.prev_alive == 0 {
            self.evac_this_wave = 0;
            self.wave_start_turn = turn;
            self.path_cache.clear();
            self.recent_pos.clear();
            self.visited_bags.clear();
            self.best_r.clear();
            self.last_prog_turn.clear();
            self.force_center_until.clear();
            self.loot_blacklist.clear();
        } else {
            for &gid in &self.prev_mice_ids {
                if !cur_ids.contains(&gid) {
                    if let Some(mv) = obs.moves.iter().find(|mv| mv.mouse_id == gid) {
                        if mv.alive && mv.reason != MoveReason::Dead && mv.reason != MoveReason::Recalled {
                            self.evac_this_wave += 1;
                        }
                    }
                }
            }
        }
        self.prev_alive = obs.mice.len();
        self.prev_mice_ids = cur_ids;

        // Death zones
        self.death_zones.retain(|_, &mut exp| turn < exp);
        self.ball_lane_mem.retain(|_, &mut exp| turn < exp);
        let dz_exp = turn + self.g.death_zone_turns;
        let dz_r = self.g.death_zone_radius;
        for mv in &obs.moves {
            if !mv.alive && mv.reason != MoveReason::Recalled && !self.death_mids_recorded.contains(&mv.mouse_id) {
                self.death_mids_recorded.insert(mv.mouse_id);
                for dy in -dz_r..=dz_r {
                    for dx in -dz_r..=dz_r {
                        if dx.abs() + dy.abs() <= dz_r {
                            let e = self.death_zones.entry((mv.x + dx, mv.y + dy)).or_insert(0);
                            if dz_exp > *e { *e = dz_exp; }
                        }
                    }
                }
            }
        }

        for m in &obs.mice {
            if self.bags.contains_key(&(m.x, m.y)) {
                self.visited_bags.entry(m.id).or_default().insert((m.x, m.y));
                if m.belt == 0 {
                    self.bag_depleted_eq.insert((m.x, m.y));
                }
            }
        }
        self.bag_depleted_eq.retain(|k| self.bags.contains_key(k));

        self.update_balls(obs, turn);

        // Rebuild base penalties
        for &idx in &self.dirty_pen {
            self.world_pen[idx] = self.untested_pen[idx];
        }
        self.dirty_pen.clear();
        let traps_snap: Vec<((i32, i32), TrapKind, i32)> = self.traps.iter().map(|(&p, &(k, af))| (p, k, af)).collect();
        for ((tx, ty), k, af) in traps_snap {
            if turn >= af - 1 {
                self.set_pen(tx, ty, if k == TrapKind::Hatch { 180.0 } else { 45.0 });
            }
        }
        let bd_snap: Vec<(i32, i32)> = self.ball_danger.iter().copied().collect();
        for (bx, by) in bd_snap { self.set_pen(bx, by, 1.0e6); }
        let bl_snap: Vec<((i32, i32), i32)> = self.ball_lane_mem.iter().map(|(&p, &e)| (p, e)).collect();
        for ((bx, by), e) in bl_snap {
            if turn < e && !self.ball_danger.contains(&(bx, by)) {
                self.set_pen(bx, by, 18.0);
            }
        }
        let tb_snap: Vec<(i32, i32)> = self.temp_blocked.keys().copied().collect();
        for (bx, by) in tb_snap { self.set_pen(bx, by, 35.0); }

        let (cx, cy) = (self.size / 2, self.size / 2);
        let radius = (self.size - 7) as f64 / 2.0;
        let turns_left = (obs.max_turns - turn).max(1);

        let no_prog_lim = self.g.no_progress_reset_turns;
        for m in &obs.mice {
            let dq = self.recent_pos.entry(m.id).or_insert_with(|| VecDeque::with_capacity(16));
            if dq.len() == 16 { dq.pop_front(); }
            dq.push_back((m.x, m.y));
            let r_now = (((m.x - cx) * (m.x - cx) + (m.y - cy) * (m.y - cy)) as f64).sqrt();
            let prev_best = *self.best_r.get(&m.id).unwrap_or(&1.0e9);
            if r_now < prev_best - 2.0 {
                self.best_r.insert(m.id, r_now);
                self.last_prog_turn.insert(m.id, turn);
            } else if !self.last_prog_turn.contains_key(&m.id) {
                self.last_prog_turn.insert(m.id, turn);
            }
            let uniq: HashSet<(i32, i32)> = dq.iter().copied().collect();
            let is_looping = dq.len() >= 10 && uniq.len() <= 4;
            let is_stalled = turn - self.last_prog_turn[&m.id] >= no_prog_lim;
            if (is_looping || is_stalled) && turn >= *self.force_center_until.get(&m.id).unwrap_or(&0) {
                self.force_center_until.insert(m.id, turn + 18);
                self.path_cache.remove(&m.id);
                self.last_prog_turn.insert(m.id, turn - no_prog_lim / 2);
            }
        }

        // 1. Recall
        if obs.mice.len() <= RECALL_MAX_ALIVE {
            let total_coins: i32 = obs.mice.iter().map(|m| m.coins).sum();
            let min_r = obs.mice.iter().map(|m| (((m.x - cx).pow(2) + (m.y - cy).pow(2)) as f64).sqrt()).fold(1.0e9, f64::min);
            let all_stuck = obs.mice.iter().all(|m| {
                *self.mouse_stuck.get(&m.id).unwrap_or(&0) >= 20
                    || self.recent_pos.get(&m.id).map(|q| q.len() >= 14 && q.iter().copied().collect::<HashSet<_>>().len() <= 3).unwrap_or(false)
            });
            let all_hard_stuck = obs.mice.iter().all(|m| {
                *self.mouse_stuck.get(&m.id).unwrap_or(&0) >= 24
                    || self.recent_pos.get(&m.id).map(|q| q.len() >= 16 && q.iter().copied().collect::<HashSet<_>>().len() <= 2).unwrap_or(false)
            });
            if turns_left >= 200 && turn - self.wave_start_turn >= 15 {
                if (all_hard_stuck && total_coins <= 1) || (all_stuck && total_coins == 0) {
                    return TeamCmd { recall: true, mice: Vec::new() };
                }
                let r_thr = self.g.recall_evac_threshold;
                if total_coins <= 1 && min_r >= (if self.evac_this_wave >= r_thr { self.g.recall_min_r } else { 235.0 })
                    && (self.evac_this_wave >= r_thr || (obs.mice.len() == 1 && total_coins == 0))
                {
                    return TeamCmd { recall: true, mice: Vec::new() };
                }
            }
        }

        // Build enemy dash threat map (keeping enemy IDs!)
        let mut threats: HashMap<(i32, i32), Vec<u32>> = HashMap::default();
        for em in &obs.enemies {
            if em.dash_cd > 0 { continue; }
            let (fdx, fdy) = DIR_VEC[em.facing];
            let max_r = DASH_BASE_RANGE + if em.boots > 0 { 2 } else { 0 } + if em.cheese > 0 { DASH_BOOST_BONUS } else { 0 };
            for dy in (-max_r - 1)..=(max_r + 1) {
                for dx in (-max_r - 1)..=(max_r + 1) {
                    if dx * fdx + dy * fdy < 0 { continue; }
                    let (tx, ty) = (em.x + dx, em.y + dy);
                    let (sx, sy) = (tx - fdx, ty - fdy);
                    if (sx - em.x).abs() + (sy - em.y).abs() > max_r { continue; }
                    if sx >= 0 && sx < self.size && sy >= 0 && sy < self.size && self.world_grid[(sy * self.size + sx) as usize] != CELL_WALL {
                        threats.entry((tx, ty)).or_default().push(em.id);
                    }
                }
            }
        }
        let zero_colliders: HashSet<u32> = obs.moves.iter().filter(|mv| mv.reason == MoveReason::Collision && mv.steps == 0).map(|mv| mv.mouse_id).collect();

        let mut cmds_by_id: HashMap<u32, MouseCmd> = HashMap::default();
        let mut reserved: HashSet<(i32, i32)> = HashSet::default();
        let mut decided: HashSet<u32> = HashSet::default();

        // 2. Emergency ball escape first, then immediate heal
        for m in &obs.mice {
            if self.ball_danger.contains(&(m.x, m.y)) {
                let in_sp = self.is_in_own_spawn(m.x, m.y, turn);
                if let Some(esc) = self.emergency_ball_escape((m.x, m.y), m.speed, in_sp, &reserved) {
                    let end = *esc.last().unwrap();
                    cmds_by_id.insert(m.id, MouseCmd { id: m.id, path: esc, target: None, boost: false, heal: 0, facing: None });
                    reserved.insert(end);
                    decided.insert(m.id);
                }
            }
        }

        for m in &obs.mice {
            if decided.contains(&m.id) { continue; }
            let heal_thr = if m.coins >= 3 { self.g.carrier_heal_hp } else if m.cheese >= 2 { self.g.surplus_cheese_heal_hp } else { self.g.heal_hp_threshold };
            if m.hp <= heal_thr && m.cheese >= 1 && !self.ball_danger.contains(&(m.x, m.y)) {
                let qty = if m.hp <= 45 && m.cheese >= 2 { 2 } else { 1 };
                cmds_by_id.insert(m.id, MouseCmd { id: m.id, path: Vec::new(), target: None, boost: false, heal: qty, facing: None });
                reserved.insert((m.x, m.y));
                decided.insert(m.id);
            }
        }

        // 3. Full squad combat: 2v1/3v1 focus-fire, armor strip, counterdash_policy, bodyguards
        let carriers: Vec<(i32, i32)> = obs.mice.iter().filter(|m| m.coins >= 3).map(|m| (m.x, m.y)).collect();
        let in_ring_hunt = turn - self.wave_start_turn < self.g.spawn_ring_hunt_turns;
        let eff_combat_detour = if in_ring_hunt { self.g.combat_detour.max(22.0) } else { self.g.combat_detour };

        if self.g.enable_combat && !obs.enemies.is_empty() {
            let max_c_fight = self.g.carrier_coin_protect.min(self.g.express_coins);
            let cd_pol = self.g.counterdash_policy;
            // Tuple: (ev, eid, chosen_group: Vec<(mid, path, boost, stop)>)
            let mut scored: Vec<(f64, u32, Vec<(u32, Vec<(i32, i32)>, bool, (i32, i32))>)> = Vec::new();

            for em in &obs.enemies {
                if em.imm > 0 { continue; }
                let near_carrier = self.g.protect_carrier_fight && carriers.iter().any(|&(cx0, cy0)| (em.x - cx0).abs() + (em.y - cy0).abs() <= 10);
                // Opt: (mouse, dpath, used_boost, raw_dmg, stop, self_threat, has_armor_m)
                let mut opts: Vec<(&MouseView, Vec<(i32, i32)>, bool, i32, (i32, i32), bool, bool)> = Vec::new();
                for m in &obs.mice {
                    if decided.contains(&m.id) || m.coins >= max_c_fight || m.hp < self.g.combat_min_hp {
                        continue;
                    }
                    let d_me = (em.x - m.x).abs() + (em.y - m.y).abs();
                    let r_e = (((em.x - cx).pow(2) + (em.y - cy).pow(2)) as f64).sqrt();
                    let r_m = (((m.x - cx).pow(2) + (m.y - cy).pow(2)) as f64).sqrt();
                    if !near_carrier && (d_me as f64) + (r_e - r_m) > eff_combat_detour + 4.0 {
                        continue;
                    }
                    if let Some((dpath, used_boost, raw_dmg)) = self.find_dash_path(m, em, self.g.allow_boost_kill, turn) {
                        let stop = if dpath.len() >= 2 { dpath[dpath.len() - 2] } else { (m.x, m.y) };
                        if reserved.contains(&stop) { continue; }
                        let st_list = threats.get(&stop);
                        if let Some(lst) = st_list {
                            if lst.iter().any(|&tid| tid != em.id) { continue; }
                        }
                        let self_thr = st_list.map(|lst| lst.iter().any(|&tid| tid == em.id)).unwrap_or(false);
                        if self_thr && cd_pol <= 0 { continue; }
                        opts.push((m, dpath, used_boost, raw_dmg, stop, self_thr, m.armor > 0));
                    }
                }
                if opts.is_empty() { continue; }

                let counter_ok = |grp: &[usize], kill_flag: bool| -> bool {
                    for &oi in grp {
                        if !opts[oi].5 { continue; }
                        if cd_pol == 0 { return false; }
                        if cd_pol == 1 && !opts[oi].6 { return false; }
                        if cd_pol >= 2 && !(kill_flag || opts[oi].6) { return false; }
                    }
                    true
                };

                let mut chosen: Option<Vec<usize>> = None;
                let mut is_kill = false;
                let mut is_tact = false;
                let max_n = if self.g.focus_fire_joint { 3.min(opts.len()) } else { 1 };

                'nloop: for n in 1..=max_n {
                    let mut best_cost = (i32::MAX, i32::MAX, i32::MAX);
                    let mut best_g: Option<Vec<usize>> = None;
                    let len = opts.len();
                    if n == 1 {
                        for i in 0..len {
                            let grp = [i];
                            if opts[i].2 && !boost_worth_it(opts[i].0, em, true) { continue; }
                            if !counter_ok(&grp, true) { continue; }
                            let dmg = opts[i].3;
                            let eff = dmg - if em.armor > 0 { dmg } else { 0 };
                            if eff < em.hp { continue; }
                            if em.dash_cd <= 0 && dmg < 50 && !near_carrier && !opts[i].6 { continue; }
                            let cost = (if opts[i].2 { 1 } else { 0 }, 1, -eff);
                            if cost < best_cost { best_cost = cost; best_g = Some(vec![i]); }
                        }
                    } else if n == 2 {
                        for i in 0..len {
                            for j in (i + 1)..len {
                                if opts[i].4 == opts[j].4 { continue; }
                                if (opts[i].2 && !boost_worth_it(opts[i].0, em, true)) || (opts[j].2 && !boost_worth_it(opts[j].0, em, true)) { continue; }
                                let grp = [i, j];
                                if !counter_ok(&grp, true) { continue; }
                                let sum_d = opts[i].3 + opts[j].3;
                                let max_d = opts[i].3.max(opts[j].3);
                                let eff = sum_d - if em.armor > 0 { max_d } else { 0 };
                                if eff < em.hp { continue; }
                                let bc = (if opts[i].2 { 1 } else { 0 }) + (if opts[j].2 { 1 } else { 0 });
                                let cost = (bc, 2, -eff);
                                if cost < best_cost { best_cost = cost; best_g = Some(vec![i, j]); }
                            }
                        }
                    } else {
                        for i in 0..len {
                            for j in (i + 1)..len {
                                if opts[i].4 == opts[j].4 { continue; }
                                for k in (j + 1)..len {
                                    if opts[k].4 == opts[i].4 || opts[k].4 == opts[j].4 { continue; }
                                    if (opts[i].2 && !boost_worth_it(opts[i].0, em, true)) || (opts[j].2 && !boost_worth_it(opts[j].0, em, true)) || (opts[k].2 && !boost_worth_it(opts[k].0, em, true)) { continue; }
                                    let grp = [i, j, k];
                                    if !counter_ok(&grp, true) { continue; }
                                    let sum_d = opts[i].3 + opts[j].3 + opts[k].3;
                                    let max_d = opts[i].3.max(opts[j].3).max(opts[k].3);
                                    let eff = sum_d - if em.armor > 0 { max_d } else { 0 };
                                    if eff < em.hp { continue; }
                                    let bc = (if opts[i].2 { 1 } else { 0 }) + (if opts[j].2 { 1 } else { 0 }) + (if opts[k].2 { 1 } else { 0 });
                                    let cost = (bc, 3, -eff);
                                    if cost < best_cost { best_cost = cost; best_g = Some(vec![i, j, k]); }
                                }
                            }
                        }
                    }
                    if let Some(bg) = best_g {
                        chosen = Some(bg);
                        is_kill = true;
                        break 'nloop;
                    }
                }

                if !is_kill && self.g.armor_strip_2v1 && em.armor > 0 && em.dash_cd > 0 && opts.len() >= 2 {
                    let mut best_sc = i32::MAX;
                    let mut best_pair = None;
                    for i in 0..opts.len() {
                        if opts[i].2 || opts[i].5 || opts[i].0.hp < 80 { continue; }
                        for j in (i + 1)..opts.len() {
                            if opts[j].2 || opts[j].5 || opts[j].0.hp < 80 || opts[i].4 == opts[j].4 { continue; }
                            if opts[i].3.max(opts[j].3) >= 50 {
                                let sc = -(opts[i].3 + opts[j].3);
                                if sc < best_sc { best_sc = sc; best_pair = Some(vec![i, j]); }
                            }
                        }
                    }
                    if let Some(bp) = best_pair { chosen = Some(bp); is_tact = true; }
                }

                if !is_kill && !is_tact && self.g.combat_poke_50 && em.armor == 0 && em.dash_cd > 0 {
                    let mut best_i = None;
                    let mut best_d = 0;
                    for i in 0..opts.len() {
                        if !opts[i].2 && opts[i].3 >= 50 && counter_ok(&[i], false) && opts[i].3 > best_d {
                            best_d = opts[i].3; best_i = Some(i);
                        }
                    }
                    if let Some(bi) = best_i { chosen = Some(vec![bi]); is_tact = true; }
                }

                if is_kill || is_tact {
                    if let Some(grp) = chosen {
                        let e_eq = (em.boots > 0) as i32 + (em.belt > 0) as i32 + (em.armor > 0) as i32 + (em.cap > 0) as i32;
                        let dm = if em.dash_cd > 0 { 1.0 } else { 0.70 };
                        let mut ev = if is_kill { 45.0 + (em.coins as f64) * 14.0 + (e_eq as f64) * 10.0 } else { 18.0 + (em.coins as f64) * 4.0 } * dm;
                        if near_carrier { ev += 35.0; }
                        let packed = grp.into_iter().map(|oi| (opts[oi].0.id, opts[oi].1.clone(), opts[oi].2, opts[oi].4)).collect();
                        scored.push((ev, em.id, packed));
                    }
                }
            }

            scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
            for (_, eid, grp) in scored {
                if grp.iter().any(|x| decided.contains(&x.0) || reserved.contains(&x.3)) { continue; }
                for (mid, dpath, boost, stop) in grp {
                    cmds_by_id.insert(mid, MouseCmd { id: mid, path: dpath, target: Some(eid), boost, heal: 0, facing: None });
                    reserved.insert(stop);
                    decided.insert(mid);
                }
            }
        }

        // 4. Armor-train loot + express delivery
        let mut rem_idx: Vec<usize> = (0..obs.mice.len()).filter(|&i| !decided.contains(&obs.mice[i].id)).collect();
        rem_idx.sort_by(|&a, &b| {
            let ma = &obs.mice[a];
            let mb = &obs.mice[b];
            mb.coins.cmp(&ma.coins).then_with(|| {
                let da = (ma.x - cx).pow(2) + (ma.y - cy).pow(2);
                let db = (mb.x - cx).pow(2) + (mb.y - cy).pow(2);
                da.cmp(&db)
            })
        });

        let mut escort_tgt: HashMap<u32, (i32, i32)> = HashMap::default();
        if self.g.escort_radius > 0 && rem_idx.len() >= 2 {
            if let Some(&vip_i) = rem_idx.iter().filter(|&&i| obs.mice[i].coins >= 3).max_by_key(|&&i| {
                let vm = &obs.mice[i];
                (vm.coins, -((vm.x - cx).pow(2) + (vm.y - cy).pow(2)))
            }) {
                let vip = &obs.mice[vip_i];
                if let Some(&g_i) = rem_idx.iter().filter(|&&i| {
                    let gm = &obs.mice[i];
                    gm.id != vip.id && gm.coins <= 1 && gm.hp >= 75
                }).min_by_key(|&&i| (obs.mice[i].x - vip.x).abs() + (obs.mice[i].y - vip.y).abs()) {
                    let gm = &obs.mice[g_i];
                    if (gm.x - vip.x).abs() + (gm.y - vip.y).abs() > self.g.escort_radius {
                        escort_tgt.insert(gm.id, (vip.x, vip.y));
                    }
                }
            }
        }

        self.loot_blacklist.retain(|_, &mut exp| turn < exp);

        let mut claimed_loot: HashSet<(i32, i32)> = HashSet::default();
        let known_exits: Vec<(i32, i32)> = self.exits.iter().copied().collect();
        let mut fan_slots: HashMap<u32, usize> = HashMap::default();
        for (slot, &i) in rem_idx.iter().enumerate() {
            fan_slots.insert(obs.mice[i].id, slot);
        }

        let coins_snap: Vec<((i32, i32), i32)> = self.coins.iter().map(|(&p, &a)| (p, a)).collect();
        let cheese_snap: Vec<(i32, i32)> = self.cheese.iter().copied().collect();
        let bags_snap: Vec<(i32, i32)> = self.bags.keys().copied().collect();
        let caps_snap: Vec<(i32, i32)> = self.caps.iter().copied().collect();
        let belts_snap: Vec<(i32, i32)> = self.belts.iter().copied().collect();
        let boots_snap: Vec<(i32, i32)> = self.boots.iter().copied().collect();
        let armors_snap: Vec<(i32, i32)> = self.armors.iter().copied().collect();

        for &mi in &rem_idx {
            let m = &obs.mice[mi];
            let mid = m.id;
            let has_boots = m.boots > 0;
            let has_belt = m.belt > 0;
            let has_armor = m.armor > 0;
            let has_cap = m.cap > 0;
            let coin_cap = BASE_COIN_CAP + if has_belt { BELT_BONUS } else { 0 };
            let cheese_cap = BASE_CHEESE_CAP + if has_belt { BELT_BONUS } else { 0 };
            let in_spawn = self.is_in_own_spawn(m.x, m.y, turn);
            let hp_low_no_cap = m.hp <= 50 && !has_cap;
            let r_me = (((m.x - cx).pow(2) + (m.y - cy).pow(2)) as f64).sqrt();
            let force_center = turn < *self.force_center_until.get(&mid).unwrap_or(&0);

            let (nearest_exit, est_turns) = if let Some(&ex) = known_exits.iter().min_by_key(|&&(ex, ey)| (ex - m.x).abs() + (ey - m.y).abs()) {
                let d = ((ex.0 - m.x).abs() + (ex.1 - m.y).abs()) as f64;
                (Some(ex), d * 1.35 / (m.speed as f64).max(4.0))
            } else {
                (None, (r_me * 1.75) / (m.speed as f64).max(4.0))
            };

            let mut express_mode = force_center
                || m.coins >= self.g.express_coins
                || m.coins >= coin_cap
                || (m.coins >= 4 && r_me < self.g.express_r_inner)
                || (m.coins >= 1 && (turns_left as f64) <= est_turns + (self.g.return_slack_turns as f64));

            let target_goal = if let Some(ne) = nearest_exit {
                if r_me < 35.0 && (m.coins >= 2 || (turns_left as f64) <= (self.g.return_slack_turns as f64) + 30.0) {
                    express_mode = true;
                }
                ne
            } else if let Some(&et) = escort_tgt.get(&mid).filter(|_| !express_mode) {
                et
            } else if self.g.fan_spread_rad > 0.02 && !express_mode && r_me > self.g.fan_inner_r && rem_idx.len() >= 2 {
                let base_ang = ((cy - m.y) as f64).atan2((cx - m.x) as f64);
                let offset = (fan_slots[&mid] as f64 - 0.5 * (rem_idx.len() as f64 - 1.0)) * self.g.fan_spread_rad;
                let ang = base_ang + offset;
                let r_tgt = (r_me - 90.0).max(60.0);
                let gx = ((cx as f64 - ang.cos() * r_tgt).round() as i32).clamp(2, self.size - 3);
                let gy = ((cy as f64 - ang.sin() * r_tgt).round() as i32).clamp(2, self.size - 3);
                let cg = self.world_grid[(gy * self.size + gx) as usize];
                if cg != CELL_WALL && cg != CELL_SPAWN { (gx, gy) } else { (cx, cy) }
            } else {
                (cx, cy)
            };

            let mut loot_cands: Vec<(f64, (i32, i32))> = Vec::new();
            let max_ld = self.g.max_loot_dist;
            let loot_cd = self.g.failed_loot_cooldown;
            let mut consider = |tx: i32, ty: i32, base_val: f64, max_det: f64, allow_rec: bool, allow_dz: bool, allow_bl: bool| {
                if force_center || claimed_loot.contains(&(tx, ty)) || self.ball_danger.contains(&(tx, ty)) {
                    return;
                }
                if loot_cd > 0 && *self.loot_blacklist.get(&(mid, (tx, ty))).unwrap_or(&0) > turn {
                    return;
                }
                if !allow_dz && *self.death_zones.get(&(tx, ty)).unwrap_or(&0) > turn {
                    return;
                }
                if !allow_bl && *self.ball_lane_mem.get(&(tx, ty)).unwrap_or(&0) > turn {
                    return;
                }
                if !allow_rec && self.recent_pos.get(&mid).map(|q| q.contains(&(tx, ty))).unwrap_or(false) {
                    return;
                }
                if let Some(&(TrapKind::Hatch, af)) = self.traps.get(&(tx, ty)) {
                    if turn >= af - 1 && hp_low_no_cap { return; }
                }
                let d = (tx - m.x).abs() + (ty - m.y).abs();
                if d == 0 || d > max_ld { return; }
                let r_it = (((tx - cx).pow(2) + (ty - cy).pow(2)) as f64).sqrt();
                let max_out = if hp_low_no_cap && m.cheese == 0 { 10.0 } else { self.g.max_loot_outward_dr };
                if r_it > r_me + max_out { return; }
                let det = (d as f64) + (r_it - r_me);
                if det > max_det { return; }
                let sc = base_val / ((d as f64) + det.max(0.0) * 0.7).max(2.5);
                loot_cands.push((sc, (tx, ty)));
            };

            let bag_need = m.coins < coin_cap || !has_belt || !has_boots || !has_cap;
            let bag_det = if hp_low_no_cap && m.cheese == 0 {
                if express_mode { 28.0 } else { 38.0 }
            } else if express_mode {
                if !has_belt && m.coins >= self.g.express_coins { 8.0 } else { 0.0 }
            } else if bag_need { self.g.bag_detour } else { 0.0 };
            if bag_det > 0.0 {
                for &(bx, by) in &bags_snap {
                    if self.visited_bags.get(&mid).map(|s| s.contains(&(bx, by))).unwrap_or(false) { continue; }
                    if express_mode && !(hp_low_no_cap && m.cheese == 0) && self.bag_depleted_eq.contains(&(bx, by)) { continue; }
                    let bv = if !has_cap || !has_belt || !has_boots { 96.0 } else { 65.0 } * self.g.bag_priority_mult;
                    consider(bx, by, bv, bag_det, false, false, false);
                }
            }

            if m.coins < coin_cap {
                let c_det = if express_mode { 4.0 }
                else if m.coins == 0 && r_me < 140.0 && turns_left > 240 { 38.0 }
                else if r_me > 130.0 { self.g.coin_detour } else { self.g.coin_detour_inner };
                for &((kx, ky), amt) in &coins_snap {
                    consider(kx, ky, 48.0 * (amt.min(coin_cap - m.coins) as f64), c_det, false, false, false);
                }
            }

            if m.cheese < cheese_cap && (m.cheese < self.g.cheese_target || (m.hp <= 50 && m.cheese == 0)) {
                let (ch_det, ch_val) = if m.cheese == 0 {
                    let det = if express_mode && m.hp <= 50 { 28.0 } else if express_mode { 10.0 } else if hp_low_no_cap { 45.0 } else { self.g.cheese_detour_zero };
                    (det, if hp_low_no_cap { 110.0 } else { 64.0 })
                } else if m.cheese < 2 {
                    (if express_mode { 10.0 } else { self.g.cheese_detour_one }, 36.0)
                } else {
                    (if express_mode { 0.0 } else { (self.g.cheese_detour_one * 0.5).max(6.0) }, 22.0)
                };
                if ch_det > 0.0 {
                    for &(kx, ky) in &cheese_snap {
                        consider(kx, ky, ch_val * self.g.cheese_priority_mult, ch_det, false, hp_low_no_cap && m.cheese == 0, false);
                    }
                }
            }

            if !express_mode {
                let eq_det = self.g.equip_detour;
                if !has_cap { for &(kx, ky) in &caps_snap { consider(kx, ky, 92.0 * self.g.cap_priority_mult, eq_det, false, false, false); } }
                if !has_belt { for &(kx, ky) in &belts_snap { consider(kx, ky, 88.0 * self.g.belt_priority_mult, eq_det, false, false, false); } }
                if !has_boots { for &(kx, ky) in &boots_snap { consider(kx, ky, 76.0 * self.g.boots_priority_mult, eq_det, false, false, false); } }
                if !has_armor { for &(kx, ky) in &armors_snap { consider(kx, ky, 36.0, eq_det * 0.7, false, false, false); } }
            }

            if self.g.enable_combat && self.g.enable_intercept && !express_mode
                && m.coins < self.g.carrier_coin_protect && m.hp >= self.g.combat_min_hp && m.dash_cd <= 1
            {
                for em in &obs.enemies {
                    if em.imm > 0 { continue; }
                    let d = (em.x - m.x).abs() + (em.y - m.y).abs();
                    if d > self.g.intercept_max_dist || d <= 1 { continue; }
                    let r_e = (((em.x - cx).pow(2) + (em.y - cy).pow(2)) as f64).sqrt();
                    let near_c = self.g.protect_carrier_fight && carriers.iter().any(|&(cx0, cy0)| (em.x - cx0).abs() + (em.y - cy0).abs() <= 10);
                    if !near_c && (d as f64) + (r_e - r_me) > eff_combat_detour { continue; }
                    let allies_near = obs.mice.iter().filter(|al| (al.x - em.x).abs() + (al.y - em.y).abs() <= 13).count();
                    if em.hp <= 75 || em.coins >= 2 || allies_near >= 2 || near_c || in_ring_hunt {
                        let (efx, efy) = DIR_VEC[em.facing];
                        for sb in [2, 1, 3] {
                            let (bx, by) = (em.x - efx * sb, em.y - efy * sb);
                            if bx >= 0 && bx < self.size && by >= 0 && by < self.size && self.world_grid[(by * self.size + bx) as usize] == CELL_FLOOR {
                                let bon = if near_c { 35.0 } else { 0.0 };
                                consider(bx, by, 68.0 + (em.coins as f64) * 14.0 + bon, eff_combat_detour, true, true, true);
                                break;
                            }
                        }
                    }
                }
            }

            let mut full_path: Vec<(i32, i32)> = Vec::new();
            if !loot_cands.is_empty() {
                loot_cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
                let max_tries = if loot_cd > 0 { 3 } else { 1 };
                let mut tried = 0;
                for &(_, lt) in &loot_cands {
                    tried += 1;
                    if let Some(pl) = self.local_bfs_path((m.x, m.y), lt, max_ld + 18, in_spawn, true, true, true, false, turn) {
                        full_path = pl;
                        claimed_loot.insert(lt);
                        break;
                    }
                    if loot_cd > 0 {
                        self.loot_blacklist.insert((mid, lt), turn + loot_cd);
                    }
                    if tried >= max_tries { break; }
                }
            }

            let mut reroute_bak: Vec<(usize, f32)> = Vec::new();
            if self.g.blocked_corridor_policy == 2 && (zero_colliders.contains(&mid) || *self.mouse_stuck.get(&mid).unwrap_or(&0) >= 2) {
                self.path_cache.remove(&mid);
                for &(rx, ry) in &reserved {
                    if rx >= 0 && rx < self.size && ry >= 0 && ry < self.size && (rx, ry) != (m.x, m.y) {
                        let idx = (ry * self.size + rx) as usize;
                        reroute_bak.push((idx, self.world_pen[idx]));
                        self.world_pen[idx] += 60.0;
                    }
                }
            }

            if full_path.is_empty() {
                // Check cache first
                let mut used_cache = false;
                if let Some((ct, cp)) = self.path_cache.get(&mid) {
                    if *ct == target_goal && !cp.is_empty() {
                        if let Some(pos_i) = cp.iter().take(10).position(|&p| p == (m.x, m.y)) {
                            let rem = cp[(pos_i + 1)..].to_vec();
                            if rem.iter().take(8).all(|&(px, py)| {
                                let g = self.world_grid[(py * self.size + px) as usize];
                                g != CELL_WALL && !self.ball_danger.contains(&(px, py))
                            }) && !rem.is_empty() {
                                full_path = rem;
                                used_cache = true;
                            }
                        }
                    }
                }
                if !used_cache {
                    let uk = if hp_low_no_cap && m.cheese == 0 { self.g.fragile_uk_cost.max(1.75) as f32 } else { self.g.unknown_cost as f32 };
                    full_path = self.astar.plan(
                        &self.world_grid, &self.world_pen, (m.x, m.y), target_goal, in_spawn,
                        uk, self.g.h_weight as f32, 250000, cx as f32, cy as f32, radius as f32, 0.0,
                    );
                    if !full_path.is_empty() {
                        self.path_cache.insert(mid, (target_goal, full_path.clone()));
                    } else {
                        self.path_cache.remove(&mid);
                    }
                }
            }
            for (idx, old_v) in reroute_bak { self.world_pen[idx] = old_v; }

            let mut pref_vec = None;
            if let Some(ne) = obs.enemies.iter().min_by_key(|e| (e.x - m.x).abs() + (e.y - m.y).abs()) {
                if (ne.x - m.x).abs() + (ne.y - m.y).abs() <= 12 {
                    let dx_e = ne.x - m.x;
                    let dy_e = ne.y - m.y;
                    if dx_e != 0 || dy_e != 0 {
                        pref_vec = Some(if dx_e.abs() >= dy_e.abs() { (dx_e.signum(), 0) } else { (0, dy_e.signum()) });
                    }
                }
            }

            let spd = m.speed as usize;
            let avoid_thr = express_mode || m.coins >= self.g.carrier_coin_protect;
            let mut step_path: Vec<(i32, i32)> = if self.ball_danger.contains(&(m.x, m.y)) {
                self.emergency_ball_escape((m.x, m.y), m.speed, in_spawn, &reserved).unwrap_or_default()
            } else {
                let mut sp: Vec<(i32, i32)> = full_path.iter().take(spd).copied().collect();
                if let Some(bi) = sp.iter().position(|c| self.ball_danger.contains(c)) {
                    sp.truncate(bi);
                }
                if let Some(ei) = sp.iter().position(|&(ex_i, ey_i)| {
                    ex_i >= 0 && ex_i < self.size && ey_i >= 0 && ey_i < self.size
                        && self.world_grid[(ey_i * self.size + ex_i) as usize] == CELL_EXIT
                        && !reserved.contains(&(ex_i, ey_i))
                }) {
                    sp.truncate(ei + 1);
                } else {
                    if avoid_thr && !sp.is_empty() && threats.contains_key(sp.last().unwrap()) {
                        if let Some(si) = (0..sp.len()).rev().find(|&i| !threats.contains_key(&sp[i]) && !reserved.contains(&sp[i])) {
                            sp.truncate(si + 1);
                        }
                    }
                    while !sp.is_empty() && reserved.contains(sp.last().unwrap()) {
                        sp.pop();
                    }
                }
                sp
            };

            if step_path.is_empty() && self.g.blocked_corridor_policy >= 1 && !full_path.is_empty() && reserved.contains(&(m.x, m.y)) {
                for &(dx, dy) in &DIR_VEC {
                    let (nx, ny) = (m.x + dx, m.y + dy);
                    if nx < 0 || nx >= self.size || ny < 0 || ny >= self.size { continue; }
                    let cg = self.world_grid[(ny * self.size + nx) as usize];
                    if cg == CELL_WALL || (cg == CELL_SPAWN && !in_spawn) { continue; }
                    if reserved.contains(&(nx, ny)) || self.ball_danger.contains(&(nx, ny)) { continue; }
                    if let Some(&(TrapKind::Hatch, af)) = self.traps.get(&(nx, ny)) {
                        if turn >= af - 1 { continue; }
                    }
                    step_path.push((nx, ny));
                    break;
                }
            }

            if self.g.fog_probe_steps > 0 && !step_path.is_empty() {
                let mut unk = 0;
                let mut cut = step_path.len();
                for (si, &(sx_i, sy_i)) in step_path.iter().enumerate() {
                    if sx_i >= 0 && sx_i < self.size && sy_i >= 0 && sy_i < self.size {
                        if self.world_grid[(sy_i * self.size + sx_i) as usize] == CELL_VOID {
                            unk += 1;
                            if unk > self.g.fog_probe_steps {
                                cut = si.max(1);
                                break;
                            }
                        }
                    }
                }
                step_path.truncate(cut);
            }

            if !step_path.is_empty() {
                let end = *step_path.last().unwrap();
                cmds_by_id.insert(mid, MouseCmd { id: mid, path: step_path, target: None, boost: false, heal: 0, facing: None });
                reserved.insert(end);
                if self.g.ally_path_penalty > 0.0 {
                    let ap = self.g.ally_path_penalty as f32;
                    for &(px, py) in full_path.iter().take(20) {
                        if px >= 0 && px < self.size && py >= 0 && py < self.size {
                            let idx = (py * self.size + px) as usize;
                            if self.world_pen[idx] < 10.0 {
                                if self.world_pen[idx] <= self.untested_pen[idx] { self.dirty_pen.push(idx); }
                                let add_p = if self.proven_safe.contains(&(px, py)) { ap * 0.08 } else { ap };
                                self.world_pen[idx] += add_p;
                            }
                        }
                    }
                }
            } else if let Some(pv) = pref_vec {
                if let Some(d_i) = DIR_VEC.iter().position(|&v| v == pv) {
                    cmds_by_id.insert(mid, MouseCmd { id: mid, path: Vec::new(), target: None, boost: false, heal: 0, facing: Some(d_i) });
                }
                reserved.insert((m.x, m.y));
            } else {
                reserved.insert((m.x, m.y));
            }
        }

        self.last_cmd_paths.clear();
        for (&mid, mc) in &cmds_by_id {
            if !mc.path.is_empty() {
                self.last_cmd_paths.insert(mid, mc.path.clone());
            }
        }
        TeamCmd { recall: false, mice: cmds_by_id.into_values().collect() }
    }
}

/// Fast greedy/tactical opponent bots so 25-team 823x823 matches run in milliseconds
/// while creating realistic coin/loot competition, combat threats, and center pressure.
pub struct FastBotAgent {
    role: usize, // 0=rusher, 1=farmer, 2=hunter
    size: i32,
    rng: Rng,
    known_traps: HashSet<(i32, i32)>,
}

impl FastBotAgent {
    pub fn new(role: usize, size: i32, seed: u64) -> Self {
        Self { role, size, rng: Rng::new(seed), known_traps: HashSet::default() }
    }

    pub fn act(&mut self, obs: &Obs) -> TeamCmd {
        for tr in &obs.traps {
            if !tr.is_ball && tr.active {
                self.known_traps.insert((tr.x, tr.y));
            }
        }
        let cx = self.size / 2;
        let cy = self.size / 2;
        if obs.mice.len() <= 1 && obs.mice.iter().map(|m| m.coins).sum::<i32>() == 0 && self.rng.f64() < 0.05 {
            return TeamCmd { recall: true, mice: Vec::new() };
        }
        let mut cmds = Vec::with_capacity(obs.mice.len());
        let mut res: HashSet<(i32, i32)> = HashSet::default();
        for m in &obs.mice {
            if m.hp <= 50 && m.cheese > 0 {
                cmds.push(MouseCmd { id: m.id, path: Vec::new(), target: None, boost: false, heal: 1, facing: None });
                res.insert((m.x, m.y));
                continue;
            }
            if m.dash_cd == 0 && (self.role == 2 || m.coins <= 1) {
                if let Some(em) = obs.enemies.iter().find(|e| e.imm == 0 && e.seen_by.contains(&m.id) && (e.x - m.x).abs() + (e.y - m.y).abs() <= 7) {
                    let (fdx, fdy) = DIR_VEC[m.facing];
                    let (sx, sy) = (em.x - fdx, em.y - fdy);
                    let mut path = Vec::new();
                    let (mut px, mut py) = (m.x, m.y);
                    while (px, py) != (sx, sy) && path.len() < 8 {
                        if px != sx { px += (sx - px).signum(); } else { py += (sy - py).signum(); }
                        path.push((px, py));
                    }
                    if (px, py) == (sx, sy) && !res.contains(&(sx, sy)) {
                        path.push((em.x, em.y));
                        cmds.push(MouseCmd { id: m.id, path, target: Some(em.id), boost: false, heal: 0, facing: None });
                        res.insert((sx, sy));
                        continue;
                    }
                }
            }
            let tgt = if m.coins >= 4 || self.role == 0 {
                (cx, cy)
            } else if let Some(&(kx, ky, _)) = obs.coins.iter().min_by_key(|&&(x, y, _)| (x - m.x).abs() + (y - m.y).abs()) {
                (kx, ky)
            } else {
                (cx, cy)
            };
            let mut path = Vec::new();
            let (mut px, mut py) = (m.x, m.y);
            for _ in 0..m.speed {
                let mut best = None;
                let mut best_sc = i32::MAX;
                for &(dx, dy) in &DIR_VEC {
                    let (nx, ny) = (px + dx, py + dy);
                    if nx < 0 || nx >= self.size || ny < 0 || ny >= self.size { continue; }
                    if obs.walls.contains(&(nx, ny)) || self.known_traps.contains(&(nx, ny)) || res.contains(&(nx, ny)) { continue; }
                    let d = (tgt.0 - nx).abs() + (tgt.1 - ny).abs() + if self.rng.f64() < 0.15 { 2 } else { 0 };
                    if d < best_sc { best_sc = d; best = Some((nx, ny)); }
                }
                if let Some((nx, ny)) = best {
                    px = nx; py = ny;
                    path.push((px, py));
                    if (px, py) == tgt { break; }
                } else { break; }
            }
            if !path.is_empty() {
                res.insert(*path.last().unwrap());
                cmds.push(MouseCmd { id: m.id, path, target: None, boost: false, heal: 0, facing: None });
            }
        }
        TeamCmd { recall: false, mice: cmds }
    }
}
