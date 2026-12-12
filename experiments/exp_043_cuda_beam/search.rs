// Rank and deduplicate whole-squad continuations. Only scores, hashes and indices
// cross the device boundary between plies. World snapshots stay on the GPU.
use std::{collections::HashSet, ffi::c_void, ptr, slice};

#[repr(C)]
pub struct Input {
    grid: *const u8,
    units: *const i32,
    loot: *const i32,
    actions: *const i32,
    prior: *const f32,
    width: i32,
    height: i32,
    units_count: i32,
    allies: i32,
    items: i32,
    roots: i32,
    opponent_model: i32,
    base_dash: i32,
    use_leaf: i32,
    leaf: [f32; 8],
}

impl Input {
    fn supported(&self) -> bool {
        (1..=512).contains(&self.roots)
            && (1..=32).contains(&self.units_count)
            && (1..=self.units_count).contains(&self.allies)
            && (0..=64-self.units_count).contains(&self.items)
            && self.width > 0 && self.height > 0
            && self.width.checked_mul(self.height).is_some()
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Value {
    score: f32,
    root: i32,
    hash: u64,
}

extern "C" {
    fn gpu_open(input: *const Input, capacity: i32, ctx: *mut *mut c_void) -> i32;
    fn gpu_step(ctx: *mut c_void, depth: i32, count: i32, scores: *mut Value) -> i32;
    fn gpu_keep(ctx: *mut c_void, ids: *const i32, count: i32) -> i32;
    fn gpu_set_weights(ctx: *mut c_void, weights: *const f32) -> i32;
    fn gpu_close(ctx: *mut c_void);
    fn gpu_debug(input: *const Input, depth: i32, scenario: i32, units: *mut i32,
                 loot: *mut i32, count: *mut i32) -> i32;
}

struct Workspace(*mut c_void);
impl Drop for Workspace {
    fn drop(&mut self) {
        unsafe { gpu_close(self.0) }
    }
}

#[no_mangle]
pub unsafe extern "C" fn search(input: *const Input, width: i32, depth: i32,
                                result: *mut f32, transitions: *mut i32) -> i32 {
    search_weighted(input,width,depth,result,transitions,ptr::null())
}

#[no_mangle]
pub unsafe extern "C" fn search_weighted(input:*const Input,width:i32,depth:i32,
        result:*mut f32,transitions:*mut i32,weights:*const f32)->i32 {
    search_reserved(input,width,depth,result,transitions,weights,0)
}

#[no_mangle]
pub unsafe extern "C" fn search_reserved(input:*const Input,width:i32,depth:i32,
        result:*mut f32,transitions:*mut i32,weights:*const f32,reserve_plies:i32)->i32 {
    let arena = &*input;
    if !arena.supported() || !(1..=2048).contains(&width) || !(1..=12).contains(&depth) {
        return -1;
    }
    const INTENTS: i32 = 8;
    const OPPONENT_SCENARIOS: i32 = 3;
    let capacity = arena.roots.max(width * INTENTS);
    let mut ctx = ptr::null_mut();
    let status = gpu_open(input, capacity, &mut ctx);
    let _workspace = Workspace(ctx);
    if status != 0 { return status; }

    if !weights.is_null() {
        let rc = gpu_set_weights(ctx,weights);
        if rc != 0 {return rc;}
    }
    let output = slice::from_raw_parts_mut(result, arena.roots as usize);
    output.fill(f32::NEG_INFINITY);
    let mut values = vec![Value::default(); capacity as usize];
    let mut count = arena.roots;
    *transitions = 0;
    // Each packed mouse action starts with the validated target index (or -1).
    let attack: Vec<bool> = if reserve_plies > 0 {
        let stride = arena.allies as usize * 19;
        slice::from_raw_parts(arena.actions, arena.roots as usize * stride)
            .chunks_exact(stride).map(|team| team.chunks_exact(19).any(|action| action[0] >= 0)).collect()
    } else { Vec::new() };
    for ply in 0..depth {
        let status = gpu_step(ctx, ply, count, values.as_mut_ptr());
        if status != 0 { return status; }
        *transitions += OPPONENT_SCENARIOS * count;
        if ply + 1 == depth {
            for node in &values[..count as usize] {
                let score = &mut output[node.root as usize];
                *score = score.max(node.score);
            }
            break;
        }
        let mut order: Vec<_> = (0..count as usize).collect();
        order.sort_by(|&a, &b| values[b].score.total_cmp(&values[a].score));
        let mut seen = HashSet::new();
        let mut survivors = Vec::new();
        if ply < reserve_plies && count > width {
            let mut represented = vec![false; attack.len()];
            for &j in &order {
                let node = values[j];
                let root = node.root as usize;
                if attack[root] && !represented[root] {
                    represented[root] = true;
                    seen.insert((node.root, node.hash));
                    survivors.push(j as i32);
                    if survivors.len() == width as usize { break; }
                }
            }
        }
        let remaining = width as usize - survivors.len();
        survivors.extend(order.into_iter()
            .filter(|&j| seen.insert((values[j].root, values[j].hash)))
            .take(remaining)
            .map(|j| j as i32));
        let status = gpu_keep(ctx, survivors.as_ptr(), survivors.len() as i32);
        if status != 0 { return status; }
        count = survivors.len() as i32 * INTENTS;
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn debug_step(input: *const Input, depth: i32, scenario: i32,
                                    units: *mut i32, loot: *mut i32, count: *mut i32) -> i32 {
    if !(*input).supported() || (*input).roots != 1
        || !(1..=4).contains(&depth) || !(0..3).contains(&scenario) {
        return -1;
    }
    gpu_debug(input, depth, scenario, units, loot, count)
}
