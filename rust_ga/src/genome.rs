use std::fmt::Write;

#[derive(Clone, Copy)]
pub struct Rng(pub u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        let s = if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed };
        let mut r = Self(s);
        for _ in 0..4 {
            r.next_u64();
        }
        r
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    #[inline]
    pub fn f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }

    #[inline]
    pub fn f32(&mut self) -> f32 {
        self.f64() as f32
    }

    #[inline]
    pub fn range_f64(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.f64()
    }

    #[inline]
    pub fn range_i32(&mut self, lo: i32, hi: i32) -> i32 {
        if hi <= lo {
            return lo;
        }
        let span = (hi - lo + 1) as u64;
        lo + (self.next_u64() % span) as i32
    }

    #[inline]
    pub fn usize(&mut self, n: usize) -> usize {
        if n <= 1 {
            return 0;
        }
        (self.next_u64() % (n as u64)) as usize
    }

    pub fn gauss(&mut self, std: f64) -> f64 {
        let u1 = self.f64().max(1e-12);
        let u2 = self.f64();
        ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) * std
    }

    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.usize(i + 1);
            slice.swap(i, j);
        }
    }
}

#[derive(Clone, Debug)]
pub struct Genome {
    pub unknown_cost: f64,
    pub h_weight: f64,
    pub ally_path_penalty: f64,
    pub fan_spread_rad: f64,
    pub fan_inner_r: f64,
    pub fragile_uk_cost: f64,
    pub soft_outer_margin: f64,
    pub fog_probe_steps: i32,
    pub blocked_corridor_policy: i32,

    pub ball_lookahead_turns: i32,
    pub ball_memory_turns: i32,
    pub ball_lane_memory_turns: i32,
    pub death_zone_turns: i32,
    pub death_zone_radius: i32,

    pub cheese_target: i32,
    pub cap_priority_mult: f64,
    pub cheese_priority_mult: f64,
    pub belt_priority_mult: f64,
    pub boots_priority_mult: f64,
    pub bag_priority_mult: f64,
    pub cheese_detour_zero: f64,
    pub cheese_detour_one: f64,
    pub bag_detour: f64,
    pub equip_detour: f64,
    pub coin_detour: f64,
    pub coin_detour_inner: f64,
    pub max_loot_dist: i32,
    pub max_loot_outward_dr: f64,
    pub failed_loot_cooldown: i32,

    pub express_coins: i32,
    pub express_r_inner: f64,
    pub return_slack_turns: i32,
    pub heal_hp_threshold: i32,
    pub carrier_heal_hp: i32,
    pub surplus_cheese_heal_hp: i32,

    pub enable_combat: bool,
    pub focus_fire_joint: bool,
    pub armor_strip_2v1: bool,
    pub enable_intercept: bool,
    pub protect_carrier_fight: bool,
    pub escort_radius: i32,
    pub counterdash_policy: i32,
    pub allow_boost_kill: bool,
    pub combat_poke_50: bool,
    pub spawn_ring_hunt_turns: i32,
    pub carrier_coin_protect: i32,
    pub combat_min_hp: i32,
    pub combat_detour: f64,
    pub intercept_max_dist: i32,

    pub recall_min_r: f64,
    pub recall_evac_threshold: i32,
    pub no_progress_reset_turns: i32,
}

impl Default for Genome {
    fn default() -> Self {
        Self {
            unknown_cost: 1.10,
            h_weight: 1.25,
            ally_path_penalty: 0.40,
            fan_spread_rad: 0.0,
            fan_inner_r: 140.0,
            fragile_uk_cost: 1.24,
            soft_outer_margin: 22.0,
            fog_probe_steps: 2,
            blocked_corridor_policy: 1,

            ball_lookahead_turns: 2,
            ball_memory_turns: 12,
            ball_lane_memory_turns: 22,
            death_zone_turns: 45,
            death_zone_radius: 3,

            cheese_target: 3,
            cap_priority_mult: 1.0,
            cheese_priority_mult: 1.0,
            belt_priority_mult: 1.0,
            boots_priority_mult: 1.0,
            bag_priority_mult: 1.0,
            cheese_detour_zero: 45.0,
            cheese_detour_one: 28.0,
            bag_detour: 34.0,
            equip_detour: 32.0,
            coin_detour: 24.0,
            coin_detour_inner: 18.0,
            max_loot_dist: 55,
            max_loot_outward_dr: 6.0,
            failed_loot_cooldown: 8,

            express_coins: 5,
            express_r_inner: 180.0,
            return_slack_turns: 45,
            heal_hp_threshold: 50,
            carrier_heal_hp: 75,
            surplus_cheese_heal_hp: 75,

            enable_combat: true,
            focus_fire_joint: true,
            armor_strip_2v1: true,
            enable_intercept: true,
            protect_carrier_fight: true,
            escort_radius: 0,
            counterdash_policy: 2,
            allow_boost_kill: false,
            combat_poke_50: false,
            spawn_ring_hunt_turns: 0,
            carrier_coin_protect: 2,
            combat_min_hp: 85,
            combat_detour: 6.0,
            intercept_max_dist: 10,

            recall_min_r: 220.0,
            recall_evac_threshold: 3,
            no_progress_reset_turns: 14,
        }
    }
}

#[inline]
fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

#[inline]
fn cf(v: f64, lo: f64, hi: f64) -> f64 {
    round3(v.clamp(lo, hi))
}

#[inline]
fn ci(v: i32, lo: i32, hi: i32) -> i32 {
    v.clamp(lo, hi)
}

#[inline]
fn c50_75(v: i32) -> i32 {
    if v >= 63 { 75 } else { 50 }
}

#[inline]
fn cstep4(v: i32, lo: i32, hi: i32) -> i32 {
    let s = ((v as f64 / 4.0).round() as i32) * 4;
    s.clamp(lo, hi)
}

impl Genome {
    pub fn founders() -> Vec<Self> {
        let mut f1 = Self::default();
        f1.enable_combat = false;
        f1.cheese_target = 4;
        f1.cap_priority_mult = 1.8;
        f1.cheese_priority_mult = 1.6;
        f1.fragile_uk_cost = 1.32;
        f1.bag_detour = 36.0;
        f1.express_r_inner = 200.0;
        f1.fog_probe_steps = 1;
        f1.return_slack_turns = 60;

        let mut f2 = Self::default();
        f2.unknown_cost = 1.12;
        f2.ball_lookahead_turns = 1;
        f2.ball_memory_turns = 4;
        f2.ball_lane_memory_turns = 18;
        f2.cheese_target = 2;
        f2.cheese_detour_zero = 28.0;
        f2.cheese_detour_one = 14.0;
        f2.bag_detour = 26.0;
        f2.equip_detour = 24.0;
        f2.coin_detour = 22.0;
        f2.coin_detour_inner = 14.0;
        f2.express_coins = 6;
        f2.express_r_inner = 165.0;
        f2.carrier_coin_protect = 4;
        f2.combat_min_hp = 75;
        f2.combat_detour = 14.0;
        f2.recall_min_r = 185.0;
        f2.no_progress_reset_turns = 24;
        f2.protect_carrier_fight = false;
        f2.fog_probe_steps = 0;
        f2.counterdash_policy = 0;
        f2.failed_loot_cooldown = 0;
        f2.blocked_corridor_policy = 0;

        let mut f3 = Self::default();
        f3.fan_spread_rad = 0.32;
        f3.fan_inner_r = 150.0;
        f3.ally_path_penalty = 1.20;
        f3.bag_detour = 32.0;
        f3.coin_detour = 26.0;
        f3.failed_loot_cooldown = 10;
        f3.blocked_corridor_policy = 2;

        let mut f4 = Self::default();
        f4.combat_poke_50 = true;
        f4.allow_boost_kill = true;
        f4.carrier_coin_protect = 3;
        f4.combat_min_hp = 78;
        f4.combat_detour = 12.0;
        f4.intercept_max_dist = 13;
        f4.ball_lookahead_turns = 1;
        f4.express_coins = 6;
        f4.fog_probe_steps = 3;

        let mut f5 = Self::default();
        f5.spawn_ring_hunt_turns = 25;
        f5.combat_poke_50 = true;
        f5.allow_boost_kill = true;
        f5.combat_detour = 14.0;
        f5.intercept_max_dist = 14;
        f5.express_coins = 6;

        let mut f6 = Self::default();
        f6.escort_radius = 8;
        f6.counterdash_policy = 1;
        f6.cheese_target = 4;
        f6.combat_min_hp = 80;

        let mut f7 = Self::default();
        f7.express_coins = 4;
        f7.express_r_inner = 240.0;
        f7.return_slack_turns = 30;
        f7.unknown_cost = 1.04;
        f7.h_weight = 1.38;
        f7.recall_evac_threshold = 2;
        f7.bag_detour = 22.0;
        f7.coin_detour = 16.0;
        f7.equip_detour = 18.0;
        f7.cheese_target = 2;
        f7.soft_outer_margin = 14.0;
        f7.fog_probe_steps = 3;
        f7.blocked_corridor_policy = 2;

        let mut f8 = Self::default();
        f8.bag_detour = 44.0;
        f8.bag_priority_mult = 2.0;
        f8.cap_priority_mult = 2.0;
        f8.belt_priority_mult = 2.0;
        f8.boots_priority_mult = 1.6;
        f8.max_loot_dist = 68;
        f8.max_loot_outward_dr = 10.0;
        f8.cheese_target = 4;
        f8.express_coins = 7;
        f8.failed_loot_cooldown = 12;
        f8.return_slack_turns = 70;
        f8.escort_radius = 4;

        vec![f1, f2, f3, f4, f5, f6, f7, f8]
    }

    pub fn random(rng: &mut Rng) -> Self {
        Self {
            unknown_cost: cf(rng.range_f64(1.02, 1.38), 1.02, 1.38),
            h_weight: cf(rng.range_f64(1.12, 1.45), 1.12, 1.45),
            ally_path_penalty: cf(rng.range_f64(0.0, 1.80), 0.0, 1.80),
            fan_spread_rad: cf(rng.range_f64(0.0, 0.45), 0.0, 0.45),
            fan_inner_r: cf(rng.range_f64(75.0, 220.0), 75.0, 220.0),
            fragile_uk_cost: cf(rng.range_f64(1.08, 1.50), 1.08, 1.50),
            soft_outer_margin: cf(rng.range_f64(12.0, 36.0), 12.0, 36.0),
            fog_probe_steps: rng.range_i32(0, 3),
            blocked_corridor_policy: rng.range_i32(0, 2),

            ball_lookahead_turns: rng.range_i32(1, 3),
            ball_memory_turns: rng.range_i32(4, 18),
            ball_lane_memory_turns: rng.range_i32(12, 30),
            death_zone_turns: rng.range_i32(20, 70),
            death_zone_radius: rng.range_i32(1, 4),

            cheese_target: rng.range_i32(2, 4),
            cap_priority_mult: cf(rng.range_f64(0.60, 2.20), 0.60, 2.20),
            cheese_priority_mult: cf(rng.range_f64(0.60, 2.20), 0.60, 2.20),
            belt_priority_mult: cf(rng.range_f64(0.60, 2.20), 0.60, 2.20),
            boots_priority_mult: cf(rng.range_f64(0.60, 2.20), 0.60, 2.20),
            bag_priority_mult: cf(rng.range_f64(0.60, 2.20), 0.60, 2.20),
            cheese_detour_zero: cf(rng.range_f64(24.0, 55.0), 24.0, 55.0),
            cheese_detour_one: cf(rng.range_f64(12.0, 38.0), 12.0, 38.0),
            bag_detour: cf(rng.range_f64(18.0, 46.0), 18.0, 46.0),
            equip_detour: cf(rng.range_f64(16.0, 44.0), 16.0, 44.0),
            coin_detour: cf(rng.range_f64(12.0, 34.0), 12.0, 34.0),
            coin_detour_inner: cf(rng.range_f64(8.0, 26.0), 8.0, 26.0),
            max_loot_dist: rng.range_i32(35, 72),
            max_loot_outward_dr: cf(rng.range_f64(2.0, 12.0), 2.0, 12.0),
            failed_loot_cooldown: rng.range_i32(0, 15),

            express_coins: rng.range_i32(4, 7),
            express_r_inner: cf(rng.range_f64(110.0, 260.0), 110.0, 260.0),
            return_slack_turns: rng.range_i32(15, 75),
            heal_hp_threshold: if rng.f64() < 0.5 { 50 } else { 75 },
            carrier_heal_hp: if rng.f64() < 0.5 { 50 } else { 75 },
            surplus_cheese_heal_hp: if rng.f64() < 0.5 { 50 } else { 75 },

            enable_combat: rng.f64() < 0.5,
            focus_fire_joint: rng.f64() < 0.5,
            armor_strip_2v1: rng.f64() < 0.5,
            enable_intercept: rng.f64() < 0.5,
            protect_carrier_fight: rng.f64() < 0.5,
            escort_radius: (rng.usize(4) as i32) * 4,
            counterdash_policy: rng.range_i32(0, 2),
            allow_boost_kill: rng.f64() < 0.5,
            combat_poke_50: rng.f64() < 0.5,
            spawn_ring_hunt_turns: rng.range_i32(0, 40),
            carrier_coin_protect: rng.range_i32(1, 4),
            combat_min_hp: rng.range_i32(70, 100),
            combat_detour: cf(rng.range_f64(3.0, 16.0), 3.0, 16.0),
            intercept_max_dist: rng.range_i32(6, 16),

            recall_min_r: cf(rng.range_f64(175.0, 270.0), 175.0, 270.0),
            recall_evac_threshold: rng.range_i32(1, 5),
            no_progress_reset_turns: rng.range_i32(10, 24),
        }
    }

    pub fn dist(&self, other: &Self) -> f64 {
        let mut t = 0.0;
        let df = |a: f64, b: f64, lo: f64, hi: f64| -> f64 { (a - b).abs() / (hi - lo) };
        let di = |a: i32, b: i32, lo: i32, hi: i32| -> f64 { (a - b).abs() as f64 / (hi - lo) as f64 };
        let db = |a: bool, b: bool| -> f64 { if a == b { 0.0 } else { 1.0 } };

        t += df(self.unknown_cost, other.unknown_cost, 1.02, 1.38);
        t += df(self.h_weight, other.h_weight, 1.12, 1.45);
        t += df(self.ally_path_penalty, other.ally_path_penalty, 0.0, 1.80);
        t += df(self.fan_spread_rad, other.fan_spread_rad, 0.0, 0.45);
        t += df(self.fan_inner_r, other.fan_inner_r, 75.0, 220.0);
        t += df(self.fragile_uk_cost, other.fragile_uk_cost, 1.08, 1.50);
        t += df(self.soft_outer_margin, other.soft_outer_margin, 12.0, 36.0);
        t += di(self.fog_probe_steps, other.fog_probe_steps, 0, 3);
        t += di(self.blocked_corridor_policy, other.blocked_corridor_policy, 0, 2);

        t += di(self.ball_lookahead_turns, other.ball_lookahead_turns, 1, 3);
        t += di(self.ball_memory_turns, other.ball_memory_turns, 4, 18);
        t += di(self.ball_lane_memory_turns, other.ball_lane_memory_turns, 12, 30);
        t += di(self.death_zone_turns, other.death_zone_turns, 20, 70);
        t += di(self.death_zone_radius, other.death_zone_radius, 1, 4);

        t += di(self.cheese_target, other.cheese_target, 2, 4);
        t += df(self.cap_priority_mult, other.cap_priority_mult, 0.60, 2.20);
        t += df(self.cheese_priority_mult, other.cheese_priority_mult, 0.60, 2.20);
        t += df(self.belt_priority_mult, other.belt_priority_mult, 0.60, 2.20);
        t += df(self.boots_priority_mult, other.boots_priority_mult, 0.60, 2.20);
        t += df(self.bag_priority_mult, other.bag_priority_mult, 0.60, 2.20);
        t += df(self.cheese_detour_zero, other.cheese_detour_zero, 24.0, 55.0);
        t += df(self.cheese_detour_one, other.cheese_detour_one, 12.0, 38.0);
        t += df(self.bag_detour, other.bag_detour, 18.0, 46.0);
        t += df(self.equip_detour, other.equip_detour, 16.0, 44.0);
        t += df(self.coin_detour, other.coin_detour, 12.0, 34.0);
        t += df(self.coin_detour_inner, other.coin_detour_inner, 8.0, 26.0);
        t += di(self.max_loot_dist, other.max_loot_dist, 35, 72);
        t += df(self.max_loot_outward_dr, other.max_loot_outward_dr, 2.0, 12.0);
        t += di(self.failed_loot_cooldown, other.failed_loot_cooldown, 0, 15);

        t += di(self.express_coins, other.express_coins, 4, 7);
        t += df(self.express_r_inner, other.express_r_inner, 110.0, 260.0);
        t += di(self.return_slack_turns, other.return_slack_turns, 15, 75);
        t += if self.heal_hp_threshold == other.heal_hp_threshold { 0.0 } else { 1.0 };
        t += if self.carrier_heal_hp == other.carrier_heal_hp { 0.0 } else { 1.0 };
        t += if self.surplus_cheese_heal_hp == other.surplus_cheese_heal_hp { 0.0 } else { 1.0 };

        t += db(self.enable_combat, other.enable_combat);
        t += db(self.focus_fire_joint, other.focus_fire_joint);
        t += db(self.armor_strip_2v1, other.armor_strip_2v1);
        t += db(self.enable_intercept, other.enable_intercept);
        t += db(self.protect_carrier_fight, other.protect_carrier_fight);
        t += di(self.escort_radius, other.escort_radius, 0, 12);
        t += di(self.counterdash_policy, other.counterdash_policy, 0, 2);
        t += db(self.allow_boost_kill, other.allow_boost_kill);
        t += db(self.combat_poke_50, other.combat_poke_50);
        t += di(self.spawn_ring_hunt_turns, other.spawn_ring_hunt_turns, 0, 40);
        t += di(self.carrier_coin_protect, other.carrier_coin_protect, 1, 4);
        t += di(self.combat_min_hp, other.combat_min_hp, 70, 100);
        t += df(self.combat_detour, other.combat_detour, 3.0, 16.0);
        t += di(self.intercept_max_dist, other.intercept_max_dist, 6, 16);

        t += df(self.recall_min_r, other.recall_min_r, 175.0, 270.0);
        t += di(self.recall_evac_threshold, other.recall_evac_threshold, 1, 5);
        t += di(self.no_progress_reset_turns, other.no_progress_reset_turns, 10, 24);
        t / 52.0
    }

    pub fn crossover(a: &Self, b: &Self, rng: &mut Rng) -> Self {
        #[inline]
        fn xf(rng: &mut Rng, va: f64, vb: f64, lo: f64, hi: f64) -> f64 {
            if rng.f64() < 0.5 {
                let alpha = rng.range_f64(0.25, 0.75);
                cf(alpha * va + (1.0 - alpha) * vb, lo, hi)
            } else if rng.f64() < 0.5 { va } else { vb }
        }
        #[inline]
        fn xi(rng: &mut Rng, va: i32, vb: i32) -> i32 { if rng.f64() < 0.5 { va } else { vb } }
        #[inline]
        fn xb(rng: &mut Rng, va: bool, vb: bool) -> bool { if rng.f64() < 0.5 { va } else { vb } }

        Self {
            unknown_cost: xf(rng, a.unknown_cost, b.unknown_cost, 1.02, 1.38),
            h_weight: xf(rng, a.h_weight, b.h_weight, 1.12, 1.45),
            ally_path_penalty: xf(rng, a.ally_path_penalty, b.ally_path_penalty, 0.0, 1.80),
            fan_spread_rad: xf(rng, a.fan_spread_rad, b.fan_spread_rad, 0.0, 0.45),
            fan_inner_r: xf(rng, a.fan_inner_r, b.fan_inner_r, 75.0, 220.0),
            fragile_uk_cost: xf(rng, a.fragile_uk_cost, b.fragile_uk_cost, 1.08, 1.50),
            soft_outer_margin: xf(rng, a.soft_outer_margin, b.soft_outer_margin, 12.0, 36.0),
            fog_probe_steps: xi(rng, a.fog_probe_steps, b.fog_probe_steps),
            blocked_corridor_policy: xi(rng, a.blocked_corridor_policy, b.blocked_corridor_policy),

            ball_lookahead_turns: xi(rng, a.ball_lookahead_turns, b.ball_lookahead_turns),
            ball_memory_turns: xi(rng, a.ball_memory_turns, b.ball_memory_turns),
            ball_lane_memory_turns: xi(rng, a.ball_lane_memory_turns, b.ball_lane_memory_turns),
            death_zone_turns: xi(rng, a.death_zone_turns, b.death_zone_turns),
            death_zone_radius: xi(rng, a.death_zone_radius, b.death_zone_radius),

            cheese_target: xi(rng, a.cheese_target, b.cheese_target),
            cap_priority_mult: xf(rng, a.cap_priority_mult, b.cap_priority_mult, 0.60, 2.20),
            cheese_priority_mult: xf(rng, a.cheese_priority_mult, b.cheese_priority_mult, 0.60, 2.20),
            belt_priority_mult: xf(rng, a.belt_priority_mult, b.belt_priority_mult, 0.60, 2.20),
            boots_priority_mult: xf(rng, a.boots_priority_mult, b.boots_priority_mult, 0.60, 2.20),
            bag_priority_mult: xf(rng, a.bag_priority_mult, b.bag_priority_mult, 0.60, 2.20),
            cheese_detour_zero: xf(rng, a.cheese_detour_zero, b.cheese_detour_zero, 24.0, 55.0),
            cheese_detour_one: xf(rng, a.cheese_detour_one, b.cheese_detour_one, 12.0, 38.0),
            bag_detour: xf(rng, a.bag_detour, b.bag_detour, 18.0, 46.0),
            equip_detour: xf(rng, a.equip_detour, b.equip_detour, 16.0, 44.0),
            coin_detour: xf(rng, a.coin_detour, b.coin_detour, 12.0, 34.0),
            coin_detour_inner: xf(rng, a.coin_detour_inner, b.coin_detour_inner, 8.0, 26.0),
            max_loot_dist: xi(rng, a.max_loot_dist, b.max_loot_dist),
            max_loot_outward_dr: xf(rng, a.max_loot_outward_dr, b.max_loot_outward_dr, 2.0, 12.0),
            failed_loot_cooldown: xi(rng, a.failed_loot_cooldown, b.failed_loot_cooldown),

            express_coins: xi(rng, a.express_coins, b.express_coins),
            express_r_inner: xf(rng, a.express_r_inner, b.express_r_inner, 110.0, 260.0),
            return_slack_turns: xi(rng, a.return_slack_turns, b.return_slack_turns),
            heal_hp_threshold: xi(rng, a.heal_hp_threshold, b.heal_hp_threshold),
            carrier_heal_hp: xi(rng, a.carrier_heal_hp, b.carrier_heal_hp),
            surplus_cheese_heal_hp: xi(rng, a.surplus_cheese_heal_hp, b.surplus_cheese_heal_hp),

            enable_combat: xb(rng, a.enable_combat, b.enable_combat),
            focus_fire_joint: xb(rng, a.focus_fire_joint, b.focus_fire_joint),
            armor_strip_2v1: xb(rng, a.armor_strip_2v1, b.armor_strip_2v1),
            enable_intercept: xb(rng, a.enable_intercept, b.enable_intercept),
            protect_carrier_fight: xb(rng, a.protect_carrier_fight, b.protect_carrier_fight),
            escort_radius: xi(rng, a.escort_radius, b.escort_radius),
            counterdash_policy: xi(rng, a.counterdash_policy, b.counterdash_policy),
            allow_boost_kill: xb(rng, a.allow_boost_kill, b.allow_boost_kill),
            combat_poke_50: xb(rng, a.combat_poke_50, b.combat_poke_50),
            spawn_ring_hunt_turns: xi(rng, a.spawn_ring_hunt_turns, b.spawn_ring_hunt_turns),
            carrier_coin_protect: xi(rng, a.carrier_coin_protect, b.carrier_coin_protect),
            combat_min_hp: xi(rng, a.combat_min_hp, b.combat_min_hp),
            combat_detour: xf(rng, a.combat_detour, b.combat_detour, 3.0, 16.0),
            intercept_max_dist: xi(rng, a.intercept_max_dist, b.intercept_max_dist),

            recall_min_r: xf(rng, a.recall_min_r, b.recall_min_r, 175.0, 270.0),
            recall_evac_threshold: xi(rng, a.recall_evac_threshold, b.recall_evac_threshold),
            no_progress_reset_turns: xi(rng, a.no_progress_reset_turns, b.no_progress_reset_turns),
        }
    }

    pub fn mutate(&self, rng: &mut Rng, rate: f64, scale: f64) -> Self {
        let mut g = self.clone();
        macro_rules! mf {
            ($field:ident, $lo:expr, $hi:expr) => {
                if rng.f64() < rate {
                    g.$field = cf(g.$field + rng.gauss(($hi - $lo) * scale), $lo, $hi);
                }
            };
        }
        macro_rules! mi {
            ($field:ident, $lo:expr, $hi:expr) => {
                if rng.f64() < rate {
                    let st = ((($hi - $lo) as f64 * scale).round() as i32).max(1);
                    g.$field = ci(g.$field + rng.range_i32(-st, st), $lo, $hi);
                }
            };
        }
        macro_rules! mb {
            ($field:ident) => {
                if rng.f64() < rate {
                    g.$field = !g.$field;
                }
            };
        }
        macro_rules! mc {
            ($field:ident) => {
                if rng.f64() < rate {
                    g.$field = c50_75(if g.$field == 75 { 50 } else { 75 });
                }
            };
        }

        mf!(unknown_cost, 1.02, 1.38);
        mf!(h_weight, 1.12, 1.45);
        mf!(ally_path_penalty, 0.0, 1.80);
        mf!(fan_spread_rad, 0.0, 0.45);
        mf!(fan_inner_r, 75.0, 220.0);
        mf!(fragile_uk_cost, 1.08, 1.50);
        mf!(soft_outer_margin, 12.0, 36.0);
        mi!(fog_probe_steps, 0, 3);
        mi!(blocked_corridor_policy, 0, 2);

        mi!(ball_lookahead_turns, 1, 3);
        mi!(ball_memory_turns, 4, 18);
        mi!(ball_lane_memory_turns, 12, 30);
        mi!(death_zone_turns, 20, 70);
        mi!(death_zone_radius, 1, 4);

        mi!(cheese_target, 2, 4);
        mf!(cap_priority_mult, 0.60, 2.20);
        mf!(cheese_priority_mult, 0.60, 2.20);
        mf!(belt_priority_mult, 0.60, 2.20);
        mf!(boots_priority_mult, 0.60, 2.20);
        mf!(bag_priority_mult, 0.60, 2.20);
        mf!(cheese_detour_zero, 24.0, 55.0);
        mf!(cheese_detour_one, 12.0, 38.0);
        mf!(bag_detour, 18.0, 46.0);
        mf!(equip_detour, 16.0, 44.0);
        mf!(coin_detour, 12.0, 34.0);
        mf!(coin_detour_inner, 8.0, 26.0);
        mi!(max_loot_dist, 35, 72);
        mf!(max_loot_outward_dr, 2.0, 12.0);
        mi!(failed_loot_cooldown, 0, 15);

        mi!(express_coins, 4, 7);
        mf!(express_r_inner, 110.0, 260.0);
        mi!(return_slack_turns, 15, 75);
        mc!(heal_hp_threshold);
        mc!(carrier_heal_hp);
        mc!(surplus_cheese_heal_hp);

        mb!(enable_combat);
        mb!(focus_fire_joint);
        mb!(armor_strip_2v1);
        mb!(enable_intercept);
        mb!(protect_carrier_fight);
        if rng.f64() < rate {
            let d = if rng.f64() < 0.5 { -4 } else { 4 };
            g.escort_radius = cstep4(g.escort_radius + d, 0, 12);
        }
        mi!(counterdash_policy, 0, 2);
        mb!(allow_boost_kill);
        mb!(combat_poke_50);
        mi!(spawn_ring_hunt_turns, 0, 40);
        mi!(carrier_coin_protect, 1, 4);
        mi!(combat_min_hp, 70, 100);
        mf!(combat_detour, 3.0, 16.0);
        mi!(intercept_max_dist, 6, 16);

        mf!(recall_min_r, 175.0, 270.0);
        mi!(recall_evac_threshold, 1, 5);
        mi!(no_progress_reset_turns, 10, 24);
        g
    }

    pub fn to_json(&self) -> String {
        let mut s = String::with_capacity(1400);
        let _ = write!(
            s,
            concat!(
                "{{",
                "\"unknown_cost\": {}, \"h_weight\": {}, \"ally_path_penalty\": {}, ",
                "\"fan_spread_rad\": {}, \"fan_inner_r\": {}, \"fragile_uk_cost\": {}, ",
                "\"soft_outer_margin\": {}, \"fog_probe_steps\": {}, \"blocked_corridor_policy\": {}, ",
                "\"ball_lookahead_turns\": {}, \"ball_memory_turns\": {}, \"ball_lane_memory_turns\": {}, ",
                "\"death_zone_turns\": {}, \"death_zone_radius\": {}, ",
                "\"cheese_target\": {}, \"cap_priority_mult\": {}, \"cheese_priority_mult\": {}, ",
                "\"belt_priority_mult\": {}, \"boots_priority_mult\": {}, \"bag_priority_mult\": {}, ",
                "\"cheese_detour_zero\": {}, \"cheese_detour_one\": {}, \"bag_detour\": {}, ",
                "\"equip_detour\": {}, \"coin_detour\": {}, \"coin_detour_inner\": {}, ",
                "\"max_loot_dist\": {}, \"max_loot_outward_dr\": {}, \"failed_loot_cooldown\": {}, ",
                "\"express_coins\": {}, \"express_r_inner\": {}, \"return_slack_turns\": {}, ",
                "\"heal_hp_threshold\": {}, \"carrier_heal_hp\": {}, \"surplus_cheese_heal_hp\": {}, ",
                "\"enable_combat\": {}, \"focus_fire_joint\": {}, \"armor_strip_2v1\": {}, ",
                "\"enable_intercept\": {}, \"protect_carrier_fight\": {}, \"escort_radius\": {}, ",
                "\"counterdash_policy\": {}, \"allow_boost_kill\": {}, \"combat_poke_50\": {}, ",
                "\"spawn_ring_hunt_turns\": {}, \"carrier_coin_protect\": {}, \"combat_min_hp\": {}, ",
                "\"combat_detour\": {}, \"intercept_max_dist\": {}, ",
                "\"recall_min_r\": {}, \"recall_evac_threshold\": {}, \"no_progress_reset_turns\": {}",
                "}}"
            ),
            self.unknown_cost, self.h_weight, self.ally_path_penalty,
            self.fan_spread_rad, self.fan_inner_r, self.fragile_uk_cost,
            self.soft_outer_margin, self.fog_probe_steps, self.blocked_corridor_policy,
            self.ball_lookahead_turns, self.ball_memory_turns, self.ball_lane_memory_turns,
            self.death_zone_turns, self.death_zone_radius,
            self.cheese_target, self.cap_priority_mult, self.cheese_priority_mult,
            self.belt_priority_mult, self.boots_priority_mult, self.bag_priority_mult,
            self.cheese_detour_zero, self.cheese_detour_one, self.bag_detour,
            self.equip_detour, self.coin_detour, self.coin_detour_inner,
            self.max_loot_dist, self.max_loot_outward_dr, self.failed_loot_cooldown,
            self.express_coins, self.express_r_inner, self.return_slack_turns,
            self.heal_hp_threshold, self.carrier_heal_hp, self.surplus_cheese_heal_hp,
            self.enable_combat, self.focus_fire_joint, self.armor_strip_2v1,
            self.enable_intercept, self.protect_carrier_fight, self.escort_radius,
            self.counterdash_policy, self.allow_boost_kill, self.combat_poke_50,
            self.spawn_ring_hunt_turns, self.carrier_coin_protect, self.combat_min_hp,
            self.combat_detour, self.intercept_max_dist,
            self.recall_min_r, self.recall_evac_threshold, self.no_progress_reset_turns
        );
        s
    }

    pub fn from_json_str(raw: &str) -> Option<Self> {
        let slice = if let Some(idx) = raw.find("\"params\"") {
            let after = &raw[idx..];
            let open = after.find('{')?;
            let close = after[open..].find('}')?;
            &after[open + 1..open + close]
        } else {
            let open = raw.find('{')?;
            let close = raw.rfind('}')?;
            &raw[open + 1..close]
        };
        let mut g = Self::default();
        let mut matched = 0usize;
        for part in slice.split(',') {
            let mut kv = part.splitn(2, ':');
            let k = kv.next()?.trim().trim_matches('"');
            let v = kv.next()?.trim();
            macro_rules! pf { ($field:ident) => { if let Ok(x) = v.parse::<f64>() { g.$field = x; matched += 1; } }; }
            macro_rules! pi { ($field:ident) => { if let Ok(x) = v.parse::<i32>() { g.$field = x; matched += 1; } }; }
            macro_rules! pb { ($field:ident) => { if let Ok(x) = v.parse::<bool>() { g.$field = x; matched += 1; } }; }
            match k {
                "unknown_cost" => pf!(unknown_cost),
                "h_weight" => pf!(h_weight),
                "ally_path_penalty" => pf!(ally_path_penalty),
                "fan_spread_rad" => pf!(fan_spread_rad),
                "fan_inner_r" => pf!(fan_inner_r),
                "fragile_uk_cost" => pf!(fragile_uk_cost),
                "soft_outer_margin" => pf!(soft_outer_margin),
                "fog_probe_steps" => pi!(fog_probe_steps),
                "blocked_corridor_policy" => pi!(blocked_corridor_policy),
                "ball_lookahead_turns" => pi!(ball_lookahead_turns),
                "ball_memory_turns" => pi!(ball_memory_turns),
                "ball_lane_memory_turns" => pi!(ball_lane_memory_turns),
                "death_zone_turns" => pi!(death_zone_turns),
                "death_zone_radius" => pi!(death_zone_radius),
                "cheese_target" => pi!(cheese_target),
                "cap_priority_mult" => pf!(cap_priority_mult),
                "cheese_priority_mult" => pf!(cheese_priority_mult),
                "belt_priority_mult" => pf!(belt_priority_mult),
                "boots_priority_mult" => pf!(boots_priority_mult),
                "bag_priority_mult" => pf!(bag_priority_mult),
                "cheese_detour_zero" => pf!(cheese_detour_zero),
                "cheese_detour_one" => pf!(cheese_detour_one),
                "bag_detour" => pf!(bag_detour),
                "equip_detour" => pf!(equip_detour),
                "coin_detour" => pf!(coin_detour),
                "coin_detour_inner" => pf!(coin_detour_inner),
                "max_loot_dist" => pi!(max_loot_dist),
                "max_loot_outward_dr" => pf!(max_loot_outward_dr),
                "failed_loot_cooldown" => pi!(failed_loot_cooldown),
                "express_coins" => pi!(express_coins),
                "express_r_inner" => pf!(express_r_inner),
                "return_slack_turns" => pi!(return_slack_turns),
                "heal_hp_threshold" => pi!(heal_hp_threshold),
                "carrier_heal_hp" => pi!(carrier_heal_hp),
                "surplus_cheese_heal_hp" => pi!(surplus_cheese_heal_hp),
                "enable_combat" => pb!(enable_combat),
                "focus_fire_joint" => pb!(focus_fire_joint),
                "armor_strip_2v1" => pb!(armor_strip_2v1),
                "enable_intercept" => pb!(enable_intercept),
                "protect_carrier_fight" => pb!(protect_carrier_fight),
                "escort_radius" => pi!(escort_radius),
                "counterdash_policy" => pi!(counterdash_policy),
                "allow_boost_kill" => pb!(allow_boost_kill),
                "combat_poke_50" => pb!(combat_poke_50),
                "spawn_ring_hunt_turns" => pi!(spawn_ring_hunt_turns),
                "carrier_coin_protect" => pi!(carrier_coin_protect),
                "combat_min_hp" => pi!(combat_min_hp),
                "combat_detour" => pf!(combat_detour),
                "intercept_max_dist" => pi!(intercept_max_dist),
                "recall_min_r" => pf!(recall_min_r),
                "recall_evac_threshold" => pi!(recall_evac_threshold),
                "no_progress_reset_turns" => pi!(no_progress_reset_turns),
                _ => {}
            }
        }
        if matched >= 20 { Some(g) } else { None }
    }
}
