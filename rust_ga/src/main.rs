mod agent;
mod genome;
mod sim;

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use agent::{FastBotAgent, RedCityRustAgent};
use genome::{Genome, Rng};
use sim::{TeamCmd, WorldSim, LOCAL_TEAMS, ROUND_TURNS};

const OUT_DIR: &str = "/home/ivan/projects/gt/experiments/exp_057_red_city";
const BEST_PATH: &str = "/home/ivan/projects/gt/experiments/exp_057_red_city/best_params.json";
const HIST_PATH: &str = "/home/ivan/projects/gt/experiments/exp_057_red_city/ga_history.jsonl";
const VAL_SEEDS: [u64; 8] = [91001, 91002, 91003, 91004, 91005, 91006, 91007, 91008];

#[derive(Clone, Default)]
struct EvalRow {
    score: f64,
    evac_mice: f64,
    evac_coins: f64,
    deaths: f64,
    ball_hits: f64,
    caps_spent: f64,
    real_ball_deaths: f64,
    kills: f64,
    walls: f64,
    coll0: f64,
}

#[derive(Clone)]
struct AggStats {
    fitness: f64,
    mean_score: f64,
    mean_evac_mice: f64,
    mean_evac_coins: f64,
    mean_deaths: f64,
    mean_ball_hits: f64,
    mean_caps_spent: f64,
    mean_ball_deaths: f64,
    mean_kills: f64,
    mean_walls: f64,
    mean_coll0: f64,
}

impl AggStats {
    fn to_json(&self) -> String {
        format!(
            concat!(
                "{{",
                "\"fitness\": {:.2}, \"mean_score\": {:.2}, \"mean_evac_mice\": {:.2}, ",
                "\"mean_evac_coins\": {:.2}, \"mean_deaths\": {:.2}, \"mean_ball_hits\": {:.2}, ",
                "\"mean_caps_spent\": {:.2}, \"mean_ball_deaths\": {:.2}, \"mean_kills\": {:.2}, ",
                "\"mean_walls\": {:.1}, \"mean_coll0\": {:.1}",
                "}}"
            ),
            self.fitness, self.mean_score, self.mean_evac_mice,
            self.mean_evac_coins, self.mean_deaths, self.mean_ball_hits,
            self.mean_caps_spent, self.mean_ball_deaths, self.mean_kills,
            self.mean_walls, self.mean_coll0
        )
    }
}

fn agg(rows: &[EvalRow]) -> AggStats {
    let n = rows.len().max(1) as f64;
    let ms = rows.iter().map(|r| r.score).sum::<f64>() / n;
    let mem = rows.iter().map(|r| r.evac_mice).sum::<f64>() / n;
    let mec = rows.iter().map(|r| r.evac_coins).sum::<f64>() / n;
    let md = rows.iter().map(|r| r.deaths).sum::<f64>() / n;
    let mbh = rows.iter().map(|r| r.ball_hits).sum::<f64>() / n;
    let mcs = rows.iter().map(|r| r.caps_spent).sum::<f64>() / n;
    let mbd = rows.iter().map(|r| r.real_ball_deaths).sum::<f64>() / n;
    let mk = rows.iter().map(|r| r.kills).sum::<f64>() / n;
    let mw = rows.iter().map(|r| r.walls).sum::<f64>() / n;
    let mc0 = rows.iter().map(|r| r.coll0).sum::<f64>() / n;
    let fit = ms - 8.0 * mbd - 0.8 * md;
    AggStats {
        fitness: (fit * 100.0).round() / 100.0,
        mean_score: (ms * 100.0).round() / 100.0,
        mean_evac_mice: (mem * 100.0).round() / 100.0,
        mean_evac_coins: (mec * 100.0).round() / 100.0,
        mean_deaths: (md * 100.0).round() / 100.0,
        mean_ball_hits: (mbh * 100.0).round() / 100.0,
        mean_caps_spent: (mcs * 100.0).round() / 100.0,
        mean_ball_deaths: (mbd * 100.0).round() / 100.0,
        mean_kills: (mk * 100.0).round() / 100.0,
        mean_walls: (mw * 10.0).round() / 10.0,
        mean_coll0: (mc0 * 10.0).round() / 10.0,
    }
}

fn eval_single_seed(cand: &Genome, seed: u64, elite_opps: &[Genome]) -> EvalRow {
    let mut world = WorldSim::new(seed, LOCAL_TEAMS, ROUND_TURNS);
    let size = world.maze.size;
    let mut cand_agent = RedCityRustAgent::new(cand.clone(), size);

    // 4 full RedCityRustAgent elite/founder rivals + 20 fast tactical bots
    let founders = Genome::founders();
    let mut full_opps: Vec<RedCityRustAgent> = Vec::with_capacity(4);
    for i in 0..4 {
        let g_opp = if !elite_opps.is_empty() {
            &elite_opps[(seed as usize + i) % elite_opps.len()]
        } else {
            &founders[(seed as usize + i) % founders.len()]
        };
        full_opps.push(RedCityRustAgent::new(g_opp.clone(), size));
    }
    let mut fast_opps: Vec<FastBotAgent> = (5..LOCAL_TEAMS)
        .map(|tid| FastBotAgent::new(tid % 3, size, seed ^ ((tid as u64 + 1).wrapping_mul(0x517cc1b727220a95))))
        .collect();

    let mut cmds: Vec<TeamCmd> = vec![TeamCmd::default(); LOCAL_TEAMS];
    for _ in 0..ROUND_TURNS {
        world.refresh_mouse_occ();
        {
            let obs0 = world.build_obs(0, true);
            cmds[0] = cand_agent.act(&obs0);
        }
        for (oi, opp) in full_opps.iter_mut().enumerate() {
            let obs_i = world.build_obs(1 + oi, true);
            cmds[1 + oi] = opp.act(&obs_i);
        }
        for (fi, fopp) in fast_opps.iter_mut().enumerate() {
            let obs_f = world.build_obs(5 + fi, true);
            cmds[5 + fi] = fopp.act(&obs_f);
        }
        world.step(&cmds);
    }

    let tm = &world.teams[0];
    EvalRow {
        score: tm.score as f64,
        evac_mice: tm.evac_mice as f64,
        evac_coins: tm.evac_coins as f64,
        deaths: tm.total_losses as f64,
        ball_hits: tm.ball_hits as f64,
        caps_spent: tm.caps_spent as f64,
        real_ball_deaths: tm.real_ball_deaths as f64,
        kills: tm.kills as f64,
        walls: tm.wall_hits as f64,
        coll0: tm.coll0_hits as f64,
    }
}

fn eval_batch_parallel(jobs: &[(usize, &Genome, u64)], elite_opps: &[Genome], threads: usize) -> Vec<(usize, EvalRow)> {
    let next_idx = AtomicUsize::new(0);
    let total = jobs.len();
    let mut out = vec![(0usize, EvalRow::default()); total];
    let out_slice = std::sync::Mutex::new(&mut out);

    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut local = Vec::new();
                loop {
                    let ji = next_idx.fetch_add(1, Ordering::Relaxed);
                    if ji >= total {
                        break;
                    }
                    let (cid, g, seed) = jobs[ji];
                    let row = eval_single_seed(g, seed, elite_opps);
                    local.push((ji, (cid, row)));
                }
                let mut guard = out_slice.lock().unwrap();
                for (ji, val) in local {
                    guard[ji] = val;
                }
            });
        }
    });
    out
}

fn epoch_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn write_atomic(path: &str, content: &str) {
    let tmp = format!("{}.tmp", path);
    if fs::write(&tmp, content).is_ok() {
        let _ = fs::rename(&tmp, path);
    }
}

fn main() {
    let oneshot = std::env::args().any(|a| a == "--oneshot");
    let _ = fs::create_dir_all(Path::new(OUT_DIR));

    let threads = 16usize;
    let pop_size = 24usize;
    let elites_n = 5usize;
    let seeds_per_gen = 3usize;
    let mut rng = Rng::new(2026_12_12_11_20);

    let founders = Genome::founders();
    let val_opps: Vec<Genome> = founders.clone(); // FIXED validation opponents across all generations!
    let mut pop: Vec<Genome> = founders.clone();
    let mut best_val_fit = -1.0e9f64;

    // Preserve saved best_params.json on restart: reload & evaluate on fixed VAL_SEEDS
    if let Ok(raw) = fs::read_to_string(BEST_PATH) {
        if let Some(saved_g) = Genome::from_json_str(&raw) {
            let val_jobs: Vec<(usize, &Genome, u64)> = VAL_SEEDS.iter().map(|&s| (0usize, &saved_g, s)).collect();
            let val_res = eval_batch_parallel(&val_jobs, &val_opps, threads);
            let val_rows: Vec<EvalRow> = val_res.into_iter().map(|x| x.1).collect();
            let vst = agg(&val_rows);
            best_val_fit = vst.fitness;
            println!(
                "[RUST-GA] Restored saved best_params.json | fixed-VAL8 fit={:.1} sc={:.1} evacM={:.2} D={:.1} ballD={:.2} K={:.1}",
                vst.fitness, vst.mean_score, vst.mean_evac_mice, vst.mean_deaths, vst.mean_ball_deaths, vst.mean_kills
            );
            pop.insert(0, saved_g);
        }
    }

    while pop.len() < pop_size {
        if pop.len() % 3 == 0 {
            pop.push(Genome::random(&mut rng));
        } else {
            let p = &founders[rng.usize(founders.len())];
            pop.push(p.mutate(&mut rng, 0.30, 0.25));
        }
    }

    let mut elite_opps: Vec<Genome> = founders;
    let mut best_gen_fit = -1.0e9f64;
    let mut gen = 0usize;

    println!("[RUST-GA] Starting on {} threads | pop={} | 52 genes | 823x823 squad_size=7 25-teams x 900t", threads, pop_size);

    loop {
        gen += 1;
        let t0 = Instant::now();
        let seeds: Vec<u64> = (0..seeds_per_gen).map(|_| rng.range_i32(100_000, 9_999_999) as u64).collect();
        let mut jobs: Vec<(usize, &Genome, u64)> = Vec::with_capacity(pop_size * seeds_per_gen);
        for (cid, g) in pop.iter().enumerate() {
            for &sd in &seeds {
                jobs.push((cid, g, sd));
            }
        }
        let raw_rows = eval_batch_parallel(&jobs, &elite_opps, threads);
        let mut by_cid: Vec<Vec<EvalRow>> = vec![Vec::with_capacity(seeds_per_gen); pop_size];
        for (cid, row) in raw_rows {
            by_cid[cid].push(row);
        }

        let mut evaluated: Vec<(usize, AggStats)> = by_cid
            .iter()
            .enumerate()
            .map(|(cid, rows)| (cid, agg(rows)))
            .collect();
        evaluated.sort_by(|a, b| b.1.fitness.partial_cmp(&a.1.fitness).unwrap_or(std::cmp::Ordering::Equal));

        // Mean pairwise diversity
        let mut dist_sum = 0.0;
        let mut dist_cnt = 0usize;
        for i in 0..pop.len() {
            for j in (i + 1)..pop.len() {
                dist_sum += pop[i].dist(&pop[j]);
                dist_cnt += 1;
            }
        }
        let mean_div = dist_sum / dist_cnt.max(1) as f64;

        let (best_cid, ref best_st) = evaluated[0];
        let best_g = pop[best_cid].clone();
        let dt = t0.elapsed().as_secs_f64();

        println!(
            "[RUST-GA gen={:03}] dt={:.1}s div={:.3} fit={:.1} sc={:.1} evacM={:.2} evacC={:.1} D={:.1} ballD={:.2} caps={:.2} K={:.1} walls={:.0} coll0={:.0}",
            gen, dt, mean_div, best_st.fitness, best_st.mean_score, best_st.mean_evac_mice,
            best_st.mean_evac_coins, best_st.mean_deaths, best_st.mean_ball_deaths,
            best_st.mean_caps_spent, best_st.mean_kills, best_st.mean_walls, best_st.mean_coll0
        );

        let mut val_st_opt: Option<AggStats> = None;
        if best_st.fitness > best_gen_fit || gen % 3 == 0 || !Path::new(BEST_PATH).exists() {
            best_gen_fit = best_gen_fit.max(best_st.fitness);
            let val_jobs: Vec<(usize, &Genome, u64)> = VAL_SEEDS.iter().map(|&s| (0usize, &best_g, s)).collect();
            let val_res = eval_batch_parallel(&val_jobs, &val_opps, threads);
            let val_rows: Vec<EvalRow> = val_res.into_iter().map(|x| x.1).collect();
            let vst = agg(&val_rows);
            println!(
                "[RUST-VAL8 gen={:03}] val_fit={:.1} sc={:.1} evacM={:.2} evacC={:.1} D={:.1} ballD={:.2} caps={:.2} K={:.1} walls={:.0}",
                gen, vst.fitness, vst.mean_score, vst.mean_evac_mice, vst.mean_evac_coins,
                vst.mean_deaths, vst.mean_ball_deaths, vst.mean_caps_spent, vst.mean_kills, vst.mean_walls
            );
            if vst.fitness > best_val_fit || !Path::new(BEST_PATH).exists() {
                best_val_fit = vst.fitness;
                let best_json = format!(
                    "{{\n  \"gen\": {},\n  \"engine\": \"rust_ga\",\n  \"val_stats\": {},\n  \"gen_stats\": {},\n  \"params\": {}\n}}\n",
                    gen, vst.to_json(), best_st.to_json(), best_g.to_json()
                );
                write_atomic(BEST_PATH, &best_json);
            }
            val_st_opt = Some(vst);
        }

        if let Ok(mut hf) = OpenOptions::new().create(true).append(true).open(HIST_PATH) {
            let val_str = match &val_st_opt {
                Some(v) => v.to_json(),
                None => "null".to_string(),
            };
            let line = format!(
                "{{\"gen\": {}, \"engine\": \"rust_ga\", \"ts\": {}, \"dt_s\": {:.2}, \"div\": {:.4}, \"seeds\": {:?}, \"best_stats\": {}, \"val_stats\": {}, \"best_params\": {}}}\n",
                gen, epoch_secs(), dt, mean_div, seeds, best_st.to_json(), val_str, best_g.to_json()
            );
            let _ = hf.write_all(line.as_bytes());
        }

        if oneshot {
            println!("[RUST-GA] --oneshot complete, exiting cleanly.");
            break;
        }

        // Diversity-filtered elite selection
        let mut next_elites: Vec<Genome> = Vec::with_capacity(elites_n);
        for (cid, _) in &evaluated {
            let cand = &pop[*cid];
            if next_elites.iter().all(|eg| cand.dist(eg) >= 0.08) {
                next_elites.push(cand.clone());
                if next_elites.len() >= elites_n { break; }
            }
        }
        for (cid, _) in &evaluated {
            if next_elites.len() >= elites_n { break; }
            next_elites.push(pop[*cid].clone());
        }
        elite_opps = next_elites.clone();

        let mut next_pop = next_elites.clone();
        // 10 blended/uniform crossovers
        for _ in 0..10 {
            let p1 = &next_elites[rng.usize(next_elites.len())];
            let p2 = &next_elites[rng.usize(next_elites.len())];
            let ch = Genome::crossover(p1, p2, &mut rng).mutate(&mut rng, 0.25, 0.20);
            next_pop.push(ch);
        }
        // 5 Random Immigrants
        for _ in 0..5 {
            next_pop.push(Genome::random(&mut rng));
        }
        // 4 Macro-Mutations
        while next_pop.len() < pop_size {
            let p = &next_elites[rng.usize(next_elites.len())];
            next_pop.push(p.mutate(&mut rng, 0.55, 0.45));
        }
        pop = next_pop;
    }
}
