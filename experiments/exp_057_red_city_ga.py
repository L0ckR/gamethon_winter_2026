"""Multi-core Diversity-Preserving Genetic Algorithm for RedCityAgent (823x823, 7 mice).

Upgraded mechanics:
- 52 behavioral & tactical alleles (including fog_probe_steps, blocked_corridor_policy,
  counterdash_policy, escort_radius, return_slack_turns, failed_loot_cooldown).
- Honest fitness aligned with tournament score: separates ball_hits, caps_spent, and real_ball_deaths,
  and removes empty-evacuation distortion.
- 8 distinct archetype founders + pop=24 (5 diverse elites, 10 blended/uniform crossovers,
  5 Random Immigrants, 4 Macro-Mutations) + parallel 6-seed validation gate (VAL_SEEDS).
"""
from __future__ import annotations

import json
import multiprocessing as mp
import pathlib
import random
import time
from typing import Any, Dict, List, Tuple

from agents.archetypes import create_agent
from agents.red_city import RedCityAgent
from ml.v3.server_profile import LOCAL_TEAMS, arena
from ml.v3.train_rl_async import RL_OPP_POOL
from sim.engine import GameEngine

OUT_DIR = pathlib.Path("/home/ivan/projects/gt/experiments/exp_057_red_city")
OUT_DIR.mkdir(parents=True, exist_ok=True)
BEST_PATH = OUT_DIR / "best_params.json"
HIST_PATH = OUT_DIR / "ga_history.jsonl"

VAL_SEEDS = [91001, 91002, 91003, 91004, 91005, 91006]

GENE_SPACE: Dict[str, Tuple[str, float, float]] = {
    # Navigation, Fan-Out, Fog & Corridor Policy
    "unknown_cost": ("float", 1.02, 1.38),
    "h_weight": ("float", 1.12, 1.45),
    "ally_path_penalty": ("float", 0.0, 1.80),
    "fan_spread_rad": ("float", 0.0, 0.45),
    "fan_inner_r": ("float", 75.0, 220.0),
    "fragile_uk_cost": ("float", 1.08, 1.50),
    "soft_outer_margin": ("float", 12.0, 36.0),
    "fog_probe_steps": ("int", 0, 3),
    "blocked_corridor_policy": ("int", 0, 2),
    # Ball & Trap Avoidance
    "ball_lookahead_turns": ("int", 1, 3),
    "ball_memory_turns": ("int", 4, 18),
    "ball_lane_memory_turns": ("int", 12, 30),
    "death_zone_turns": ("int", 20, 70),
    "death_zone_radius": ("int", 1, 4),
    # Armor-Train Looting & Priorities
    "cheese_target": ("int", 2, 4),
    "cap_priority_mult": ("float", 0.60, 2.20),
    "cheese_priority_mult": ("float", 0.60, 2.20),
    "belt_priority_mult": ("float", 0.60, 2.20),
    "boots_priority_mult": ("float", 0.60, 2.20),
    "bag_priority_mult": ("float", 0.60, 2.20),
    "cheese_detour_zero": ("float", 24.0, 55.0),
    "cheese_detour_one": ("float", 12.0, 38.0),
    "bag_detour": ("float", 18.0, 46.0),
    "equip_detour": ("float", 16.0, 44.0),
    "coin_detour": ("float", 12.0, 34.0),
    "coin_detour_inner": ("float", 8.0, 26.0),
    "max_loot_dist": ("int", 35, 72),
    "max_loot_outward_dr": ("float", 2.0, 12.0),
    "failed_loot_cooldown": ("int", 0, 15),
    # Express & Healing
    "express_coins": ("int", 4, 7),
    "express_r_inner": ("float", 110.0, 260.0),
    "return_slack_turns": ("int", 15, 75),
    "heal_hp_threshold": ("choice", 50, 75),
    "carrier_heal_hp": ("choice", 50, 75),
    "surplus_cheese_heal_hp": ("choice", 50, 75),
    # Full Squad Combat Tactics
    "enable_combat": ("bool", 0, 1),
    "focus_fire_joint": ("bool", 0, 1),
    "armor_strip_2v1": ("bool", 0, 1),
    "enable_intercept": ("bool", 0, 1),
    "protect_carrier_fight": ("bool", 0, 1),
    "escort_radius": ("step4", 0, 12),
    "counterdash_policy": ("int", 0, 2),
    "allow_boost_kill": ("bool", 0, 1),
    "combat_poke_50": ("bool", 0, 1),
    "spawn_ring_hunt_turns": ("int", 0, 40),
    "carrier_coin_protect": ("int", 1, 4),
    "combat_min_hp": ("int", 70, 100),
    "combat_detour": ("float", 3.0, 16.0),
    "intercept_max_dist": ("int", 6, 16),
    # Recall & Anti-stall
    "recall_min_r": ("float", 175.0, 270.0),
    "recall_evac_threshold": ("int", 1, 5),
    "no_progress_reset_turns": ("int", 10, 24),
}


def _clamp_gene(name: str, val: Any) -> Any:
    kind, lo, hi = GENE_SPACE[name]
    if kind == "bool":
        return bool(val)
    if kind == "choice":
        return 75 if float(val) >= 62.5 else 50
    if kind == "step4":
        snapped = round(float(val) / 4.0) * 4
        return int(max(lo, min(hi, snapped)))
    if kind == "int":
        return int(max(lo, min(hi, round(float(val)))))
    return round(float(max(lo, min(hi, float(val)))), 3)


def _baseline_genome() -> Dict[str, Any]:
    return {k: _clamp_gene(k, RedCityAgent.DEFAULT_PARAMS[k]) for k in GENE_SPACE}


def _founder_genomes() -> List[Dict[str, Any]]:
    base = _baseline_genome()

    def _mk(ovr: Dict[str, Any]) -> Dict[str, Any]:
        g = dict(base)
        g.update(ovr)
        return {k: _clamp_gene(k, v) for k, v in g.items()}

    f1_tank = _mk({
        "enable_combat": False, "cheese_target": 4, "ball_lookahead_turns": 2,
        "cap_priority_mult": 1.8, "cheese_priority_mult": 1.6, "fragile_uk_cost": 1.32,
        "bag_detour": 36.0, "express_coins": 5, "express_r_inner": 200.0,
        "fog_probe_steps": 1, "blocked_corridor_policy": 1, "return_slack_turns": 60,
    })
    f2_cc = _mk({
        "unknown_cost": 1.12, "ball_lookahead_turns": 1, "ball_memory_turns": 4,
        "ball_lane_memory_turns": 18, "cheese_target": 2, "cheese_detour_zero": 28.0,
        "cheese_detour_one": 14.0, "bag_detour": 26.0, "equip_detour": 24.0,
        "coin_detour": 22.0, "coin_detour_inner": 14.0, "express_coins": 6,
        "express_r_inner": 165.0, "carrier_coin_protect": 4, "combat_min_hp": 75,
        "combat_detour": 14.0, "recall_min_r": 185.0, "no_progress_reset_turns": 24,
        "protect_carrier_fight": False, "fog_probe_steps": 0, "counterdash_policy": 0,
        "failed_loot_cooldown": 0, "blocked_corridor_policy": 0,
    })
    f3_fan = _mk({
        "fan_spread_rad": 0.32, "fan_inner_r": 150.0, "ally_path_penalty": 1.20,
        "cheese_target": 3, "bag_detour": 32.0, "coin_detour": 26.0, "express_coins": 5,
        "fog_probe_steps": 2, "failed_loot_cooldown": 10, "blocked_corridor_policy": 2,
    })
    f4_focus = _mk({
        "enable_combat": True, "focus_fire_joint": True, "armor_strip_2v1": True,
        "enable_intercept": True, "combat_poke_50": True, "allow_boost_kill": True,
        "counterdash_policy": 2, "carrier_coin_protect": 3, "combat_min_hp": 78,
        "combat_detour": 12.0, "intercept_max_dist": 13, "ball_lookahead_turns": 1,
        "express_coins": 6, "fog_probe_steps": 3,
    })
    f5_ring_hunter = _mk({
        "spawn_ring_hunt_turns": 25, "enable_combat": True, "focus_fire_joint": True,
        "armor_strip_2v1": True, "enable_intercept": True, "protect_carrier_fight": True,
        "counterdash_policy": 2, "combat_poke_50": True, "allow_boost_kill": True,
        "combat_detour": 14.0, "intercept_max_dist": 14, "express_coins": 6,
    })
    f6_bodyguard = _mk({
        "protect_carrier_fight": True, "escort_radius": 8, "focus_fire_joint": True,
        "armor_strip_2v1": True, "enable_intercept": True, "counterdash_policy": 1,
        "cheese_target": 4, "ball_lookahead_turns": 2, "express_coins": 5,
        "carrier_coin_protect": 2, "combat_min_hp": 80, "blocked_corridor_policy": 1,
    })
    f7_rush = _mk({
        "express_coins": 4, "express_r_inner": 240.0, "return_slack_turns": 30,
        "unknown_cost": 1.04, "h_weight": 1.38, "recall_evac_threshold": 2,
        "bag_detour": 22.0, "coin_detour": 16.0, "equip_detour": 18.0,
        "cheese_target": 2, "soft_outer_margin": 14.0, "fog_probe_steps": 3,
        "blocked_corridor_policy": 2,
    })
    f8_scavenger = _mk({
        "bag_detour": 44.0, "bag_priority_mult": 2.0, "cap_priority_mult": 2.0,
        "belt_priority_mult": 2.0, "boots_priority_mult": 1.6, "max_loot_dist": 68,
        "max_loot_outward_dr": 10.0, "cheese_target": 4, "express_coins": 7,
        "failed_loot_cooldown": 12, "return_slack_turns": 70, "escort_radius": 4,
    })
    return [f1_tank, f2_cc, f3_fan, f4_focus, f5_ring_hunter, f6_bodyguard, f7_rush, f8_scavenger]


def _random_genome(rng: random.Random) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, (kind, lo, hi) in GENE_SPACE.items():
        if kind == "bool":
            out[k] = rng.random() < 0.5
        elif kind == "choice":
            out[k] = rng.choice([50, 75])
        elif kind == "step4":
            out[k] = rng.choice([0, 4, 8, 12])
        elif kind == "int":
            out[k] = rng.randint(int(lo), int(hi))
        else:
            out[k] = round(rng.uniform(lo, hi), 3)
    return out


def _genome_dist(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    tot = 0.0
    for k, (kind, lo, hi) in GENE_SPACE.items():
        if kind in ("bool", "choice"):
            tot += 0.0 if a[k] == b[k] else 1.0
        else:
            span = max(1e-6, float(hi - lo))
            tot += abs(float(a[k]) - float(b[k])) / span
    return tot / len(GENE_SPACE)


def _mutate(genome: Dict[str, Any], rng: random.Random, rate: float = 0.25, scale: float = 0.22) -> Dict[str, Any]:
    out = dict(genome)
    for k, (kind, lo, hi) in GENE_SPACE.items():
        if rng.random() > rate:
            continue
        if kind == "bool":
            out[k] = not bool(out[k])
        elif kind == "choice":
            out[k] = 50 if out[k] == 75 else 75
        elif kind == "step4":
            out[k] = _clamp_gene(k, int(out[k]) + rng.choice([-4, 4]))
        elif kind == "int":
            step = max(1, int(round((hi - lo) * scale)))
            out[k] = _clamp_gene(k, int(out[k]) + rng.randint(-step, step))
        else:
            sigma = (hi - lo) * scale
            out[k] = _clamp_gene(k, float(out[k]) + rng.gauss(0.0, sigma))
    return out


def _crossover(a: Dict[str, Any], b: Dict[str, Any], rng: random.Random) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, (kind, _, _) in GENE_SPACE.items():
        if kind == "float" and rng.random() < 0.5:
            alpha = rng.uniform(0.25, 0.75)
            out[k] = _clamp_gene(k, alpha * float(a[k]) + (1.0 - alpha) * float(b[k]))
        else:
            out[k] = a[k] if rng.random() < 0.5 else b[k]
    return out


def _eval_single_seed(args: Tuple[Dict[str, Any], int, str]) -> Dict[str, float]:
    params, seed, tag = args
    rng = random.Random(seed)
    cfg = arena(rng, 900)
    opps_pick = [RL_OPP_POOL[(seed + i) % len(RL_OPP_POOL)] for i in range(LOCAL_TEAMS - 1)]
    team_ids = ["ga_cand"] + [f"opp{i}_{n}" for i, n in enumerate(opps_pick)]
    agents = {"ga_cand": create_agent("red_city", params)}
    for tid, n in zip(team_ids[1:], opps_pick):
        agents[tid] = create_agent(n)
    eng = GameEngine(team_ids=team_ids, maze_cfg=cfg, seed=seed, round_id=f"{tag}-{seed}")
    ev_m_sum = 0
    ev_c_sum = 0
    ball_hits = 0
    caps_spent = 0
    real_ball_deaths = 0
    for _ in range(900):
        prev_caps = {m.id: int(m.cap) for m in eng.teams["ga_cand"].mice if m.alive}
        cmds = {}
        for tid in team_ids:
            o = eng.get_observation(tid)
            o.pop("_simMeta", None)
            cmds[tid] = agents[tid].act(o)
        eng.step(cmds)
        tm = eng.teams["ga_cand"]
        ev_m_sum += int(tm.step_evac_mice)
        ev_c_sum += int(tm.step_evac_coins)
        ball_mids = [ev.get("mouseId") for ev in tm.last_trap_events if ev.get("type") == "ball"]
        if ball_mids:
            dead_mids = {mv.get("mouseId") for mv in tm.last_moves if mv.get("alive") is False}
            ball_hits += len(ball_mids)
            caps_spent += sum(1 for mid in ball_mids if prev_caps.get(mid, 0) > 0 and mid not in dead_mids)
            real_ball_deaths += sum(1 for mid in ball_mids if mid in dead_mids)
    tm = eng.teams["ga_cand"]
    return {
        "score": float(tm.score),
        "evac_mice": float(ev_m_sum),
        "evac_coins": float(ev_c_sum),
        "deaths": float(tm.total_losses),
        "ball_hits": float(ball_hits),
        "caps_spent": float(caps_spent),
        "real_ball_deaths": float(real_ball_deaths),
        "kills": float(tm.kills),
    }


def _agg_metrics(rows: List[Dict[str, float]]) -> Tuple[float, Dict[str, float]]:
    n = max(1, len(rows))
    ms = sum(r["score"] for r in rows) / n
    mem = sum(r["evac_mice"] for r in rows) / n
    mec = sum(r["evac_coins"] for r in rows) / n
    md = sum(r["deaths"] for r in rows) / n
    mbh = sum(r["ball_hits"] for r in rows) / n
    mcs = sum(r["caps_spent"] for r in rows) / n
    mbd = sum(r["real_ball_deaths"] for r in rows) / n
    mk = sum(r["kills"] for r in rows) / n
    # Honest score-aligned fitness (never rewards empty evacuations or cap absorbs as deaths)
    fit = ms - 8.0 * mbd - 0.8 * md
    stats = {
        "fitness": round(fit, 2),
        "mean_score": round(ms, 2),
        "mean_evac_mice": round(mem, 2),
        "mean_evac_coins": round(mec, 2),
        "mean_deaths": round(md, 2),
        "mean_ball_hits": round(mbh, 2),
        "mean_caps_spent": round(mcs, 2),
        "mean_ball_deaths": round(mbd, 2),
        "mean_kills": round(mk, 2),
    }
    return fit, stats


def _eval_candidate(args: Tuple[int, Dict[str, Any], List[int]]) -> Tuple[int, float, Dict[str, float]]:
    cid, params, seeds = args
    rows = [_eval_single_seed((params, s, f"ga-{cid}")) for s in seeds]
    fit, stats = _agg_metrics(rows)
    return cid, fit, stats


def main() -> None:
    rng = random.Random(20261212)
    pop_size = 24
    elites = 5
    seeds_per_gen = 3
    workers = 8

    founders = _founder_genomes()
    pop: List[Dict[str, Any]] = list(founders)
    if BEST_PATH.exists():
        try:
            loaded = json.loads(BEST_PATH.read_text(encoding="utf-8")).get("params") or {}
            merged = {k: _clamp_gene(k, loaded.get(k, founders[0][k])) for k in GENE_SPACE}
            pop.append(merged)
        except Exception:
            pass
    while len(pop) < pop_size:
        if len(pop) % 3 == 0:
            pop.append(_random_genome(rng))
        else:
            pop.append(_mutate(rng.choice(founders), rng, rate=0.30, scale=0.25))

    best_val_fit = -1e9
    best_gen_fit = -1e9
    gen = 0
    with mp.Pool(workers) as pool:
        while True:
            gen += 1
            t0 = time.time()
            seeds = [rng.randint(100_000, 9_999_999) for _ in range(seeds_per_gen)]
            tasks = [(i, pop[i], seeds) for i in range(len(pop))]
            evaluated = pool.map(_eval_candidate, tasks)
            evaluated.sort(key=lambda x: -x[1])

            dists = []
            for i in range(len(pop)):
                for j in range(i + 1, len(pop)):
                    dists.append(_genome_dist(pop[i], pop[j]))
            mean_div = sum(dists) / max(1, len(dists))

            best_cid, best_fit, best_stats = evaluated[0]
            best_params = pop[best_cid]
            dt = time.time() - t0
            print(
                f"[GA gen={gen:03d}] dt={dt:.1f}s div={mean_div:.3f} fit={best_fit:.1f} "
                f"sc={best_stats['mean_score']:.1f} evacM={best_stats['mean_evac_mice']:.2f} "
                f"evacC={best_stats['mean_evac_coins']:.1f} D={best_stats['mean_deaths']:.1f} "
                f"ballD={best_stats['mean_ball_deaths']:.2f} caps={best_stats['mean_caps_spent']:.2f} K={best_stats['mean_kills']:.1f}",
                flush=True,
            )

            val_stats = None
            if best_fit > best_gen_fit or gen % 3 == 0 or not BEST_PATH.exists():
                best_gen_fit = max(best_gen_fit, best_fit)
                val_rows = pool.map(_eval_single_seed, [(best_params, s, "ga-val") for s in VAL_SEEDS])
                val_fit, val_stats = _agg_metrics(val_rows)
                print(
                    f"[GA-VAL6 gen={gen:03d}] val_fit={val_fit:.1f} sc={val_stats['mean_score']:.1f} "
                    f"evacM={val_stats['mean_evac_mice']:.2f} evacC={val_stats['mean_evac_coins']:.1f} "
                    f"D={val_stats['mean_deaths']:.1f} ballD={val_stats['mean_ball_deaths']:.2f} "
                    f"caps={val_stats['mean_caps_spent']:.2f} K={val_stats['mean_kills']:.1f}",
                    flush=True,
                )
                if val_fit > best_val_fit or not BEST_PATH.exists():
                    best_val_fit = val_fit
                    tmp = BEST_PATH.with_suffix(".tmp")
                    tmp.write_text(
                        json.dumps({"gen": gen, "val_stats": val_stats, "gen_stats": best_stats, "params": best_params}, indent=2),
                        encoding="utf-8",
                    )
                    tmp.replace(BEST_PATH)

            rec = {
                "gen": gen,
                "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                "div": round(mean_div, 4),
                "seeds": seeds,
                "best_stats": best_stats,
                "val_stats": val_stats,
                "best_params": best_params,
                "top3": [{"fit": round(f, 2), **st} for _, f, st in evaluated[:3]],
            }
            with HIST_PATH.open("a", encoding="utf-8") as hf:
                hf.write(json.dumps(rec) + "\n")

            elite_genomes: List[Dict[str, Any]] = []
            for cid, _, _ in evaluated:
                cand = pop[cid]
                if all(_genome_dist(cand, eg) >= 0.08 for eg in elite_genomes):
                    elite_genomes.append(cand)
                if len(elite_genomes) >= elites:
                    break
            for cid, _, _ in evaluated:
                if len(elite_genomes) >= elites:
                    break
                if pop[cid] not in elite_genomes:
                    elite_genomes.append(pop[cid])

            next_pop = list(elite_genomes)
            for _ in range(10):
                p1 = rng.choice(elite_genomes)
                p2 = rng.choice(elite_genomes)
                child = _crossover(p1, p2, rng)
                next_pop.append(_mutate(child, rng, rate=0.25, scale=0.20))
            for _ in range(5):
                next_pop.append(_random_genome(rng))
            while len(next_pop) < pop_size:
                next_pop.append(_mutate(rng.choice(elite_genomes), rng, rate=0.55, scale=0.45))
            pop = next_pop[:pop_size]


if __name__ == "__main__":
    main()
