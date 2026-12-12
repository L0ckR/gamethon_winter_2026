"""Paired, full Red City evacuation tests against a fixed pool of 24 rivals."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from sim.constants import BASE_SPEED
import random

from experiments.run_benchmark import run_single_match
from ml.v3.train_rl_async import RL_OPP_POOL
from sim.maze_gen import random_maze_config

OUT = Path(__file__).parent
VARIANTS = {
    "control": ("red_city", {}),
    "waypoint": ("waypoint_scout", {}),
    "portal": ("portal_scout", {}),
    "boots": ("waypoint_scout", {"boots_first": True}),
    "impact": ("waypoint_scout", {"boots_first": True, "avoid_ball_impact_turns": 45}),
    "rescue": ("waypoint_scout", {"boots_first": True, "avoid_ball_impact_turns": 45,
                                  "wounded_supply_search": True}),
    "caps": ("waypoint_scout", {"boots_first": True, "avoid_ball_impact_turns": 45,
                                "wounded_supply_search": True, "caps_second": True, "caps_lead": True}),
    "caps_loot": ("waypoint_scout", {"boots_first": True, "avoid_ball_impact_turns": 45,
                                     "wounded_supply_search": True, "caps_second": True}),
    "caps_frontier": ("waypoint_scout", {"boots_first": True, "avoid_ball_impact_turns": 45,
                                        "wounded_supply_search": True, "caps_second": True,
                                        "caps_lead": True, "cap_frontiers_only": True}),
    "caps_phase": ("waypoint_scout", {"boots_first": True, "avoid_ball_impact_turns": 45,
                                     "wounded_supply_search": True, "caps_second": True,
                                     "caps_lead": True, "cap_frontiers_only": True,
                                     "known_ball_corridor_turns": 90}),
    "groups": ("waypoint_scout", {"boots_first": True, "avoid_ball_impact_turns": 45,
                                 "wounded_supply_search": True, "caps_second": True,
                                 "caps_lead": True, "cap_frontiers_only": True, "group_explore_turns": 180}),
    "gpu": ("cuda_frontier", {}),
    "gpu96": ("cuda_frontier", {"risk_horizon": 96}),
    "global": ("waypoint_scout", {"commit_all_frontiers": True, "recovery_horizon": 0,
                                  "frontier_weight": 7.0}),
    "column": ("column_scout", {}),
    "guide": ("column_scout", {"single_guide": True}),
    "tile": ("tile_scout", {}),
    "trail": ("trail_escort", {}),
    "scout": ("evac_scout", {}),
    "express": ("red_city", {
        "express_coins": 1, "fan_spread_rad": 0.0, "max_loot_dist": 26,
        "enable_intercept": False, "heal_hp_threshold": 75,
    }),
}

VARIANTS["groups_ball_guard"] = ("waypoint_scout", {**VARIANTS["groups"][1],
                                                   "known_ball_corridor_turns": 90, "ball_fog_turns": 5})
VARIANTS["verified_route"] = ("verified_route", VARIANTS["groups"][1])
VARIANTS["groups_rejoin"] = ("waypoint_scout", {**VARIANTS["groups"][1], "rejoin_safe_suffix": True})
VARIANTS["delivery_recovery"] = ("waypoint_scout", {**VARIANTS["groups_rejoin"][1], "delivery_stall_turns": 14})
VARIANTS["first_delivery_retry"] = ("waypoint_scout", {**VARIANTS["delivery_recovery"][1], "first_delivery_retry_budget": 300})
VARIANTS["supplied_retry"] = ("waypoint_scout", {**VARIANTS["first_delivery_retry"][1], "retry_protect_healthy": True})
VARIANTS["patient_retry"] = ("waypoint_scout", {**VARIANTS["supplied_retry"][1], "retry_pair_grace": 16})
VARIANTS["leave_hatch"] = ("waypoint_scout", {**VARIANTS["patient_retry"][1], "leave_hatch": True})
VARIANTS["hatch_convoy"] = ("waypoint_scout", {**VARIANTS["leave_hatch"][1], "follow_dormant_hatch": True})
VARIANTS["hatch_deadline"] = ("waypoint_scout", {**VARIANTS["leave_hatch"][1], "hatch_exit_margin": 2})
VARIANTS["portal_detour"] = ("waypoint_scout", {**VARIANTS["hatch_deadline"][1], "dead_end_teleport": True})

VARIANTS["portal_only"] = ("waypoint_scout", {**VARIANTS["patient_retry"][1], "dead_end_teleport": True})

VARIANTS["portal_known_walk"] = ("waypoint_scout", {**VARIANTS["portal_only"][1], "portal_requires_known_walk": True})

VARIANTS["enemy_track_floor"] = ("waypoint_scout", {**VARIANTS["portal_only"][1], "enemy_track_floor": True})

VARIANTS["maze_distance"] = ("maze_distance", {**VARIANTS["enemy_track_floor"][1]})

VARIANTS["maze_explore"] = ("maze_distance", {**VARIANTS["enemy_track_floor"][1], "frontier_information": 0.75})

VARIANTS["branch_escape"] = ("branch_escape", {**VARIANTS["enemy_track_floor"][1], "branch_escape": True})

VARIANTS["frontier_escape"] = ("frontier_escape", {**VARIANTS["enemy_track_floor"][1], "branch_escape": True})

def evaluate(job, *, decision_observer=None, braid_prob=None):
    variant, seed, compact, observed_supply, base_speed = job
    arch, params = VARIANTS[variant]
    opponents = [RL_OPP_POOL[(seed + i) % len(RL_OPP_POOL)] for i in range(24)]
    cfg = random_maze_config(random.Random(seed), scale="server_calibrated_full")
    cfg.radius, cfg.squad_size = 408, 7
    cfg.base_speed = base_speed
    if compact:
        cfg.room_stride = 4
    if braid_prob is not None:
        cfg.braid_prob = braid_prob
    if observed_supply:
        cfg.observed_supply = True
        cfg.coin_density = 152 / 40416
        cfg.cheese_density = 273 / 40416
        cfg.initial_bag_density = 164 / 40416
        cfg.hatch_density = 0.0145
        cfg.teleport_density = 0.0075
    search_stats = {}
    def observe_search(engine, agents, commands, focus):
        if engine.turn_no == 899:
            search_stats.update(agents[focus].search_stats)

    row = run_single_match(("evac-test", arch, params, opponents, seed, 900,
                            "server_calibrated_full", False), server_observations=True,
                           stream_variant=False, maze_cfg=cfg,
                           observe_decision=observe_search if arch == "cuda_frontier" else decision_observer)
    if search_stats:
        row["cuda_search"] = search_stats
    assert row["picked_coins"] == sum(row[k] for k in (
        "delivered_coins", "dropped_coins", "recalled_coins", "held_end"))
    row["geometry"] = "grid4" if compact else "server_calibrated_full"
    row["supply"] = "test23-43" if observed_supply else "standard"
    prefix = ("grid4_" if compact else "") + ("supply_" if observed_supply else "")
    prefix += f"walk{base_speed}_dash{row['base_dash_range']}_"
    target = OUT / f"{prefix}{variant}_{seed}.json"
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(row, ensure_ascii=False, indent=2))
    temp.replace(target)
    return {k: row[k] for k in ("seed", "rank", "score", "picked_coins", "delivered_coins", "losses")}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("seeds", type=int, nargs="+")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--grid4", action="store_true")
    parser.add_argument("--observed-supply", action="store_true")
    parser.add_argument("--base-speed", type=int, choices=(5, 8), default=BASE_SPEED)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [(args.variant, seed, args.grid4, args.observed_supply, args.base_speed) for seed in args.seeds]
        for summary in pool.map(evaluate, jobs):
            print(summary, flush=True)
