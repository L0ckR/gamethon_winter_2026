"""Deterministic Engine-Verified Synthetic Tactical Scenarios (>= 3,500 squad samples) for ml/v3."""
from __future__ import annotations

import pathlib
import random
import sys
from typing import Dict, List

import numpy as np
import torch

ROOT = pathlib.Path("/home/ivan/projects/gt")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.peek_convoy import PeekConvoyAgent
from ml.v3.action_space import (
    M_DASH0,
    M_HEAL_EVADE,
    M_LOOT0,
    M_PUSH_CENTER,
    build_squad_context,
    decode_squad_actions,
)
from ml.v3.features import MouseHistoryTracker, extract_squad_features
from sim.constants import CELL_EXIT, CELL_FLOOR, CELL_SPAWN, CELL_WALL, DIR_NAMES
from sim.engine import GameEngine, MouseState, RollingBall, TeamState, LootBag
from sim.maze_gen import MazeConfig, generate_maze

DATA_DIR = ROOT / "ml" / "v3" / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def _blank_arena(seed: int, radius: int = 44) -> GameEngine:
    cfg = MazeConfig(
        radius=radius,
        num_spawns=8,
        squad_size=5,
        coin_density=0.002,
        cheese_density=0.002,
        equip_density=0.0,
        hatch_density=0.0,
        teleport_density=0.0,
        num_balls=0,
        max_turns=300,
    )
    eng = GameEngine(team_ids=["ally", "rival"], maze_cfg=cfg, seed=seed, round_id=f"syn-{seed}")
    return eng


def _clear_enemies_far(eng: GameEngine) -> None:
    for m in eng.teams["rival"].mice:
        m.alive = False


def _record_sample(eng: GameEngine, target_macros: List[int], target_recall: int, out: List[dict]) -> bool:
    helper = PeekConvoyAgent()
    hist = MouseHistoryTracker()
    obs = eng.get_observation("ally")
    obs.pop("_simMeta", None)
    hist.update(obs)
    ctx = build_squad_context(helper, obs, update_helper=True)
    if not ctx.mice or len(target_macros) != len(ctx.mice):
        return False
    # Verify strict mask legality!
    for i, mac in enumerate(target_macros):
        if not (0 <= mac < len(ctx.action_mask[i]) and ctx.action_mask[i][mac]):
            return False
    if target_recall == 1 and not ctx.recall_legal:
        return False

    # Verify decoder executes cleanly without errors
    cmd = decode_squad_actions(helper, obs, ctx, target_macros, bool(target_recall))
    if target_recall == 1 and not cmd.get("recall"):
        return False

    feats = extract_squad_features(helper, ctx, hist)
    y_mac = np.full(10, -100, dtype=np.int64)
    y_mac[: len(target_macros)] = target_macros
    out.append({
        **feats,
        "target_macros": y_mac,
        "target_recall": np.float32(target_recall),
    })
    return True


def generate_synthetic_dataset(n_per_family: int = 550, seed: int = 777) -> pathlib.Path:
    rng = random.Random(seed)
    samples: List[dict] = []

    # Family 1: Spawn-Exit Breakout (all 5 mice in spawn -> PUSH_CENTER)
    for k in range(n_per_family):
        eng = _blank_arena(seed + k)
        _clear_enemies_far(eng)
        eng.turn_no = rng.randint(1, 9)
        eng._recompute_observations()
        _record_sample(eng, [M_PUSH_CENTER] * 5, 0, samples)

    # Family 2: Low-HP Heal Shield (hp <= 50, cheese >= 1, safe cell -> M_HEAL_EVADE)
    for k in range(n_per_family):
        eng = _blank_arena(seed + 10000 + k)
        _clear_enemies_far(eng)
        eng.turn_no = rng.randint(25, 120)
        tm = eng.teams["ally"]
        cx, cy = eng.maze.cx, eng.maze.cy
        for i, m in enumerate(tm.mice):
            m.x, m.y = cx + 12 + i, cy + 5
            eng.maze.grid[m.y, m.x] = CELL_FLOOR
            m.hp = rng.choice([25, 40, 50]) if i < 2 else 100
            m.cheese = 1
            m.coins = rng.randint(2, 5)
        eng._recompute_observations()
        tgt = [M_HEAL_EVADE if m.hp <= 50 else M_PUSH_CENTER for m in tm.mice]
        _record_sample(eng, tgt, 0, samples)

    # Family 3: Ball-6 Corridor Dodge (ball rolling toward mouse 0 -> M_HEAL_EVADE / safe sidestep)
    for k in range(n_per_family):
        eng = _blank_arena(seed + 20000 + k)
        _clear_enemies_far(eng)
        eng.turn_no = 30
        tm = eng.teams["ally"]
        cx, cy = eng.maze.cx, eng.maze.cy
        for dx in range(-4, 10):
            eng.maze.grid[cy + 15, cx + dx] = CELL_FLOOR
        eng.maze.grid[cy + 14, cx] = CELL_FLOOR
        m0 = tm.mice[0]
        m0.x, m0.y = cx, cy + 15
        m0.facing = 1  # right -> sees ball
        m0.hp = 100
        m0.coins = 4
        for i in range(1, 5):
            tm.mice[i].alive = False
        eng.balls = [RollingBall(cx + 4, cy + 15, 3, active_from_turn=0)]  # moving left toward m0!
        eng._recompute_observations()
        _record_sample(eng, [M_HEAL_EVADE], 0, samples)

    # Family 4: 2-on-1 Focus-Fire Takedown (2 escorts in dash range of rival -> both DASH_ENEMY[0])
    for k in range(n_per_family):
        eng = _blank_arena(seed + 30000 + k)
        eng.turn_no = 40
        cx, cy = eng.maze.cx, eng.maze.cy
        for dy in range(-5, 6):
            for dx in range(-5, 6):
                eng.maze.grid[cy + 20 + dy, cx + dx] = CELL_FLOOR
        riv = eng.teams["rival"].mice[0]
        riv.alive = True
        riv.x, riv.y = cx, cy + 20
        riv.facing = 0  # up
        riv.hp = 100
        riv.coins = 5
        riv.immunity_turns = 0
        for j in range(1, 5):
            eng.teams["rival"].mice[j].alive = False

        al = eng.teams["ally"].mice
        al[0].x, al[0].y, al[0].facing, al[0].coins, al[0].dash_cooldown = cx, cy + 23, 0, 0, 0  # backstab 50!
        al[1].x, al[1].y, al[1].facing, al[1].coins, al[1].dash_cooldown = cx - 3, cy + 20, 1, 1, 0  # side 30!
        al[2].x, al[2].y, al[2].facing, al[2].coins, al[2].dash_cooldown = cx + 3, cy + 20, 3, 0, 0  # side 30!
        for j in (3, 4):
            al[j].alive = False
        eng._recompute_observations()
        _record_sample(eng, [M_DASH0, M_DASH0, M_DASH0], 0, samples)

    # Family 5: 7-Coin Carrier Express Delivery (carrier with 7 coins near rival -> PUSH_CENTER, never dash!)
    for k in range(n_per_family):
        eng = _blank_arena(seed + 40000 + k)
        eng.turn_no = 80
        cx, cy = eng.maze.cx, eng.maze.cy
        for dy in range(-6, 7):
            for dx in range(-6, 7):
                eng.maze.grid[cy + 14 + dy, cx + dx] = CELL_FLOOR
        riv = eng.teams["rival"].mice[0]
        riv.alive = True
        riv.x, riv.y, riv.facing, riv.hp, riv.coins, riv.immunity_turns = cx + 3, cy + 14, 3, 100, 1, 0
        for j in range(1, 5):
            eng.teams["rival"].mice[j].alive = False
        al0 = eng.teams["ally"].mice[0]
        al0.x, al0.y, al0.facing, al0.coins, al0.belt, al0.hp = cx, cy + 14, 0, 7, 1, 100
        for j in range(1, 5):
            eng.teams["ally"].mice[j].alive = False
        eng._recompute_observations()
        _record_sample(eng, [M_PUSH_CENTER], 0, samples)

    # Family 6: Unvisited Bag Selection (mouse with empty pocket next to bag -> M_LOOT0)
    for k in range(n_per_family):
        eng = _blank_arena(seed + 50000 + k)
        _clear_enemies_far(eng)
        eng.turn_no = 35
        cx, cy = eng.maze.cx, eng.maze.cy
        for dy in range(-4, 5):
            for dx in range(-4, 5):
                eng.maze.grid[cy + 22 + dy, cx + dx] = CELL_FLOOR
        eng.coins.clear(); eng.cheese.clear(); eng.bags.clear()
        eng.bags[(cx, cy + 20)] = LootBag(cx, cy + 20, coins=3, belt=1)
        al0 = eng.teams["ally"].mice[0]
        al0.x, al0.y, al0.facing, al0.coins = cx, cy + 23, 0, 0
        for j in range(1, 5):
            eng.teams["ally"].mice[j].alive = False
        eng._recompute_observations()
        _record_sample(eng, [M_LOOT0], 0, samples)

    # Family 7: Multi-Wave Recall Timing (1 empty mouse left far at T=180 -> recall=1)
    for k in range(n_per_family):
        eng = _blank_arena(seed + 60000 + k, radius=60)
        _clear_enemies_far(eng)
        eng.turn_no = rng.randint(150, 220)
        eng.max_turns = 500
        tm = eng.teams["ally"]
        tm.expedition_start_turn = 100
        al0 = tm.mice[0]
        al0.x, al0.y, al0.coins = eng.maze.cx + 50, eng.maze.cy, 0
        for j in range(1, 5):
            tm.mice[j].alive = False
        eng._recompute_observations()
        _record_sample(eng, [M_HEAL_EVADE], 1, samples)

    out_path = DATA_DIR / "synth_tactical.pt"
    packed = {
        k: torch.from_numpy(np.stack([s[k] for s in samples]))
        for k in samples[0].keys()
    }
    torch.save(packed, str(out_path))
    print(f"Saved {len(samples)} verified synthetic tactical samples -> {out_path}", flush=True)
    return out_path


if __name__ == "__main__":
    generate_synthetic_dataset()
