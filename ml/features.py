"""Feature extraction & Macro-Action Masking for Entity + Ego-Grid Transformer (BC & PPO)."""
from __future__ import annotations
import math
from typing import Dict, List, Tuple
import numpy as np

from agents.memory import WorldMemory
from sim.constants import (
    BASE_CHEESE_CAP,
    BASE_COIN_CAP,
    BELT_BONUS,
    CELL_EXIT,
    CELL_FLOOR,
    CELL_VOID,
    CELL_WALL,
    LOSS_PENALTY_RATE,
    NAME_TO_DIR,
    RECALL_MAX_ALIVE,
    mouse_speed,
)

GRID_HALF = 10
GRID_SIZE = 2 * GRID_HALF + 1  # 21x21 ego grid (covers 10 cells in each direction)
GRID_CHANNELS = 11

MAX_ALLIES = 10
MAX_ENEMIES = 12
MAX_CANDS = 24

ALLY_DIM = 18
ENEMY_DIM = 16
CAND_DIM = 18
GLOBAL_DIM = 10

# Total macro actions per mouse:
# 0..23  : move to candidate i
# 24..35 : dash enemy j
# 36..39 : turn in place (up/right/down/left)
# 40..41 : heal (1 or 2 cheese)
# 42     : wait/evade
NUM_ACTIONS = MAX_CANDS + MAX_ENEMIES + 4 + 2 + 1  # 43

CAND_KINDS = ("coin", "bag", "boots", "belt", "armor", "cap", "cheese", "frontier", "exit")
KIND_TO_IDX = {k: i for i, k in enumerate(CAND_KINDS)}


def extract_mouse_ego_grid(mem: WorldMemory, mx: int, my: int, allies: List[dict]) -> np.ndarray:
    """Build [11, 21, 21] float32 egocentric tensor around (mx, my)."""
    g = np.zeros((GRID_CHANNELS, GRID_SIZE, GRID_SIZE), dtype=np.float32)
    if mem.W == 0 or mem.H == 0:
        return g

    # Slice bounds in mem.grid coordinates
    lx0 = mx - GRID_HALF - mem.ox
    ly0 = my - GRID_HALF - mem.oy
    for gy in range(GRID_SIZE):
        my_l = ly0 + gy
        if my_l < 0 or my_l >= mem.H:
            g[2, gy, :] = 1.0  # unknown
            continue
        for gx in range(GRID_SIZE):
            mx_l = lx0 + gx
            if mx_l < 0 or mx_l >= mem.W:
                g[2, gy, gx] = 1.0
                continue
            c = int(mem.grid[my_l, mx_l])
            if c == CELL_WALL:
                g[0, gy, gx] = 1.0
            elif c == CELL_FLOOR:
                g[1, gy, gx] = 1.0
            elif c == CELL_VOID:
                g[2, gy, gx] = 1.0
            elif c == CELL_EXIT:
                g[1, gy, gx] = 1.0
                g[3, gy, gx] = 1.0

    def _put(ch: int, wx: int, wy: int, val: float = 1.0):
        gx = wx - mx + GRID_HALF
        gy = wy - my + GRID_HALF
        if 0 <= gx < GRID_SIZE and 0 <= gy < GRID_SIZE:
            g[ch, gy, gx] = max(g[ch, gy, gx], val)

    for (x, y), amt in mem.coins.items():
        _put(4, x, y, min(1.0, amt / 3.0))
    for (x, y), amt in mem.cheese.items():
        _put(5, x, y, min(1.0, amt / 2.0))
    for s in (mem.boots, mem.belts, mem.armors, mem.caps):
        for (x, y) in s:
            _put(6, x, y, 1.0)
    for (x, y), b in mem.bags.items():
        _put(7, x, y, min(1.0, max(0.3, int(b.get("coins", 1)) / 5.0)))
    for (x, y), (_, af) in mem.traps.items():
        if mem.turn_no >= af - 1:
            _put(8, x, y, 1.0)
    for (x, y) in mem.ball_danger_cells:
        _put(9, x, y, 1.0)
    for em in mem.enemies.values():
        _put(10, int(em["position"][0]), int(em["position"][1]), 1.0)
    for al in allies:
        _put(1, int(al["position"][0]), int(al["position"][1]), 1.0)
    return g


def extract_entity_features(
    mem: WorldMemory,
    self_mouse: dict,
    all_mice: List[dict],
    candidates: List,
    enemy_list: List[dict],
    can_dash_flags: List[bool],
) -> Dict[str, np.ndarray]:
    """Build fixed-size tensors for Entity + Ego-Grid Transformer + Action Mask."""
    mx, my = int(self_mouse["position"][0]), int(self_mouse["position"][1])
    norm_r = max(20.0, mem.radius_est)

    ego = extract_mouse_ego_grid(mem, mx, my, all_mice)

    # Global summary vector
    turns_frac = mem.turn_no / max(1.0, float(mem.max_turns))
    loss_cost = mem.est_score * LOSS_PENALTY_RATE
    glob = np.array([
        turns_frac,
        min(3.0, mem.est_score / 3000.0),
        min(2.0, loss_cost / 30.0),
        len(all_mice) / 10.0,
        mem.exp_losses / 10.0,
        min(1.0, mem.explored_count() / max(1000.0, math.pi * norm_r * norm_r)),
        1.0 if 0 < len(all_mice) <= RECALL_MAX_ALIVE else 0.0,
        min(1.0, mem.exit_distance(mx, my) / (norm_r * 1.5)),
        1.0 if bool(mem.exit_cells) else 0.0,
        min(1.0, len(mem.enemies) / 10.0),
    ], dtype=np.float32)

    # Ally tokens [10, ALLY_DIM]
    allies_arr = np.zeros((MAX_ALLIES, ALLY_DIM), dtype=np.float32)
    ally_mask = np.zeros(MAX_ALLIES, dtype=np.bool_)
    for i, a in enumerate(all_mice[:MAX_ALLIES]):
        ax, ay = int(a["position"][0]), int(a["position"][1])
        eq = a.get("equipment") or {}
        pk = a.get("pocket") or {}
        belt = int(eq.get("belt", 0))
        c_cap = BASE_COIN_CAP + (BELT_BONUS if belt > 0 else 0)
        ch_cap = BASE_CHEESE_CAP + (BELT_BONUS if belt > 0 else 0)
        fdir = NAME_TO_DIR.get(a.get("facing", "up"), 0)
        v = allies_arr[i]
        v[0] = np.clip((ax - mx) / norm_r, -2.0, 2.0)
        v[1] = np.clip((ay - my) / norm_r, -2.0, 2.0)
        v[2] = int(a.get("hp", 100)) / 100.0
        v[3 + fdir] = 1.0
        v[7] = mouse_speed(a) / 7.0
        v[8] = int(pk.get("coins", 0)) / max(1.0, float(c_cap))
        v[9] = int(pk.get("cheese", 0)) / max(1.0, float(ch_cap))
        v[10] = float(int(eq.get("boots", 0)) > 0)
        v[11] = float(belt > 0)
        v[12] = float(int(eq.get("armor", 0)) > 0)
        v[13] = float(int(eq.get("cap", 0)) > 0)
        v[14] = int(a.get("dashCooldown", 0)) / 4.0
        v[15] = int(a.get("immunityTurns", 0)) / 5.0
        v[16] = min(1.5, mem.exit_distance(ax, ay) / norm_r)
        v[17] = 1.0 if a["id"] == self_mouse["id"] else 0.0
        ally_mask[i] = True

    # Enemy tokens [12, ENEMY_DIM]
    enemies_arr = np.zeros((MAX_ENEMIES, ENEMY_DIM), dtype=np.float32)
    enemy_mask = np.zeros(MAX_ENEMIES, dtype=np.bool_)
    for j, em in enumerate(enemy_list[:MAX_ENEMIES]):
        ex, ey = int(em["position"][0]), int(em["position"][1])
        eq = em.get("equipment") or {}
        pk = em.get("pocket") or {}
        fdir = NAME_TO_DIR.get(em.get("facing", "up"), 0)
        v = enemies_arr[j]
        v[0] = np.clip((ex - mx) / norm_r, -2.0, 2.0)
        v[1] = np.clip((ey - my) / norm_r, -2.0, 2.0)
        v[2] = int(em.get("hp", 100)) / 100.0
        v[3 + fdir] = 1.0
        v[7] = int(pk.get("coins", 0)) / 7.0
        v[8] = int(pk.get("cheese", 0)) / 4.0
        v[9] = float(int(eq.get("boots", 0)) > 0)
        v[10] = float(int(eq.get("armor", 0)) > 0)
        v[11] = int(em.get("dashCooldown", 0)) / 4.0
        v[12] = int(em.get("immunityTurns", 0)) / 5.0
        v[13] = 1.0 if (j < len(can_dash_flags) and can_dash_flags[j]) else 0.0
        v[14] = min(1.5, (abs(ex - mx) + abs(ey - my)) / 15.0)
        v[15] = 1.0 if self_mouse["id"] in (em.get("seenBy") or []) else 0.0
        enemy_mask[j] = True

    # Candidate tokens [24, CAND_DIM]
    cands_arr = np.zeros((MAX_CANDS, CAND_DIM), dtype=np.float32)
    cand_mask = np.zeros(MAX_CANDS, dtype=np.bool_)
    for k, c in enumerate(candidates[:MAX_CANDS]):
        v = cands_arr[k]
        v[0] = np.clip((c.x - mx) / norm_r, -2.0, 2.0)
        v[1] = np.clip((c.y - my) / norm_r, -2.0, 2.0)
        v[2] = min(1.5, (abs(c.x - mx) + abs(c.y - my)) / norm_r)
        v[3] = min(1.5, mem.exit_distance(c.x, c.y) / norm_r)
        k_idx = KIND_TO_IDX.get(c.kind, 0)
        v[4 + k_idx] = 1.0  # 4..12 (9 kinds)
        v[13] = min(1.0, c.amount / 5.0)
        v[14] = min(1.0, c.extra_val / 30.0)
        v[15] = 1.0 if (c.x, c.y) in mem.ball_danger_cells else 0.0
        v[16] = 1.0 if (c.x, c.y) in mem.traps else 0.0
        v[17] = 1.0
        cand_mask[k] = True

    # Action mask [43]
    action_mask = np.zeros(NUM_ACTIONS, dtype=np.bool_)
    action_mask[:MAX_CANDS] = cand_mask
    for j in range(min(MAX_ENEMIES, len(can_dash_flags))):
        if can_dash_flags[j]:
            action_mask[MAX_CANDS + j] = True
    action_mask[MAX_CANDS + MAX_ENEMIES : MAX_CANDS + MAX_ENEMIES + 4] = True  # turn
    hp = int(self_mouse.get("hp", 100))
    cheese = int(self_mouse.get("pocket", {}).get("cheese", 0))
    if hp < 100 and cheese >= 1:
        action_mask[MAX_CANDS + MAX_ENEMIES + 4] = True
    if hp < 100 and cheese >= 2:
        action_mask[MAX_CANDS + MAX_ENEMIES + 5] = True
    action_mask[NUM_ACTIONS - 1] = True  # wait/evade

    return {
        "ego": ego,
        "global": glob,
        "allies": allies_arr,
        "ally_mask": ally_mask,
        "enemies": enemies_arr,
        "enemy_mask": enemy_mask,
        "cands": cands_arr,
        "cand_mask": cand_mask,
        "action_mask": action_mask,
    }
