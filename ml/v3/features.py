"""Rich Squad Feature Extraction (Ego-Grid 14ch + 4-step Temporal History + Polar Coords + 4x Rotation) for ml/v3."""
from __future__ import annotations

import math
from typing import Dict, List, Tuple
import numpy as np

from agents.peek_convoy import PeekConvoyAgent
from ml.v3.action_space import (
    LOOT_KIND_IDX,
    MAX_ENEMIES,
    MAX_LOOT,
    MAX_MICE,
    NUM_MACROS,
    SquadContext,
)
from sim.constants import (
    BASE_CHEESE_CAP,
    BASE_COIN_CAP,
    BELT_BONUS,
    CELL_EXIT,
    CELL_FLOOR,
    CELL_WALL,
    LOSS_PENALTY_RATE,
    NAME_TO_DIR,
    RECALL_MAX_ALIVE,
    mouse_speed,
)

GRID_HALF = 10
GRID_SIZE = 2 * GRID_HALF + 1  # 21x21
EGO_C = 14
MOUSE_DIM = 40
ENEMY_DIM = 18
LOOT_DIM = 16


class MouseHistoryTracker:
    """Maintains compact 4-step temporal history per mouse for BC & RL."""

    def __init__(self) -> None:
        self.prev_state: Dict[str, Tuple[int, int, int]] = {}  # mid -> (x, y, hp)
        self.hist: Dict[str, List[Tuple[float, float, float]]] = {}  # mid -> [(dx, dy, dhp)]
        self.trap_rec: Dict[str, int] = {}
        self.wall_rec: Dict[str, int] = {}
        self.last_macro: Dict[str, int] = {}

    def reset(self) -> None:
        self.prev_state.clear()
        self.hist.clear()
        self.trap_rec.clear()
        self.wall_rec.clear()
        self.last_macro.clear()

    def update(self, obs: dict, chosen_macros: Dict[str, int] | None = None) -> None:
        mv_by_id = {mv.get("mouseId"): mv for mv in (obs.get("moves") or [])}
        if chosen_macros:
            self.last_macro.update(chosen_macros)
        for m in obs.get("mice") or []:
            mid = m["id"]
            mx, my = int(m["position"][0]), int(m["position"][1])
            hp = int(m.get("hp", 100))
            if mid in self.prev_state:
                px, py, php = self.prev_state[mid]
                dx = max(-7.0, min(7.0, float(mx - px))) / 7.0
                dy = max(-7.0, min(7.0, float(my - py))) / 7.0
                dhp = max(-100.0, min(100.0, float(hp - php))) / 100.0
                seq = self.hist.setdefault(mid, [])
                seq.append((dx, dy, dhp))
                if len(seq) > 4:
                    del seq[:-4]
            self.prev_state[mid] = (mx, my, hp)
            mv = mv_by_id.get(mid)
            if mv:
                rsn = mv.get("reason")
                if rsn in ("trap", "teleport"):
                    self.trap_rec[mid] = 5
                elif self.trap_rec.get(mid, 0) > 0:
                    self.trap_rec[mid] -= 1
                if rsn in ("wall", "spawn", "collision"):
                    self.wall_rec[mid] = 4
                elif self.wall_rec.get(mid, 0) > 0:
                    self.wall_rec[mid] -= 1


def _build_ego_grid_uint8(
    helper: PeekConvoyAgent,
    ctx: SquadContext,
    mx: int,
    my: int,
) -> np.ndarray:
    """Fast vectorized [14, 21, 21] uint8 (0..255) ego grid."""
    g = np.zeros((EGO_C, GRID_SIZE, GRID_SIZE), dtype=np.uint8)
    wg = helper._world_grid
    H, W = helper._H, helper._W
    if H == 0 or W == 0:
        g[2, :, :] = 255
        return g

    g[2, :, :] = 255  # default unknown
    lx0 = mx - GRID_HALF
    ly0 = my - GRID_HALF
    lx1 = lx0 + GRID_SIZE
    ly1 = ly0 + GRID_SIZE

    sx0, sx1 = max(0, lx0), min(W, lx1)
    sy0, sy1 = max(0, ly0), min(H, ly1)
    if sx0 < sx1 and sy0 < sy1:
        sub = wg[sy0:sy1, sx0:sx1]
        dx0, dy0 = sx0 - lx0, sy0 - ly0
        dx1, dy1 = dx0 + (sx1 - sx0), dy0 + (sy1 - sy0)
        g[0, dy0:dy1, dx0:dx1] = (sub == CELL_WALL).astype(np.uint8) * 255
        is_ex = (sub == CELL_EXIT)
        g[1, dy0:dy1, dx0:dx1] = ((sub == CELL_FLOOR) | is_ex).astype(np.uint8) * 255
        g[2, dy0:dy1, dx0:dx1] = (sub == 0).astype(np.uint8) * 255
        g[3, dy0:dy1, dx0:dx1] = is_ex.astype(np.uint8) * 255

    def _put(ch: int, wx: int, wy: int, val_u8: int = 255) -> None:
        gx = wx - mx + GRID_HALF
        gy = wy - my + GRID_HALF
        if 0 <= gx < GRID_SIZE and 0 <= gy < GRID_SIZE and val_u8 > g[ch, gy, gx]:
            g[ch, gy, gx] = val_u8

    mem = helper.mem
    turn = mem.turn_no
    for (x, y), amt in mem.coins.items():
        _put(4, x, y, min(255, int(amt * 85)))
    for (x, y), amt in mem.cheese.items():
        _put(5, x, y, min(255, int(amt * 127)))
    for (x, y) in mem.bags:
        _put(6, x, y, 255)
    for (x, y), (tk, af) in mem.traps.items():
        if turn >= af - 1:
            _put(7 if tk == "hatch" else 8, x, y, 255)
    for (x, y) in helper._ball_danger:
        _put(9, x, y, 255)
    for em in mem.enemies.values():
        _put(10, int(em["position"][0]), int(em["position"][1]), 255)
    for al in ctx.mice:
        _put(11, int(al["position"][0]), int(al["position"][1]), 255)
    for (x, y) in ctx.threat_cells:
        _put(12, x, y, 255)
    for m in ctx.mice:
        for age_i, (rx, ry) in enumerate(helper._recent_pos.get(m["id"], ())):
            _put(13, rx, ry, min(255, 60 + age_i * 12))
    return g


def extract_squad_features(
    helper: PeekConvoyAgent,
    ctx: SquadContext,
    hist: MouseHistoryTracker,
) -> Dict[str, np.ndarray]:
    """Build compact squad tensors ready for VRAM pinning or direct CUDA inference."""
    M = len(ctx.mice)
    ego = np.zeros((MAX_MICE, EGO_C, GRID_SIZE, GRID_SIZE), dtype=np.uint8)
    mice_f = np.zeros((MAX_MICE, MOUSE_DIM), dtype=np.float32)
    mouse_mask = np.zeros(MAX_MICE, dtype=np.bool_)

    enemies_f = np.zeros((MAX_MICE, MAX_ENEMIES, ENEMY_DIM), dtype=np.float32)
    enemy_mask = np.zeros((MAX_MICE, MAX_ENEMIES), dtype=np.bool_)

    loot_f = np.zeros((MAX_MICE, MAX_LOOT, LOOT_DIM), dtype=np.float32)
    loot_mask = np.zeros((MAX_MICE, MAX_LOOT), dtype=np.bool_)

    act_mask = np.zeros((MAX_MICE, NUM_MACROS), dtype=np.bool_)
    act_mask[:, NUM_MACROS - 1] = True  # safe default for padded slots

    mem = helper.mem
    norm_r = max(25.0, float(ctx.radius))
    turns_left_frac = max(0.0, float(mem.max_turns - mem.turn_no)) / max(1.0, float(mem.max_turns))
    loss_cost = mem.est_score * LOSS_PENALTY_RATE

    for i, m in enumerate(ctx.mice):
        mid = m["id"]
        mx, my = int(m["position"][0]), int(m["position"][1])
        mouse_mask[i] = True
        act_mask[i] = np.asarray(ctx.action_mask[i], dtype=np.bool_)
        ego[i] = _build_ego_grid_uint8(helper, ctx, mx, my)

        eq = m.get("equipment") or {}
        pk = m.get("pocket") or {}
        belt = int(eq.get("belt", 0))
        c_cap = BASE_COIN_CAP + (BELT_BONUS if belt > 0 else 0)
        ch_cap = BASE_CHEESE_CAP + (BELT_BONUS if belt > 0 else 0)
        fdir = NAME_TO_DIR.get(m.get("facing", "up"), 0)
        dx_c = float(mx - ctx.cx)
        dy_c = float(my - ctx.cy)
        r_me = math.hypot(dx_c, dy_c)
        ang = math.atan2(dy_c, dx_c)

        v = mice_f[i]
        v[0] = min(1.5, r_me / norm_r)
        v[1] = math.sin(ang)
        v[2] = math.cos(ang)
        v[3] = min(1.5, mem.exit_distance(mx, my) / norm_r)
        v[4] = int(m.get("hp", 100)) / 100.0
        v[5 + fdir] = 1.0  # 5..8
        v[9] = mouse_speed(m) / 7.0
        v[10] = int(pk.get("coins", 0)) / max(1.0, float(c_cap))
        v[11] = int(pk.get("cheese", 0)) / max(1.0, float(ch_cap))
        v[12] = float(int(eq.get("boots", 0)) > 0)
        v[13] = float(belt > 0)
        v[14] = float(int(eq.get("armor", 0)) > 0)
        v[15] = float(int(eq.get("cap", 0)) > 0)
        v[16] = int(m.get("dashCooldown", 0)) / 4.0
        v[17] = int(m.get("immunityTurns", 0)) / 5.0
        v[18] = turns_left_frac
        v[19] = min(3.0, mem.est_score / 500.0)
        v[20] = min(2.0, loss_cost / 20.0)
        v[21] = M / 10.0
        v[22] = helper._evac_this_wave / 5.0
        v[23] = 1.0 if ctx.known_exits else 0.0
        v[24] = 1.0 if (0 < M <= RECALL_MAX_ALIVE and ctx.recall_legal) else 0.0
        v[25] = 1.0 if (mx, my) in ctx.threat_cells else 0.0
        v[26] = 1.0 if (mx, my) in helper._ball_danger else 0.0

        # Temporal history (4 steps = 12 floats: 27..38, plus recent trap/wall/stuck = 39)
        h_seq = hist.hist.get(mid, [])
        for k_back in range(min(4, len(h_seq))):
            dx_h, dy_h, dhp_h = h_seq[-1 - k_back]
            v[27 + k_back * 3] = dx_h
            v[28 + k_back * 3] = dy_h
            v[29 + k_back * 3] = dhp_h
        v[39] = min(1.0, mem.mouse_stuck_turns.get(mid, 0) / 15.0 + 0.3 * float(hist.trap_rec.get(mid, 0) > 0))

        # Enemy tokens [6, 18] relative to mouse i
        for j, em in enumerate(ctx.enemies):
            ex, ey = int(em["position"][0]), int(em["position"][1])
            eeq = em.get("equipment") or {}
            epk = em.get("pocket") or {}
            efdir = NAME_TO_DIR.get(em.get("facing", "up"), 0)
            wk = em.get("walked") or []
            vx = max(-5.0, min(5.0, float(wk[-1][0] - wk[-2][0]))) / 5.0 if len(wk) >= 2 else 0.0
            vy = max(-5.0, min(5.0, float(wk[-1][1] - wk[-2][1]))) / 5.0 if len(wk) >= 2 else 0.0
            d_me = abs(ex - mx) + abs(ey - my)
            r_e = math.hypot(ex - ctx.cx, ey - ctx.cy)
            ev = enemies_f[i, j]
            ev[0] = np.clip((ex - mx) / 30.0, -2.0, 2.0)
            ev[1] = np.clip((ey - my) / 30.0, -2.0, 2.0)
            ev[2] = min(1.5, d_me / 30.0)
            ev[3] = int(em.get("hp", 100)) / 100.0
            ev[4 + efdir] = 1.0  # 4..7
            ev[8] = int(epk.get("coins", 0)) / 7.0
            ev[9] = float(int(eeq.get("armor", 0)) > 0)
            ev[10] = int(em.get("dashCooldown", 0)) / 4.0
            ev[11] = int(em.get("immunityTurns", 0)) / 5.0
            ev[12] = vx
            ev[13] = vy
            d_opt = ctx.dash_opts[i].get(j)
            ev[14] = 1.0 if d_opt is not None else 0.0
            ev[15] = (d_opt[2] / 50.0) if d_opt is not None else 0.0
            ev[16] = np.clip((d_me + (r_e - r_me)) / 30.0, -1.5, 2.0)
            ev[17] = 1.0 if (int(epk.get("coins", 0)) >= 4 or (r_e <= 95.0 and int(epk.get("coins", 0)) >= 2)) else 0.0
            enemy_mask[i, j] = True

        # Loot tokens [8, 16] relative to mouse i
        for l_i, lc in enumerate(ctx.loot_cands):
            lv = loot_f[i, l_i]
            d_ml = abs(lc.x - mx) + abs(lc.y - my)
            r_l = math.hypot(lc.x - ctx.cx, lc.y - ctx.cy)
            lv[0] = np.clip((lc.x - mx) / 45.0, -2.0, 2.0)
            lv[1] = np.clip((lc.y - my) / 45.0, -2.0, 2.0)
            lv[2] = min(1.5, d_ml / 45.0)
            lv[3] = np.clip((d_ml + (r_l - r_me)) / 45.0, -1.5, 2.0)
            lv[4 + LOOT_KIND_IDX.get(lc.kind, 0)] = 1.0  # 4..11
            lv[12] = min(1.0, lc.amount / 5.0)
            lv[13] = 1.0 if lc.visited else 0.0
            lv[14] = 1.0 if lc.in_ball else 0.0
            lv[15] = min(1.5, lc.roi / 20.0)
            loot_mask[i, l_i] = True

    return {
        "ego": ego,
        "mice": mice_f,
        "mouse_mask": mouse_mask,
        "enemies": enemies_f,
        "enemy_mask": enemy_mask,
        "loot": loot_f,
        "loot_mask": loot_mask,
        "action_mask": act_mask,
        "recall_legal": np.bool_(ctx.recall_legal),
    }


def _rot_dir_onehot_batch(oh: np.ndarray, k: int) -> np.ndarray:
    """Rotate 4-dir one-hot [..., 4] (up=0, right=1, down=2, left=3) clockwise by k*90 deg."""
    return np.roll(oh, shift=k, axis=-1)


def _rot_xy_cw(x: np.ndarray, y: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    if k == 1:  # 90 CW in screen coords (x->-y, y->x)
        return -y, x
    if k == 2:
        return -x, -y
    if k == 3:
        return y, -x
    return x, y


def rotate_squad_sample_90(sample: Dict[str, np.ndarray], k: int) -> Dict[str, np.ndarray]:
    """Exact 90-deg CW spatial symmetry augmentation of a full squad sample (k in 1..3)."""
    k = k % 4
    if k == 0:
        return {key: val.copy() for key, val in sample.items()}

    out = {key: val.copy() for key, val in sample.items()}
    # 1. Ego-grid [10, 14, 21, 21] -> k CW rotations = np.rot90(..., k=-k)
    out["ego"] = np.ascontiguousarray(np.rot90(out["ego"], k=-k, axes=(-2, -1)))

    # 2. Mouse features [10, 40]: sin/cos(ang), facing[5..8], history dx/dy
    mf = out["mice"]
    # Note: y is sin, x is cos -> rotate (cos, sin) as (x, y)
    ncos, nsin = _rot_xy_cw(mf[:, 2], mf[:, 1], k)
    mf[:, 2], mf[:, 1] = ncos, nsin
    mf[:, 5:9] = _rot_dir_onehot_batch(mf[:, 5:9], k)
    for kb in range(4):
        idx_x = 27 + kb * 3
        idx_y = 28 + kb * 3
        mf[:, idx_x], mf[:, idx_y] = _rot_xy_cw(mf[:, idx_x], mf[:, idx_y], k)

    # 3. Enemies [10, 6, 18]: dx, dy, facing[4..7], vx, vy[12..13]
    ef = out["enemies"]
    ef[:, :, 0], ef[:, :, 1] = _rot_xy_cw(ef[:, :, 0], ef[:, :, 1], k)
    ef[:, :, 4:8] = _rot_dir_onehot_batch(ef[:, :, 4:8], k)
    ef[:, :, 12], ef[:, :, 13] = _rot_xy_cw(ef[:, :, 12], ef[:, :, 13], k)

    # 4. Loot [10, 8, 16]: dx, dy
    lf = out["loot"]
    lf[:, :, 0], lf[:, :, 1] = _rot_xy_cw(lf[:, :, 0], lf[:, :, 1], k)
    return out
