"""100% GPU-native vectorized DatsEscape environment (PyTorch CUDA tensors, zero CPU roundtrips).

B arenas x T teams x K mice live entirely in VRAM. All phases of a turn are tensor ops:
  P1 standing-on-trap, P2 spawn-delay damage, P3 turn/heal, P4 dashes (+facing damage, armor,
  immunity, kill credit to max-damage team), P5 deaths -> bags (loot drop), P7 multi-substep
  movement with wall/foreign-spawn/occupancy/tie collisions + hatches/teleports, P8 pickup,
  evacuation (1 + 15/coin), expedition penalty ceil(S*0.005*L), respawn after 5 turns, replenish.

Action space per mouse (NUM_A = 31):
  0 wait | 1..4 turn up/right/down/left | 5 heal(1 cheese)
  6..29 move dir d (4) x k in STEP_KS (6) straight steps (truncated by walls/mice)
  30 dash forward (hits the first enemy in the facing line within equipment-adjusted range)

Observation per mouse: ego uint8 [C_OBS, 21, 21] + scalars float [F_SC] + action mask [NUM_A].
The exact same features are built from live WorldMemory in ml/gpu_policy_agent.py.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from sim.constants import BASE_SPEED, BOOTS_BONUS, CELL_EXIT, CELL_SPAWN, CELL_VOID, CELL_WALL, DASH_BASE_RANGE
from sim.maze_gen import generate_maze, random_maze_config

PAD = 10
WIN = 2 * PAD + 1
STEP_KS = (1, 2, 3, 4, BASE_SPEED, BASE_SPEED + BOOTS_BONUS)
A_WAIT, A_TURN0, A_HEAL, A_MOVE0 = 0, 1, 5, 6
A_DASH = A_MOVE0 + 4 * len(STEP_KS)  # 30
NUM_A = A_DASH + 1  # 31
C_OBS = 12
F_SC = 22
VIS_R = 10      # approx FOV radius for current-vision of enemies
EXPLORE_R = 9   # cells revealed around each mouse per turn
# per-channel scale to float
OBS_SCALE = (1.0, 1.0, 0.2, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 0.25, 0.01)
DIRS_PY = ((0, -1), (1, 0), (0, 1), (-1, 0))


@dataclass
class MazeBank:
    S: int
    wall: torch.Tensor      # [M,S,S] bool
    spawn: torch.Tensor     # [M,S,S] int16 (zone+1, 0 none)
    exitg: torch.Tensor     # [M,S,S] bool
    coins: torch.Tensor     # [M,S,S] int16
    cheese: torch.Tensor
    boots: torch.Tensor     # bool
    armor: torch.Tensor     # bool
    trap_kind: torch.Tensor  # [M,S,S] int8 (0 none, 1 hatch, 2 teleport)
    spawn_xy: torch.Tensor  # [M,Z,ZC,2] long (padded coords)
    nz: torch.Tensor        # [M] long
    center: torch.Tensor    # [M,2] float
    radius: torch.Tensor    # [M] float
    floor_cells: torch.Tensor  # [M, NF, 2] long random floor cells for replenish/teleport (padded)


def build_bank(M: int, seed: int, device, scale: str = "small", nf: int = 512) -> MazeBank:
    mazes = []
    for i in range(M):
        cfg = random_maze_config(random.Random(seed + i), scale=scale)
        mazes.append(generate_maze(cfg, seed=seed + i))
    S = max(max(m.width, m.height) for m in mazes) + 2 * PAD
    Z = max(len(m.spawn_zones) for m in mazes)
    ZC = max(len(z) for m in mazes for z in m.spawn_zones)
    wall = np.ones((M, S, S), bool)
    spawn = np.zeros((M, S, S), np.int16)
    exitg = np.zeros((M, S, S), bool)
    coins = np.zeros((M, S, S), np.int16)
    cheese = np.zeros((M, S, S), np.int16)
    boots = np.zeros((M, S, S), bool)
    armor = np.zeros((M, S, S), bool)
    tk = np.zeros((M, S, S), np.int8)
    sxy = np.zeros((M, Z, ZC, 2), np.int64)
    nz = np.zeros(M, np.int64)
    center = np.zeros((M, 2), np.float32)
    radius = np.zeros(M, np.float32)
    floor = np.zeros((M, nf, 2), np.int64)
    rng = np.random.default_rng(seed)
    for i, m in enumerate(mazes):
        g = m.grid
        h, w = g.shape
        sl = (i, slice(PAD, PAD + h), slice(PAD, PAD + w))
        wall[sl] = (g == CELL_WALL) | (g == CELL_VOID)
        spawn[sl] = np.where(m.spawn_id_grid >= 0, m.spawn_id_grid + 1, 0)
        exitg[sl] = g == CELL_EXIT
        for (x, y), a in m.coins.items():
            coins[i, y + PAD, x + PAD] = a
        for (x, y), a in m.cheese.items():
            cheese[i, y + PAD, x + PAD] = a
        for (x, y) in m.boots:
            boots[i, y + PAD, x + PAD] = True
        for (x, y) in m.armors | m.caps | m.belts:
            armor[i, y + PAD, x + PAD] = True
        for (x, y) in m.hatches:
            tk[i, y + PAD, x + PAD] = 1
        for (x, y) in m.teleports:
            tk[i, y + PAD, x + PAD] = 2
        for zi, z in enumerate(m.spawn_zones):
            for ci in range(ZC):
                x, y = z[ci % len(z)]
                sxy[i, zi, ci] = (x + PAD, y + PAD)
        nz[i] = len(m.spawn_zones)
        center[i] = (m.cx + PAD, m.cy + PAD)
        radius[i] = m.radius
        fy, fx = np.nonzero((g != CELL_WALL) & (g != CELL_VOID) & (g != CELL_SPAWN) & (g != CELL_EXIT))
        sel = rng.integers(0, len(fy), nf)
        floor[i, :, 0] = fx[sel] + PAD
        floor[i, :, 1] = fy[sel] + PAD
    t = lambda a: torch.from_numpy(a).to(device)
    return MazeBank(S, t(wall), t(spawn), t(exitg), t(coins), t(cheese), t(boots), t(armor), t(tk),
                    t(sxy), t(nz), t(center), t(radius), t(floor))


class GpuDatsEnv:
    def __init__(self, bank: MazeBank, B: int, T: int = 6, K: int = 5, max_turns: int = 300,
                 device="cuda", seed: int = 0):
        self.bank, self.B, self.T, self.K = bank, B, T, K
        self.TK = T * K
        self.S = bank.S
        self.max_turns = max_turns
        self.dev = torch.device(device)
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(seed)
        d = self.dev
        self.dirs = torch.tensor(DIRS_PY, device=d, dtype=torch.long)  # [4,2]
        self.opp = torch.tensor([2, 3, 0, 1], device=d)
        self.ks = torch.tensor(STEP_KS, device=d, dtype=torch.long)
        self.tid = torch.arange(T, device=d).repeat_interleave(K)  # [TK]
        oy, ox = torch.meshgrid(torch.arange(-PAD, PAD + 1, device=d), torch.arange(-PAD, PAD + 1, device=d), indexing="ij")
        self.off = (oy * self.S + ox).reshape(-1)  # [441]
        self.barange = torch.arange(B, device=d)
        self.obs_scale = torch.tensor(OBS_SCALE, device=d).view(1, -1, 1, 1)
        self.reset()

    # ------------------------------------------------------------------ helpers
    def _fl(self, xy):  # [...,2] -> flat index
        return xy[..., 1] * self.S + xy[..., 0]

    def _g(self, grid_flat, idx):  # grid_flat [B,S*S], idx [B,N]
        return torch.gather(grid_flat, 1, idx)

    def _randint(self, hi, shape):
        return torch.randint(0, hi, shape, device=self.dev, generator=self.gen)

    # ------------------------------------------------------------------ reset / spawn
    def reset(self):
        B, T, K, S, d = self.B, self.T, self.K, self.S, self.dev
        bk = self.bank
        M = bk.wall.shape[0]
        self.mi = self._randint(M, (B,))
        mi = self.mi
        self.wall = bk.wall[mi].view(B, -1).clone()
        self.spawn = bk.spawn[mi].view(B, -1).long()
        self.exitg = bk.exitg[mi].view(B, -1).clone()
        self.coins_g = bk.coins[mi].view(B, -1).long()
        self.cheese_g = bk.cheese[mi].view(B, -1).long()
        self.boots_g = bk.boots[mi].view(B, -1).clone()
        self.armor_g = bk.armor[mi].view(B, -1).clone()
        self.trap_kind = bk.trap_kind[mi].view(B, -1).long()
        self.trap_from = torch.zeros(B, S * S, device=d, dtype=torch.long)
        self.trap_rev = torch.zeros(B, S * S, device=d, dtype=torch.bool)
        self.center = bk.center[mi]   # [B,2]
        self.radius = bk.radius[mi]   # [B]
        nz = bk.nz[mi]
        Z = bk.spawn_xy.shape[1]
        r = torch.rand(B, Z, device=d, generator=self.gen)
        r = torch.where(torch.arange(Z, device=d)[None] < nz[:, None], r, r + 10.0)
        self.zone = r.argsort(dim=1)[:, :T]  # [B,T]
        self.spawn_cells = bk.spawn_xy[mi[:, None], self.zone][:, :, :K]  # [B,T,K,2]
        TK = self.TK
        self.pos = torch.zeros(B, TK, 2, device=d, dtype=torch.long)
        self.f = torch.zeros(B, TK, device=d, dtype=torch.long)
        self.hp = torch.zeros(B, TK, device=d, dtype=torch.long)
        self.coins = torch.zeros_like(self.hp)
        self.cheese = torch.zeros_like(self.hp)
        self.boots = torch.zeros(B, TK, device=d, dtype=torch.bool)
        self.armor = torch.zeros_like(self.boots)
        self.cd = torch.zeros_like(self.hp)
        self.imm = torch.zeros_like(self.hp)
        self.alive = torch.zeros_like(self.boots)
        self.score = torch.zeros(B, T, device=d)
        self.kills = torch.zeros(B, T, device=d)
        self.deaths = torch.zeros(B, T, device=d)
        self.evac_mice = torch.zeros(B, T, device=d)
        self.evac_coins = torch.zeros(B, T, device=d)
        self.losses = torch.zeros(B, T, device=d, dtype=torch.long)
        self.wait = torch.full((B, T), -1, device=d, dtype=torch.long)
        self.exp_turn = torch.zeros(B, T, device=d, dtype=torch.long)
        self.explored = torch.zeros(B, T, S * S, device=d, dtype=torch.bool)
        self.vis = torch.zeros_like(self.explored)
        self.turn = 0
        self._spawn(torch.ones(B, T, device=d, dtype=torch.bool))
        self._update_vision()
        self.phi = self._potential()

    def _spawn(self, mask_bt):
        B, T, K = self.B, self.T, self.K
        m = mask_bt[:, :, None].expand(B, T, K).reshape(B, self.TK)
        cells = self.spawn_cells.reshape(B, self.TK, 2)
        self.pos = torch.where(m[..., None], cells, self.pos)
        self.f = torch.where(m, self._randint(4, (B, self.TK)), self.f)
        self.hp = torch.where(m, torch.full_like(self.hp, 100), self.hp)
        z = torch.zeros_like(self.hp)
        for name in ("coins", "cheese", "cd", "imm"):
            setattr(self, name, torch.where(m, z, getattr(self, name)))
        self.boots = self.boots & ~m
        self.armor = self.armor & ~m
        self.alive = self.alive | m
        self.exp_turn = torch.where(mask_bt, torch.full_like(self.exp_turn, self.turn), self.exp_turn)
        self.wait = torch.where(mask_bt, torch.full_like(self.wait, -1), self.wait)
        self.losses = torch.where(mask_bt, torch.zeros_like(self.losses), self.losses)

    def _kill(self, mask):
        """mask [B,TK] -> mark dead, drop loot (bag) on cell, count expedition loss."""
        fp = self._fl(self.pos)
        mi = mask.long()
        self.coins_g.scatter_add_(1, fp, self.coins * mi)
        self.cheese_g.scatter_add_(1, fp, self.cheese * mi)
        self.boots_g.scatter_(1, fp, self._g(self.boots_g, fp) | (self.boots & mask))
        self.armor_g.scatter_(1, fp, self._g(self.armor_g, fp) | (self.armor & mask))
        self.alive = self.alive & ~mask
        self.hp = torch.where(mask, torch.zeros_like(self.hp), self.hp)
        z = torch.zeros_like(self.hp)
        self.coins = torch.where(mask, z, self.coins)
        self.cheese = torch.where(mask, z, self.cheese)
        self.boots = self.boots & ~mask
        self.armor = self.armor & ~mask
        per_t = mask.view(self.B, self.T, self.K).sum(-1)
        self.losses += per_t
        self.deaths += per_t.float()

    def _foreign_spawn(self, flat_idx):
        """True where cell is a spawn of a different zone than the mouse's team."""
        sp = self._g(self.spawn, flat_idx)
        myz = (self.zone + 1)[:, self.tid]  # [B,TK]
        return (sp > 0) & (sp != myz)

    def _blocked(self, flat_idx):
        return self._g(self.wall, flat_idx) | self._foreign_spawn(flat_idx)

    def _occ(self, value, mask):
        occ = torch.zeros(self.B, self.S * self.S, device=self.dev, dtype=torch.long)
        fp = self._fl(self.pos)
        occ.scatter_add_(1, fp, torch.where(mask, value, torch.zeros_like(value)))
        return occ

    def _dash_scan(self):
        """Return the first mouse in the facing line and the tile preceding the target."""
        B, TK = self.B, self.TK
        slot_p1 = torch.arange(1, TK + 1, device=self.dev).expand(B, TK)
        occ = self._occ(slot_p1, self.alive)
        dv = self.dirs[self.f]  # [B,TK,2]
        hit = torch.full((B, TK), -1, device=self.dev, dtype=torch.long)
        land = self.pos.clone()
        stop = torch.zeros(B, TK, device=self.dev, dtype=torch.bool)
        reach = DASH_BASE_RANGE + self.boots.long() * BOOTS_BONUS + 1
        for k in range(1, DASH_BASE_RANGE + BOOTS_BONUS + 2):
            c = self.pos + k * dv
            cf = self._fl(c.clamp(0, self.S - 1))
            w = self._blocked(cf)
            o = self._g(occ, cf)
            nh = ~stop & ~w & (o > 0) & (k <= reach)
            hit = torch.where(nh, o - 1, hit)
            land = torch.where(nh[..., None], self.pos + (k - 1) * dv, land)
            stop = stop | w | (o > 0)
        hit_c = hit.clamp(min=0)
        enemy = (hit >= 0) & (self.tid[hit_c] != self.tid[None])
        return hit, land, enemy

    def _potential(self):
        """Shaping potential: carried coins are worth more the closer the mouse is to the center exit."""
        d = (self.pos.float() - self.center[:, None]).norm(dim=-1) / self.radius[:, None]
        closeness = (1.0 - d).clamp(0, 1)
        return (self.coins.float() * (0.6 + 2.4 * closeness) + 0.25 * self.cheese.float()) * self.alive.float()

    def _update_vision(self):
        B, T, S = self.B, self.T, self.S
        occ = torch.zeros(B, T, S * S, device=self.dev)
        fp = self._fl(self.pos).view(B, T, self.K)
        occ.scatter_(2, fp, self.alive.view(B, T, self.K).float())
        occ = occ.view(B * T, 1, S, S)
        vis = F.max_pool2d(occ, 2 * VIS_R + 1, stride=1, padding=VIS_R) > 0
        exp = F.max_pool2d(occ, 2 * EXPLORE_R + 1, stride=1, padding=EXPLORE_R) > 0
        self.vis = vis.view(B, T, S * S)
        self.explored |= exp.view(B, T, S * S)

    # ------------------------------------------------------------------ step
    def step(self, act: torch.Tensor):
        """act [B,TK] long. Returns per-mouse reward [B,TK], done (python bool), info dict of tensors."""
        B, T, K, TK, S, d = self.B, self.T, self.K, self.TK, self.S, self.dev
        t = self.turn
        tid = self.tid
        rew = torch.zeros(B, TK, device=d)
        score0 = self.score.clone()
        act = torch.where(self.alive, act, torch.zeros_like(act))
        fp0 = self._fl(self.pos)
        in_spawn0 = self._g(self.spawn, fp0) > 0

        # P1: standing on active trap (re-armed under a mouse)
        self._apply_traps(self.alive & (act < A_MOVE0) | self.alive & (act == A_DASH), t, standing=True)

        # P2: spawn-delay damage
        age = t - self.exp_turn[:, tid]
        on_sp = self._g(self.spawn, self._fl(self.pos)) > 0
        dmg_sp = self.alive & on_sp & (age >= 10)
        self.hp = self.hp - 10 * dmg_sp.long()

        # P3: turn / heal
        is_turn = self.alive & (act >= A_TURN0) & (act < A_HEAL)
        self.f = torch.where(is_turn, act - A_TURN0, self.f)
        is_heal = self.alive & (act == A_HEAL) & (self.cheese > 0) & (self.hp < 100)
        self.cheese = self.cheese - is_heal.long()
        self.hp = torch.where(is_heal, (self.hp + 50).clamp(max=100), self.hp)

        # P4: dashes
        is_dash = self.alive & (act == A_DASH) & (self.cd == 0)
        hit, land, enemy = self._dash_scan()
        ok = is_dash & enemy
        self.cd = torch.where(is_dash, torch.full_like(self.cd, 4), self.cd)
        self.pos = torch.where(ok[..., None], land, self.pos)
        self.imm = torch.where(ok, torch.zeros_like(self.imm), self.imm)
        hit_c = hit.clamp(min=0)
        tf = torch.gather(self.f, 1, hit_c)
        raw = torch.where(self.f == tf, 50, torch.where(self.f == self.opp[tf], 20, 30))
        timm = torch.gather(self.imm, 1, hit_c) > 0
        eff = ok & ~timm
        dmg = torch.where(eff, raw, torch.zeros_like(raw))
        dmg_sum = torch.zeros(B, TK, device=d, dtype=torch.long).scatter_add_(1, hit_c, dmg)
        dmg_max = torch.zeros(B, TK, device=d, dtype=torch.long).scatter_reduce_(1, hit_c, dmg, reduce="amax")
        hit_any = torch.zeros(B, TK, device=d, dtype=torch.long).scatter_add_(1, hit_c, eff.long()) > 0
        absorbed = self.armor & hit_any
        dmg_tot = dmg_sum - torch.where(absorbed, dmg_max, torch.zeros_like(dmg_max))
        self.armor = self.armor & ~hit_any
        # per target per attacking team damage -> kill credit
        team_idx = hit_c * T + tid[None].expand(B, TK)
        dbt = torch.zeros(B, TK * T, device=d).scatter_add_(1, team_idx, dmg.float()).view(B, TK, T)
        cbt = torch.zeros(B, TK * T, device=d).scatter_add_(1, team_idx, eff.float()).view(B, TK, T)
        self.hp = self.hp - dmg_tot
        rew += 0.004 * dmg_tot.float() * -1.0  # victim hp loss
        rew += 0.004 * torch.where(eff, raw, 0).float()  # attacker damage dealt
        died = self.alive & (self.hp <= 0)
        mx = dbt.max(-1).values
        nmax = (dbt == mx[..., None]).sum(-1)
        winner = dbt.argmax(-1)
        credited = died & (mx > 0) & (nmax == 1)
        kill_bt = torch.zeros(B, T, device=d).scatter_add_(1, winner, credited.float())
        self.score += kill_bt
        self.kills += kill_bt
        # reward attackers of the winning team
        my_hit_died = torch.gather(credited, 1, hit_c) & eff
        win_of_tgt = torch.gather(winner, 1, hit_c)
        cnt_of_tgt = torch.gather(cbt.view(B, TK * T), 1, hit_c * T + win_of_tgt)
        rew += torch.where(my_hit_died & (win_of_tgt == tid[None]), 1.0 / cnt_of_tgt.clamp(min=1), 0.0)
        # P5: deaths
        rew -= 0.5 * died.float()
        self._kill(died)

        # P7: movement
        is_move = self.alive & (act >= A_MOVE0) & (act < A_DASH)
        mi_ = (act - A_MOVE0).clamp(min=0)
        mdir = mi_ // len(STEP_KS)
        mk = self.ks[mi_ % len(STEP_KS)]
        mk = torch.where(self.boots, mk, mk.clamp(max=BASE_SPEED))
        steps = torch.where(is_move, mk, torch.zeros_like(mk))
        self.f = torch.where(is_move, mdir, self.f)
        dv = self.dirs[mdir]
        ones = torch.ones_like(self.hp)
        for _ in range(max(STEP_KS)):
            mv = (steps > 0) & self.alive
            nxt = self.pos + dv
            nf = self._fl(nxt)
            blk = self._blocked(nf)
            occ_static = self._occ(ones, self.alive & ~mv)
            blk = blk | (self._g(occ_static, nf) > 0)
            prop = mv & ~blk
            cnt = torch.zeros(B, S * S, device=d, dtype=torch.long).scatter_add_(1, nf, prop.long())
            blk = blk | (self._g(cnt, nf) > 1)
            go = mv & ~blk
            self.pos = torch.where(go[..., None], nxt, self.pos)
            steps = torch.where(go, steps - 1, torch.zeros_like(steps))
            trig = self._apply_traps(go, t, standing=False)
            steps = torch.where(trig, torch.zeros_like(steps), steps)
        died2 = self.alive & (self.hp <= 0)
        rew -= 0.5 * died2.float()
        self._kill(died2)

        # spawn exit immunity
        fp = self._fl(self.pos)
        left_spawn = self.alive & in_spawn0 & (self._g(self.spawn, fp) == 0)
        self.imm = torch.where(left_spawn, torch.full_like(self.imm, 5), self.imm)

        # P8: pickup
        a = self.alive
        c_here = self._g(self.coins_g, fp)
        take = torch.where(a, torch.minimum(c_here, (5 - self.coins).clamp(min=0)), torch.zeros_like(c_here))
        self.coins += take
        self.coins_g.scatter_add_(1, fp, -take)
        ch_here = self._g(self.cheese_g, fp)
        take_c = torch.where(a, torch.minimum(ch_here, (2 - self.cheese).clamp(min=0)), torch.zeros_like(ch_here))
        self.cheese += take_c
        self.cheese_g.scatter_add_(1, fp, -take_c)
        b_here = self._g(self.boots_g, fp) & a & ~self.boots
        self.boots |= b_here
        self.boots_g.scatter_(1, fp, self._g(self.boots_g, fp) & ~b_here)
        ar_here = self._g(self.armor_g, fp) & a & ~self.armor
        self.armor |= ar_here
        self.armor_g.scatter_(1, fp, self._g(self.armor_g, fp) & ~ar_here)
        rew += 0.1 * (b_here.float() + ar_here.float())

        # evacuation
        ev = a & self._g(self.exitg, fp)
        pts = (1 + 15 * self.coins).float() * ev.float()
        ev_bt = pts.view(B, T, K).sum(-1)
        self.score += ev_bt
        self.evac_mice += ev.view(B, T, K).sum(-1).float()
        self.evac_coins += (self.coins * ev.long()).view(B, T, K).sum(-1).float()
        rew += pts
        self.alive = self.alive & ~ev
        z = torch.zeros_like(self.coins)
        self.coins = torch.where(ev, z, self.coins)
        self.cheese = torch.where(ev, z, self.cheese)
        self.boots &= ~ev
        self.armor &= ~ev

        # timers
        self.cd = (self.cd - 1).clamp(min=0)
        self.imm = (self.imm - 1).clamp(min=0)
        self.turn += 1
        last = self.turn >= self.max_turns

        # expedition end -> penalty + respawn timer
        team_alive = self.alive.view(B, T, K).any(-1)
        ended = ~team_alive & (self.wait < 0)
        pen = torch.where(ended & (self.losses > 0) & (self.score > 0),
                          torch.ceil(self.score * 0.005 * self.losses.float()), torch.zeros_like(self.score))
        self.score -= pen
        rew -= (pen / K)[:, tid]
        self.losses = torch.where(ended, torch.zeros_like(self.losses), self.losses)
        self.wait = torch.where(ended, torch.full_like(self.wait, self.turn + 5), self.wait)
        if not last:
            resp = ~team_alive & (self.wait >= 0) & (self.wait <= self.turn)
            self._spawn(resp)
            if self.turn % 30 == 0:
                self._replenish()

        # shaping (potential-based) + small team-shared score term
        phi_new = self._potential()
        rew += 0.99 * phi_new - self.phi
        self.phi = phi_new
        team_delta = (self.score - score0)
        rew += 0.2 * team_delta[:, tid] / K
        self._update_vision()
        return rew, last

    def _apply_traps(self, mask, t, standing: bool):
        fp = self._fl(self.pos)
        kind = self._g(self.trap_kind, fp)
        frm = self._g(self.trap_from, fp)
        trig = mask & (kind > 0) & (t >= frm)
        if standing:
            # standing mice only trigger traps that re-armed this exact turn
            trig = trig & (frm == t) & (frm > 0)
        hatch = trig & (kind == 1)
        self.hp = self.hp - 50 * hatch.long()
        tele = trig & (kind == 2)
        # teleport to random floor cell within radius ~10 (sample from bank floor cells nearest)
        B, TK = self.B, self.TK
        tries = 8
        offs = torch.randint(-10, 11, (B, TK, tries, 2), device=self.dev, generator=self.gen)
        cand = self.pos[:, :, None] + offs
        cand = cand.clamp(PAD, self.S - PAD - 1)
        cf = self._fl(cand).view(B, -1)
        okc = ~self._g(self.wall, cf) & (self._g(self.spawn, cf) == 0)
        okc = okc.view(B, TK, tries)
        first = okc.float().argmax(-1)
        anyok = okc.any(-1)
        chosen = torch.gather(cand, 2, first[..., None, None].expand(B, TK, 1, 2)).squeeze(2)
        self.pos = torch.where((tele & anyok)[..., None], chosen, self.pos)
        # disarm triggered traps for 6 turns, reveal them
        val = torch.where(trig, torch.full_like(frm, t + 6), frm)
        self.trap_from.scatter_(1, fp, val)
        self.trap_rev.scatter_(1, fp, self._g(self.trap_rev, fp) | trig)
        return trig

    def _replenish(self):
        B = self.B
        nf = self.bank.floor_cells.shape[1]
        n = 12
        idx = self._randint(nf, (B, n))
        cells = torch.gather(self.bank.floor_cells[self.mi], 1, idx[..., None].expand(B, n, 2))
        cf = self._fl(cells)
        self.coins_g.scatter_add_(1, cf, torch.ones_like(cf))
        self.coins_g.clamp_(max=5)

    # ------------------------------------------------------------------ observations
    def observe(self):
        """Returns ego uint8 [B,TK,C,21,21], scalars float [B,TK,F_SC], mask bool [B,TK,NUM_A]."""
        B, T, K, TK, S, d = self.B, self.T, self.K, self.TK, self.S, self.dev
        fp = self._fl(self.pos)  # [B,TK]
        idx = (fp[..., None] + self.off).clamp(0, S * S - 1)  # [B,TK,441]
        tp1 = (self.tid[None] + 1).expand(B, TK)
        occ_t = self._occ(tp1, self.alive)
        occ_f = self._occ(self.f + 1, self.alive)
        occ_h = self._occ(self.hp, self.alive)
        trap_act = self.trap_rev & (self.trap_kind > 0) & (self.trap_from <= self.turn)
        E = torch.stack([
            self.wall.long(), self.coins_g.clamp(max=5), self.cheese_g.clamp(max=2),
            self.boots_g.long() + 2 * self.armor_g.long(), trap_act.long(), self.exitg.long(),
            self.spawn, occ_t, occ_f, occ_h,
        ], dim=1)  # [B,10,S*S]
        Ce = E.shape[1]
        g = torch.gather(E, 2, idx.view(B, 1, -1).expand(B, Ce, -1)).view(B, Ce, TK, WIN, WIN)
        g = g.permute(0, 2, 1, 3, 4)  # [B,TK,Ce,21,21]
        idx_t = idx.view(B, T, K * WIN * WIN)
        exp = torch.gather(self.explored, 2, idx_t).view(B, TK, WIN, WIN)
        vis = torch.gather(self.vis, 2, idx_t).view(B, TK, WIN, WIN)
        myt = tp1[..., None, None]
        myz = (self.zone + 1)[:, self.tid][..., None, None]
        wall, coins, cheese, equip, trap, exitc, sp, ot, of, oh = g.unbind(2)
        ally = (ot == myt)
        enem = (ot > 0) & (ot != myt) & vis
        out = torch.stack([
            wall.bool() & exp,
            ~exp,
            coins * exp, cheese * exp, equip * exp, trap.bool() & exp, exitc.bool() & exp,
            (sp > 0) & (sp != myz) & exp,
            ally, enem,
            torch.where(enem, of, 0),
            torch.where(ally | enem, oh, 0),
        ], dim=2).to(torch.uint8)

        # scalars
        rel = (self.pos.float() - self.center[:, None]) / self.radius[:, None, None]
        dist = rel.norm(dim=-1)
        team_alive = self.alive.view(B, T, K).float().mean(-1)[:, self.tid]
        age = (self.turn - self.exp_turn[:, self.tid]).float()
        on_sp = (self._g(self.spawn, fp) > 0).float()
        fo = F.one_hot(self.f, 4).float()
        sc = torch.cat([
            self.hp.float()[..., None] / 100, self.coins.float()[..., None] / 5, self.cheese.float()[..., None] / 2,
            self.boots.float()[..., None], self.armor.float()[..., None], self.cd.float()[..., None] / 4,
            self.imm.float()[..., None] / 5, fo, rel, dist[..., None],
            torch.full((B, TK, 1), self.turn / self.max_turns, device=d),
            team_alive[..., None], on_sp[..., None], (age / 20).clamp(max=1)[..., None],
            (self.score[:, self.tid] / 50).clamp(max=3)[..., None],
            self.alive.float()[..., None],
            (self.losses[:, self.tid].float() / 5)[..., None],
        ], dim=-1)

        # action mask
        mask = torch.zeros(B, TK, NUM_A, device=d, dtype=torch.bool)
        mask[..., A_WAIT] = True
        mask[..., A_TURN0:A_HEAL] = self.alive[..., None]
        mask[..., A_HEAL] = self.alive & (self.cheese > 0) & (self.hp < 100)
        occ_any = self._occ(torch.ones_like(self.hp), self.alive)
        for dd in range(4):
            run = torch.zeros(B, TK, device=d, dtype=torch.long)
            open_ = torch.ones(B, TK, device=d, dtype=torch.bool)
            dvec = self.dirs[dd]
            for k in range(1, max(STEP_KS) + 1):
                cf = self._fl(self.pos + k * dvec)
                free = ~self._blocked(cf) & (self._g(occ_any, cf) == 0)
                open_ = open_ & free
                run += open_.long()
            for ki, kk in enumerate(STEP_KS):
                ok = self.alive & (run >= kk)
                if kk > BASE_SPEED:
                    ok = ok & self.boots
                mask[..., A_MOVE0 + dd * len(STEP_KS) + ki] = ok
        hit, land, enemy = self._dash_scan()
        hit_c = hit.clamp(min=0)
        tgt_imm = torch.gather(self.imm, 1, hit_c) > 0
        mask[..., A_DASH] = self.alive & (self.cd == 0) & enemy & ~tgt_imm
        return out, sc, mask

    # ------------------------------------------------------------------ vis helpers
    def frame(self, b: int = 0, focus_team: int = 0) -> dict:
        P = PAD
        pos = self.pos[b].tolist()
        al = self.alive[b].tolist()
        f = self.f[b].tolist(); hp = self.hp[b].tolist(); co = self.coins[b].tolist(); ch = self.cheese[b].tolist()
        mice = []
        for i in range(self.TK):
            if al[i]:
                mice.append({"id": f"m{i}", "team": f"team{i // self.K}", "x": pos[i][0] - P, "y": pos[i][1] - P,
                             "f": f[i], "hp": hp[i], "coins": co[i], "cheese": ch[i], "boots": 0, "belt": 0,
                             "armor": 0, "cap": 0, "cd": 0, "imm": 0})
        S = self.S
        cg = self.coins_g[b].view(S, S)
        ys, xs = torch.nonzero(cg > 0, as_tuple=True)
        coins = [[int(x) - P, int(y) - P, int(cg[y, x])] for y, x in zip(ys.tolist(), xs.tolist())][:400]
        teams = [{"id": f"team{t}", "score": float(self.score[b, t]), "kills": float(self.kills[b, t]),
                  "losses": float(self.deaths[b, t]), "exp_losses": int(self.losses[b, t]), "expeditions": 0,
                  "alive": int(self.alive[b].view(self.T, self.K)[t].sum())} for t in range(self.T)]
        return {"turn": self.turn, "maxTurns": self.max_turns, "roundId": "gpu-env", "focusTeam": f"team{focus_team}",
                "teams": teams, "mice": mice, "coins": coins, "cheese": [], "boots": [], "belts": [], "armors": [],
                "caps": [], "bags": [], "balls": [], "traps": []}

    def static_map(self, b: int = 0) -> dict:
        S, P = self.S, PAD
        w = self.wall[b].view(S, S)
        e = self.exitg[b].view(S, S)
        sp = self.spawn[b].view(S, S) > 0
        g = torch.full((S, S), 2, dtype=torch.long, device=self.dev)
        g[w] = 1
        g[sp] = 3
        g[e] = 4
        g = g[P:S - P, P:S - P]
        c = (self.center[b] - P).tolist()
        return {"width": S - 2 * P, "height": S - 2 * P, "cx": int(c[0]), "cy": int(c[1]),
                "radius": int(self.radius[b]), "grid": g.tolist()}
