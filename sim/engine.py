"""Exact 8-phase DatsEscape game engine with OpenAPI-compatible observations & commands."""
from __future__ import annotations
import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np

from sim.constants import (
    BALL_DMG_PCT,
    BALL_SPEED,
    BASE_CHEESE_CAP,
    BASE_COIN_CAP,
    BASE_SPEED,
    BELT_BONUS,
    BOOTS_BONUS,
    CELL_EXIT,
    CELL_FLOOR,
    CELL_SPAWN,
    CELL_VOID,
    CELL_WALL,
    CHEESE_HEAL_HP,
    base_dash_for_speed,
    DASH_BOOST_BONUS,
    DASH_BOOST_COST,
    DASH_COOLDOWN,
    DIR_NAMES,
    DIR_UP,
    DIR_VEC,
    DMG_BACK,
    DMG_FRONT,
    DMG_SIDE,
    HATCH_DMG_PCT,
    LOSS_PENALTY_RATE,
    MAX_HP,
    NAME_TO_DIR,
    OPPOSITE_DIR,
    RECALL_MAX_ALIVE,
    RESPAWN_WAIT_TURNS,
    SCORE_EVAC_COIN,
    SCORE_EVAC_MOUSE,
    SCORE_KILL,
    SPAWN_DELAY_DMG_PCT,
    SPAWN_FREE_TURNS,
    SPAWN_IMMUNITY_TURNS,
    SQUAD_SIZE,
    TELEPORT_RADIUS,
    trap_rearm_turns,
)
from sim.fov import check_los, compute_mouse_fov
from sim.maze_gen import GeneratedMaze, MazeConfig, generate_maze


@dataclass
class MouseState:
    id: str
    team_id: str
    x: int
    y: int
    facing: int = DIR_UP
    hp: int = MAX_HP
    coins: int = 0
    cheese: int = 0
    boots: int = 0
    belt: int = 0
    armor: int = 0
    cap: int = 0
    dash_cooldown: int = 0
    immunity_turns: int = 0
    in_spawn: bool = True
    alive: bool = True
    evacuated: bool = False
    recalled: bool = False
    last_positions: List[Tuple[int, int]] = field(default_factory=list)
    base_speed: int = BASE_SPEED

    @property
    def speed(self) -> int:
        return self.base_speed + (BOOTS_BONUS if self.boots > 0 else 0)

    @property
    def coin_cap(self) -> int:
        return BASE_COIN_CAP + (BELT_BONUS if self.belt > 0 else 0)

    @property
    def cheese_cap(self) -> int:
        return BASE_CHEESE_CAP + (BELT_BONUS if self.belt > 0 else 0)

    @property
    def dash_range(self) -> int:
        return base_dash_for_speed(self.base_speed) + (BOOTS_BONUS if self.boots > 0 else 0)

    def to_dto(self) -> dict:
        return {
            "id": self.id,
            "position": [self.x, self.y],
            "facing": DIR_NAMES[self.facing],
            "hp": self.hp,
            "speed": self.speed,
            "dashCooldown": self.dash_cooldown,
            "immunityTurns": self.immunity_turns,
            "pocket": {"coins": self.coins, "cheese": self.cheese},
            "equipment": {
                "boots": self.boots,
                "belt": self.belt,
                "armor": self.armor,
                "cap": self.cap,
            },
        }


@dataclass
class LootBag:
    x: int
    y: int
    coins: int = 0
    cheese: int = 0
    boots: int = 0
    belt: int = 0
    armor: int = 0
    cap: int = 0

    def empty(self) -> bool:
        return (self.coins + self.cheese + self.boots + self.belt + self.armor + self.cap) == 0

    def to_dto(self, hide_contents: bool = False) -> dict:
        if hide_contents:
            return {
                "position": [self.x, self.y],
                "coins": 0,
                "cheese": 0,
                "boots": 0,
                "belt": 0,
                "armor": 0,
                "cap": 0,
            }
        return {
            "position": [self.x, self.y],
            "coins": self.coins,
            "cheese": self.cheese,
            "boots": self.boots,
            "belt": self.belt,
            "armor": self.armor,
            "cap": self.cap,
        }


@dataclass
class StationaryTrap:
    x: int
    y: int
    kind: str  # "hatch" | "teleport"
    active_from_turn: int = 0


@dataclass
class RollingBall:
    x: int
    y: int
    facing: int
    active_from_turn: int = 0


@dataclass
class TeamState:
    team_id: str
    score: int = 0
    kills: int = 0
    total_losses: int = 0
    total_steps: int = 0
    expeditions: int = 0
    expedition_losses: int = 0
    expedition_start_turn: int = 0
    respawn_ready_turn: int = -1
    mice: List[MouseState] = field(default_factory=list)
    last_moves: List[dict] = field(default_factory=list)
    last_trap_events: List[dict] = field(default_factory=list)
    logs: List[str] = field(default_factory=list)
    mouse_seq: int = 0
    # Step-level diagnostics for RL reward shaping
    step_evac_coins: int = 0
    step_evac_mice: int = 0
    step_kills: int = 0
    step_kill_attackers: Set[str] = field(default_factory=set)
    step_deaths: int = 0
    step_recalls: int = 0
    step_penalty: int = 0
    step_coins_picked: int = 0
    step_coins_from_bags: int = 0
    step_coins_dropped: int = 0
    step_coins_recalled: int = 0
    step_equip_picked: Dict[str, int] = field(default_factory=dict)
    step_hp_lost: int = 0
    trap_hp_lost: int = 0
    cap_absorptions: int = 0
    cap_blocked_damage: int = 0


def _dash_damage(atk_facing: int, target_facing: int) -> int:
    if atk_facing == target_facing:
        return DMG_BACK
    if atk_facing == OPPOSITE_DIR[target_facing]:
        return DMG_FRONT
    return DMG_SIDE


def _resolve_collisions(
    paths: Dict[str, List[Tuple[int, int]]],
    starts: Dict[str, Tuple[int, int]],
    standing: Set[Tuple[int, int]],
) -> Tuple[Dict[str, List[Tuple[int, int]]], Set[str]]:
    """Exact server collision resolution rule (PDF p. 4).

    Standing mice keep their cell. Among movers contending for the same end cell,
    shortest remaining path wins; others are truncated by 1 step. On a tie, all
    contenders lose 1 step. Repeats simultaneously until all end cells are unique.
    """
    cur = {mid: list(p) for mid, p in paths.items()}
    collided: Set[str] = set()

    for _ in range(32):
        cell_to_mids: Dict[Tuple[int, int], List[str]] = {}
        for mid, p in cur.items():
            end = p[-1] if p else starts[mid]
            cell_to_mids.setdefault(end, []).append(mid)

        to_shorten: Set[str] = set()
        for cell, mids in cell_to_mids.items():
            if cell in standing:
                for mid in mids:
                    if cur[mid]:
                        to_shorten.add(mid)
                continue
            if len(mids) <= 1:
                continue
            # Find minimum remaining path length (0 means standing at start)
            min_len = min(len(cur[m]) for m in mids)
            shortest = [m for m in mids if len(cur[m]) == min_len]
            if len(shortest) == 1 and min_len == 0:
                for m in mids:
                    if m != shortest[0]:
                        to_shorten.add(m)
            elif len(shortest) == 1:
                for m in mids:
                    if m != shortest[0]:
                        to_shorten.add(m)
            else:
                # Tie among shortest: all contenders with len > 0 lose 1 step
                for m in mids:
                    if len(cur[m]) > 0:
                        to_shorten.add(m)

        if not to_shorten:
            break
        for mid in to_shorten:
            if cur[mid]:
                cur[mid].pop()
                collided.add(mid)
    return cur, collided


class GameEngine:
    """Full multi-team DatsEscape game simulator."""

    def __init__(
        self,
        team_ids: List[str],
        maze_cfg: Optional[MazeConfig] = None,
        seed: int = 42,
        round_id: Optional[str] = None,
        fov_range: int = 40,
    ):
        self.seed = seed
        self.rng = random.Random(seed)
        self.cfg = maze_cfg or MazeConfig()
        self.maze: GeneratedMaze = generate_maze(self.cfg, seed=seed)
        self.round_id = round_id or f"sim-{seed}"
        self.max_turns = self.cfg.max_turns
        self.turn_no = 0
        self.finished = False
        self.fov_range = fov_range

        # Dynamic world objects
        self.coins: Dict[Tuple[int, int], int] = dict(self.maze.coins)
        self.cheese: Dict[Tuple[int, int], int] = dict(self.maze.cheese)
        self.boots: Set[Tuple[int, int]] = set(self.maze.boots)
        self.belts: Set[Tuple[int, int]] = set(self.maze.belts)
        self.armors: Set[Tuple[int, int]] = set(self.maze.armors)
        self.caps: Set[Tuple[int, int]] = set(self.maze.caps)
        self.bags: Dict[Tuple[int, int], LootBag] = {}
        for bx, by, bc, bch, bbo, bbe, bar, bca in getattr(self.maze, "initial_bags", ()):
            self.bags[(bx, by)] = LootBag(bx, by, coins=bc, cheese=bch, boots=bbo, belt=bbe, armor=bar, cap=bca)

        self.stationary_traps: Dict[Tuple[int, int], StationaryTrap] = {}
        for x, y in self.maze.hatches:
            self.stationary_traps[(x, y)] = StationaryTrap(x, y, "hatch", 0)
        for x, y in self.maze.teleports:
            self.stationary_traps[(x, y)] = StationaryTrap(x, y, "teleport", 0)

        self.balls: List[RollingBall] = [
            RollingBall(x, y, d, 0) for (x, y, d) in self.maze.balls
        ]

        # Precompute walkable floor cells for replenishment & teleports
        H, W = self.maze.grid.shape
        self._floor_cells: List[Tuple[int, int]] = [
            (x, y)
            for y in range(H)
            for x in range(W)
            if self.maze.grid[y, x] == CELL_FLOOR and self.maze.dist_to_exit[y, x] > 1
        ]
        self._exit_set = set(self.maze.exit_cells)

        # Teams
        self.teams: Dict[str, TeamState] = {
            tid: TeamState(team_id=tid) for tid in team_ids
        }
        self._mouse_by_id: Dict[str, MouseState] = {}

        # Spawn all teams initially
        for tid in team_ids:
            self._try_spawn_team(self.teams[tid])

        # Cache visibility for current turn
        self._team_obs_cache: Dict[str, dict] = {}
        self._seen_by_cache: Dict[str, Dict[str, Set[str]]] = {}  # team_id -> enemy_id -> set(own mouse ids)
        self._recompute_observations()

    def _occupied_cells(self) -> Set[Tuple[int, int]]:
        occ = set()
        for t in self.teams.values():
            for m in t.mice:
                if m.alive:
                    occ.add((m.x, m.y))
        return occ

    def _try_spawn_team(self, team: TeamState) -> bool:
        occ = self._occupied_cells()
        sq_sz = max(1, int(getattr(self.cfg, "squad_size", SQUAD_SIZE)))
        free_zones = []
        for zone in self.maze.spawn_zones:
            if len(zone) >= sq_sz and all(cell not in occ for cell in zone[:sq_sz]):
                free_zones.append(zone)
        if not free_zones:
            for zone in self.maze.spawn_zones:
                avail = [c for c in zone if c not in occ]
                if len(avail) >= sq_sz:
                    free_zones.append(avail)
        if not free_zones:
            return False

        zone = self.rng.choice(free_zones)
        team.mice = []
        team.expedition_losses = 0
        team.expedition_start_turn = self.turn_no
        team.respawn_ready_turn = -1
        team.expeditions += 1

        for i in range(sq_sz):
            x, y = zone[i]
            team.mouse_seq += 1
            mid = f"{team.team_id}-m{team.mouse_seq}"
            m = MouseState(
                id=mid,
                team_id=team.team_id,
                x=x,
                y=y,
                facing=DIR_UP,
                in_spawn=(self.maze.grid[y, x] == CELL_SPAWN),
                base_speed=self.cfg.base_speed,
            )
            team.mice.append(m)
            self._mouse_by_id[mid] = m
        return True

    def _drop_bag(self, m: MouseState) -> None:
        pos = (m.x, m.y)
        bag = self.bags.get(pos)
        if bag is None:
            bag = LootBag(m.x, m.y)
            self.bags[pos] = bag
        self.teams[m.team_id].step_coins_dropped += m.coins
        bag.coins += m.coins
        bag.cheese += m.cheese
        bag.boots += m.boots
        bag.belt += m.belt
        bag.armor += m.armor
        bag.cap += m.cap
        m.coins = m.cheese = m.boots = m.belt = m.armor = m.cap = 0
        if bag.empty():
            self.bags.pop(pos, None)

    def _trigger_stationary_trap(
        self,
        m: MouseState,
        trap: StationaryTrap,
        team: TeamState,
    ) -> str:
        """Apply stationary trap effect; returns reason string ('trap' | 'teleport' | 'dead')."""
        trap.active_from_turn = self.turn_no + trap_rearm_turns(trap.kind)
        team.last_trap_events.append({
            "mouseId": m.id,
            "position": [trap.x, trap.y],
            "type": trap.kind,
        })
        if trap.kind == "hatch":
            dmg = int(round(MAX_HP * HATCH_DMG_PCT))
            if m.cap > 0:
                m.cap = 0
                team.cap_absorptions += 1
                team.cap_blocked_damage += dmg
                return "trap"
            team.trap_hp_lost += min(dmg, m.hp)
            m.hp -= dmg
            team.step_hp_lost += dmg
            if m.hp <= 0:
                m.hp = 0
                m.alive = False
                team.expedition_losses += 1
                team.total_losses += 1
                team.step_deaths += 1
                self._drop_bag(m)
                return "dead"
            return "trap"
        else:  # teleport
            occ = self._occupied_cells()
            candidates = []
            H, W = self.maze.grid.shape
            for dy in range(-TELEPORT_RADIUS, TELEPORT_RADIUS + 1):
                for dx in range(-TELEPORT_RADIUS, TELEPORT_RADIUS + 1):
                    if dx * dx + dy * dy <= TELEPORT_RADIUS * TELEPORT_RADIUS:
                        nx, ny = trap.x + dx, trap.y + dy
                        if 0 <= nx < W and 0 <= ny < H:
                            if self.maze.grid[ny, nx] == CELL_FLOOR and (nx, ny) not in occ:
                                candidates.append((nx, ny))
            if candidates:
                nx, ny = self.rng.choice(candidates)
                m.x, m.y = nx, ny
                m.in_spawn = False
            return "teleport"

    def _recompute_observations(self) -> None:
        H, W = self.maze.grid.shape
        mouse_occ = np.zeros((H, W), dtype=np.uint8)
        all_alive: List[MouseState] = []
        for t in self.teams.values():
            for m in t.mice:
                if m.alive:
                    mouse_occ[m.y, m.x] = 1
                    all_alive.append(m)

        self._team_obs_cache.clear()
        self._seen_by_cache.clear()

        for tid, team in self.teams.items():
            alive_own = [m for m in team.mice if m.alive]
            union_vis = np.zeros((H, W), dtype=np.uint8)
            per_mouse_vis = {}
            visible_indices = []
            # Corner peeking shifts the ray origin by one cell.
            reach = self.fov_range + 1
            for m in alive_own:
                x0, x1 = max(0, m.x - reach), min(W, m.x + reach + 1)
                y0, y1 = max(0, m.y - reach), min(H, m.y + reach + 1)
                area = np.s_[y0:y1, x0:x1]
                v = compute_mouse_fov(m.x-x0, m.y-y0, m.facing,
                                      self.maze.grid[area], mouse_occ[area], self.fov_range)
                per_mouse_vis[m.id] = (x0, x1, y0, y1, v)
                vy, vx = np.nonzero(v)
                visible_indices.append((vy+y0)*W + vx+x0)
                union_vis[area] |= v

            flat = np.unique(np.concatenate(visible_indices)) if visible_indices else np.empty(0,dtype=np.intp)
            ys, xs = np.divmod(flat, W)
            cells = []
            walls = []
            for x_np, y_np in zip(xs.tolist(), ys.tolist()):
                c = int(self.maze.grid[y_np, x_np])
                if c == CELL_WALL:
                    walls.append([x_np, y_np])
                elif c != CELL_VOID:
                    cells.append([x_np, y_np])

            # Visible enemies + seenBy
            enemy_dtos = []
            seen_map: Dict[str, Set[str]] = {}
            for em in all_alive:
                if em.team_id == tid:
                    continue
                if union_vis[em.y, em.x] != 0:
                    sb = [mid for mid, (x0,x1,y0,y1,v) in per_mouse_vis.items()
                          if x0 <= em.x < x1 and y0 <= em.y < y1 and v[em.y-y0,em.x-x0]]
                    if sb:
                        seen_map[em.id] = set(sb)
                        d = em.to_dto()
                        d["teamId"] = em.team_id
                        d["seenBy"] = sb
                        if em.last_positions:
                            d["walked"] = [[px, py] for px, py in em.last_positions]
                        enemy_dtos.append(d)

            self._seen_by_cache[tid] = seen_map

            # Visible loot & balls (matches real server: coins/cheese=[x,y] or [x,y,amt], hidden bags)
            hide_bags = bool(getattr(self.cfg, "hide_bag_contents", True))
            vis_coins = [[x, y] if amt == 1 else [x, y, amt] for (x, y), amt in self.coins.items() if union_vis[y, x] != 0]
            vis_cheese = [[x, y] if amt == 1 else [x, y, amt] for (x, y), amt in self.cheese.items() if union_vis[y, x] != 0]
            vis_boots = [[x, y] for (x, y) in self.boots if union_vis[y, x] != 0]
            vis_belts = [[x, y] for (x, y) in self.belts if union_vis[y, x] != 0]
            vis_armors = [[x, y] for (x, y) in self.armors if union_vis[y, x] != 0]
            vis_caps = [[x, y] for (x, y) in self.caps if union_vis[y, x] != 0]
            vis_bags = [b.to_dto(hide_contents=hide_bags) for (x, y), b in self.bags.items() if union_vis[y, x] != 0]
            vis_traps = [
                {
                    "type": "ball",
                    "position": [b.x, b.y],
                    "facing": DIR_NAMES[b.facing],
                }
                for b in self.balls
                if union_vis[b.y, b.x] != 0
            ]

            visible_exits = [list(p) for p in self.maze.exit_cells if union_vis[p[1], p[0]]]
            self._team_obs_cache[tid] = {
                "size": [W, H],
                **({"evacuationCells": visible_exits} if visible_exits else {}),
                "roundId": self.round_id,
                "turnNo": self.turn_no,
                "nextTurnIn": 1.5,
                "mice": [m.to_dto() for m in alive_own],
                "enemy": enemy_dtos,
                "cells": cells,
                "walls": walls,
                "coins": vis_coins,
                "cheese": vis_cheese,
                "boots": vis_boots,
                "belts": vis_belts,
                "armors": vis_armors,
                "caps": vis_caps,
                "bags": vis_bags,
                "traps": vis_traps,
                "trapEvents": list(team.last_trap_events),
                "moves": list(team.last_moves),
                # Extra sim-only meta (ignored by strict API agents, helpful for sim/vis)
                "_simMeta": {
                    "score": team.score,
                    "kills": team.kills,
                    "losses": team.total_losses,
                    "expeditionLosses": team.expedition_losses,
                    "expeditions": team.expeditions,
                    "maxTurns": self.max_turns,
                    "center": [self.maze.cx, self.maze.cy],
                    "radius": self.maze.radius,
                    "exitCells": [list(c) for c in self.maze.exit_cells],
                },
            }

    def get_observation(self, team_id: str) -> dict:
        return self._team_obs_cache[team_id]

    def step(self, team_commands: Dict[str, dict]) -> bool:
        """Advance the simulation by 1 turn across all 8 exact server phases."""
        if self.finished:
            return True

        H, W = self.maze.grid.shape
        turn = self.turn_no

        # Reset per-turn tracking
        for t in self.teams.values():
            for m in t.mice:
                m.last_positions.clear()
            t.last_moves = []
            t.last_trap_events = []
            t.step_evac_coins = 0
            t.step_evac_mice = 0
            t.step_kills = 0
            t.step_kill_attackers.clear()
            t.step_deaths = 0
            t.step_recalls = 0
            t.step_penalty = 0
            t.step_coins_picked = 0
            t.step_coins_from_bags = 0
            t.step_coins_dropped = 0
            t.step_coins_recalled = 0
            t.step_equip_picked = {}
            t.step_hp_lost = 0

        # Snapshot initial alive counts and start positions for recall/dash validation
        alive_at_start: Dict[str, int] = {
            tid: sum(1 for m in t.mice if m.alive) for tid, t in self.teams.items()
        }
        start_pos_all: Dict[str, Tuple[int, int]] = {
            m.id: (m.x, m.y)
            for t in self.teams.values()
            for m in t.mice
            if m.alive
        }

        # Index commands by mouse_id
        mouse_cmd: Dict[str, dict] = {}
        recall_requested: Set[str] = set()
        for tid, cmd in team_commands.items():
            if not cmd:
                continue
            if cmd.get("recall") and 0 < alive_at_start.get(tid, 0) <= RECALL_MAX_ALIVE:
                recall_requested.add(tid)
            for mc in cmd.get("mice", []):
                mid = mc.get("id")
                if mid:
                    mouse_cmd[mid] = mc

        move_results: Dict[str, dict] = {}
        interrupted: Set[str] = set()  # interrupted in phase 1 or 4

        # ==================== PHASE 1: Active stationary traps under standing mice ====================
        for t in self.teams.values():
            for m in t.mice:
                if not m.alive:
                    continue
                trap = self.stationary_traps.get((m.x, m.y))
                if trap is not None and turn >= trap.active_from_turn:
                    reason = self._trigger_stationary_trap(m, trap, t)
                    interrupted.add(m.id)
                    if reason == "dead":
                        move_results[m.id] = {
                            "mouseId": m.id, "action": "wait", "alive": False,
                            "completed": False, "reason": "dead",
                            "position": [m.x, m.y], "facing": DIR_NAMES[m.facing],
                            "requested": 0, "steps": 0,
                        }

        # ==================== PHASE 2: Spawn delay damage (turn >= start + 10) ====================
        for t in self.teams.values():
            turns_in_exp = turn - t.expedition_start_turn
            if turns_in_exp >= SPAWN_FREE_TURNS:
                for m in t.mice:
                    if not m.alive:
                        continue
                    if self.maze.grid[m.y, m.x] == CELL_SPAWN:
                        dmg = int(round(MAX_HP * SPAWN_DELAY_DMG_PCT))
                        m.hp -= dmg
                        t.step_hp_lost += dmg
                        if m.hp <= 0:
                            m.hp = 0
                            m.alive = False
                            t.expedition_losses += 1
                            t.total_losses += 1
                            t.step_deaths += 1
                            self._drop_bag(m)
                            move_results[m.id] = {
                                "mouseId": m.id, "action": "wait", "alive": False,
                                "completed": False, "reason": "dead",
                                "position": [m.x, m.y], "facing": DIR_NAMES[m.facing],
                                "requested": 0, "steps": 0,
                            }

        # ==================== PHASE 3: Turn in place & Heal ====================
        acted_phase3: Set[str] = set()
        for t in self.teams.values():
            if t.team_id in recall_requested:
                continue
            for m in t.mice:
                if not m.alive:
                    continue
                mc = mouse_cmd.get(m.id)
                if not mc:
                    continue
                if mc.get("target") or mc.get("path"):
                    continue
                if "heal" in mc and mc["heal"] is not None:
                    qty = int(mc["heal"])
                    acted_phase3.add(m.id)
                    if m.hp < MAX_HP and qty > 0 and m.cheese > 0:
                        eat = min(qty, m.cheese)
                        m.cheese -= eat
                        m.hp = min(MAX_HP, m.hp + eat * CHEESE_HEAL_HP)
                    move_results[m.id] = {
                        "mouseId": m.id, "action": "heal", "alive": True,
                        "completed": True, "reason": "",
                        "position": [m.x, m.y], "facing": DIR_NAMES[m.facing],
                        "requested": 0, "steps": 0,
                    }
                elif "facing" in mc and mc["facing"] in NAME_TO_DIR:
                    acted_phase3.add(m.id)
                    m.facing = NAME_TO_DIR[mc["facing"]]
                    move_results[m.id] = {
                        "mouseId": m.id, "action": "turn", "alive": True,
                        "completed": True, "reason": "",
                        "position": [m.x, m.y], "facing": DIR_NAMES[m.facing],
                        "requested": 0, "steps": 0,
                    }

        # ==================== PHASE 4: Attacking dashes ====================
        dash_paths: Dict[str, List[Tuple[int, int]]] = {}
        dash_starts: Dict[str, Tuple[int, int]] = {}
        dash_meta: Dict[str, Tuple[MouseState, TeamState, str, Tuple[int, int], int, str]] = {}
        dash_standing: Set[Tuple[int, int]] = set()
        acted_dash: Set[str] = set()

        for t in self.teams.values():
            for m in t.mice:
                if not m.alive:
                    continue
                mc = mouse_cmd.get(m.id)
                if t.team_id in recall_requested or not mc or not mc.get("target"):
                    dash_standing.add((m.x, m.y))
                    continue

                acted_dash.add(m.id)
                target_id = str(mc["target"])
                raw_path = mc.get("path") or []
                boost = bool(mc.get("boost", False))

                # Validate cooldown, visibility, boost, path structure
                if m.dash_cooldown > 0:
                    dash_standing.add((m.x, m.y))
                    move_results[m.id] = {
                        "mouseId": m.id, "action": "dash", "alive": True,
                        "completed": False, "reason": "invalid",
                        "position": [m.x, m.y], "facing": DIR_NAMES[m.facing],
                        "requested": max(0, len(raw_path) - 1), "steps": 0,
                    }
                    continue

                seen_enemies = self._seen_by_cache.get(t.team_id, {})
                if target_id not in seen_enemies or m.id not in seen_enemies[target_id]:
                    dash_standing.add((m.x, m.y))
                    move_results[m.id] = {
                        "mouseId": m.id, "action": "dash", "alive": True,
                        "completed": False, "reason": "invalid",
                        "position": [m.x, m.y], "facing": DIR_NAMES[m.facing],
                        "requested": max(0, len(raw_path) - 1), "steps": 0,
                    }
                    continue

                if boost and m.cheese < DASH_BOOST_COST:
                    dash_standing.add((m.x, m.y))
                    move_results[m.id] = {
                        "mouseId": m.id, "action": "dash", "alive": True,
                        "completed": False, "reason": "noCheese",
                        "position": [m.x, m.y], "facing": DIR_NAMES[m.facing],
                        "requested": max(0, len(raw_path) - 1), "steps": 0,
                    }
                    continue

                target_start = start_pos_all.get(target_id)
                max_range = m.dash_range + (DASH_BOOST_BONUS if boost else 0)
                if not raw_path or target_start is None:
                    dash_standing.add((m.x, m.y))
                    move_results[m.id] = {
                        "mouseId": m.id, "action": "dash", "alive": True,
                        "completed": False, "reason": "invalid",
                        "position": [m.x, m.y], "facing": DIR_NAMES[m.facing],
                        "requested": 0, "steps": 0,
                    }
                    continue

                pts = [(int(p[0]), int(p[1])) for p in raw_path]
                move_pts = pts[:-1]
                strike_cell = pts[-1]
                fdx, fdy = DIR_VEC[m.facing]
                stop_cell = move_pts[-1] if move_pts else (m.x, m.y)

                # Validate adjacency, length, strike cell == target_start, last step matches facing
                valid = (
                    len(move_pts) <= max_range
                    and strike_cell == target_start
                    and (strike_cell[0] - stop_cell[0], strike_cell[1] - stop_cell[1]) == (fdx, fdy)
                )
                if valid:
                    prev = (m.x, m.y)
                    for px, py in move_pts:
                        if abs(px - prev[0]) + abs(py - prev[1]) != 1:
                            valid = False
                            break
                        prev = (px, py)

                if not valid:
                    dash_standing.add((m.x, m.y))
                    move_results[m.id] = {
                        "mouseId": m.id, "action": "dash", "alive": True,
                        "completed": False, "reason": "invalid",
                        "position": [m.x, m.y], "facing": DIR_NAMES[m.facing],
                        "requested": len(move_pts), "steps": 0,
                    }
                    continue

                # Consume boost cheese and set cooldown (even if interrupted by trap!)
                if boost:
                    m.cheese -= DASH_BOOST_COST
                m.dash_cooldown = DASH_COOLDOWN

                if m.id in interrupted:
                    dash_standing.add((m.x, m.y))
                    move_results[m.id] = {
                        "mouseId": m.id, "action": "dash", "alive": True,
                        "completed": False, "reason": "trap",
                        "position": [m.x, m.y], "facing": DIR_NAMES[m.facing],
                        "requested": len(move_pts), "steps": 0,
                    }
                    continue

                # Truncate path against border / wall / spawn entry / active stationary trap
                trunc: List[Tuple[int, int]] = []
                trunc_reason = ""
                for px, py in move_pts:
                    if not (0 <= px < W and 0 <= py < H) or self.maze.grid[py, px] == CELL_VOID:
                        trunc_reason = "border"
                        break
                    c = self.maze.grid[py, px]
                    if c == CELL_WALL:
                        trunc_reason = "wall"
                        break
                    if c == CELL_SPAWN and not m.in_spawn:
                        trunc_reason = "spawn"
                        break
                    trunc.append((px, py))
                    trap = self.stationary_traps.get((px, py))
                    if trap is not None and turn >= trap.active_from_turn:
                        trunc_reason = "trap"
                        break

                dash_paths[m.id] = trunc
                dash_starts[m.id] = (m.x, m.y)
                dash_meta[m.id] = (m, t, target_id, strike_cell, len(move_pts), trunc_reason)

        # Resolve collisions among dashers
        resolved_dash, dash_collided = _resolve_collisions(dash_paths, dash_starts, dash_standing)

        # Execute dash movements and traps along path
        pending_strikes: List[Tuple[MouseState, TeamState, str]] = []
        for mid, (m, t, target_id, strike_cell, req_steps, trunc_reason) in dash_meta.items():
            final_path = resolved_dash[mid]
            m.last_positions = final_path[-4:]
            steps_done = len(final_path)
            t.total_steps += steps_done
            hit_trap_reason = ""
            if final_path:
                m.x, m.y = final_path[-1]
                # Check spawn exit -> grant immunity
                for px, py in final_path:
                    if m.in_spawn and self.maze.grid[py, px] != CELL_SPAWN:
                        m.in_spawn = False
                        m.immunity_turns = SPAWN_IMMUNITY_TURNS
                trap = self.stationary_traps.get((m.x, m.y))
                if trap is not None and turn >= trap.active_from_turn:
                    hit_trap_reason = self._trigger_stationary_trap(m, trap, t)

            fdx, fdy = DIR_VEC[m.facing]
            can_strike = (
                m.alive
                and hit_trap_reason == ""
                and not trunc_reason
                and mid not in dash_collided
                and (m.x + fdx, m.y + fdy) == strike_cell
            )
            if can_strike:
                # Attacking cancels own spawn immunity!
                m.immunity_turns = 0
                pending_strikes.append((m, t, target_id))

            reason = hit_trap_reason or ("collision" if mid in dash_collided else trunc_reason)
            move_results[mid] = {
                "mouseId": mid, "action": "dash", "alive": m.alive,
                "completed": can_strike, "reason": reason,
                "position": [m.x, m.y], "facing": DIR_NAMES[m.facing],
                "requested": req_steps, "steps": steps_done,
            }

        # ==================== PHASE 5: Simultaneous dash hits ====================
        # Collect hits per target
        hits_by_target: Dict[str, List[Tuple[MouseState, TeamState, int]]] = {}
        for atk, atk_team, target_id in pending_strikes:
            tgt = self._mouse_by_id.get(target_id)
            if tgt is None or not tgt.alive:
                continue
            if tgt.immunity_turns > 0:
                continue
            raw_dmg = _dash_damage(atk.facing, tgt.facing)
            hits_by_target.setdefault(target_id, []).append((atk, atk_team, raw_dmg))

        for target_id, hits in hits_by_target.items():
            tgt = self._mouse_by_id[target_id]
            tgt_team = self.teams[tgt.team_id]
            dmg_by_team: Dict[str, int] = {}
            total_dmg = 0
            attackers_by_team: Dict[str, Set[str]] = {}
            for atk, atk_team, raw_dmg in hits:
                if tgt.armor > 0:
                    tgt.armor = 0
                    dealt = 0
                else:
                    dealt = raw_dmg
                total_dmg += dealt
                if dealt > 0:
                    attackers_by_team.setdefault(atk_team.team_id, set()).add(atk.id)
                    dmg_by_team[atk_team.team_id] = dmg_by_team.get(atk_team.team_id, 0) + dealt

            if total_dmg > 0:
                tgt.hp -= total_dmg
                tgt_team.step_hp_lost += total_dmg
                if tgt.hp <= 0:
                    tgt.hp = 0
                    tgt.alive = False
                    tgt_team.expedition_losses += 1
                    tgt_team.total_losses += 1
                    tgt_team.step_deaths += 1
                    self._drop_bag(tgt)
                    # Award kill point to sole highest post-mitigation damage team
                    if dmg_by_team:
                        max_d = max(dmg_by_team.values())
                        winners = [k for k, v in dmg_by_team.items() if v == max_d]
                        if len(winners) == 1:
                            wt = self.teams[winners[0]]
                            wt.score += SCORE_KILL
                            wt.kills += 1
                            wt.step_kills += 1
                            wt.step_kill_attackers.update(attackers_by_team[winners[0]])

        # ==================== PHASE 6: Recall surviving mice ====================
        for tid in recall_requested:
            t = self.teams[tid]
            for m in t.mice:
                if not m.alive:
                    continue
                m.alive = False
                m.recalled = True
                t.step_coins_recalled += m.coins
                m.coins = m.cheese = m.boots = m.belt = m.armor = m.cap = 0
                t.expedition_losses += 1
                t.total_losses += 1
                t.step_recalls += 1
                move_results[m.id] = {
                    "mouseId": m.id, "action": "recall", "alive": False,
                    "completed": True, "reason": "recalled",
                    "position": [m.x, m.y], "facing": DIR_NAMES[m.facing],
                    "requested": 0, "steps": 0,
                }

        # ==================== PHASE 7: Normal movement + Traps + Rolling Balls ====================
        move_paths: Dict[str, List[Tuple[int, int]]] = {}
        move_starts: Dict[str, Tuple[int, int]] = {}
        move_meta: Dict[str, Tuple[MouseState, TeamState, int, str]] = {}
        move_standing: Set[Tuple[int, int]] = set()
        mouse_segments: Dict[str, List[Tuple[int, int]]] = {}

        for t in self.teams.values():
            for m in t.mice:
                if not m.alive:
                    continue
                if m.id in acted_phase3 or m.id in acted_dash:
                    move_standing.add((m.x, m.y))
                    mouse_segments[m.id] = [(m.x, m.y)]
                    continue
                mc = mouse_cmd.get(m.id)
                raw_path = (mc.get("path") if mc else None) or []
                if not raw_path:
                    move_standing.add((m.x, m.y))
                    mouse_segments[m.id] = [(m.x, m.y)]
                    if mc is not None and m.id not in move_results:
                        move_results[m.id] = {
                            "mouseId": m.id, "action": "wait", "alive": True,
                            "completed": True, "reason": "",
                            "position": [m.x, m.y], "facing": DIR_NAMES[m.facing],
                            "requested": 0, "steps": 0,
                        }
                    continue

                if m.id in interrupted:
                    move_standing.add((m.x, m.y))
                    mouse_segments[m.id] = [(m.x, m.y)]
                    move_results[m.id] = {
                        "mouseId": m.id, "action": "move", "alive": True,
                        "completed": False, "reason": "trap",
                        "position": [m.x, m.y], "facing": DIR_NAMES[m.facing],
                        "requested": len(raw_path), "steps": 0,
                    }
                    continue

                pts = [(int(p[0]), int(p[1])) for p in raw_path]
                valid = len(pts) <= m.speed
                if valid:
                    prev = (m.x, m.y)
                    for px, py in pts:
                        if abs(px - prev[0]) + abs(py - prev[1]) != 1:
                            valid = False
                            break
                        prev = (px, py)
                if not valid:
                    move_standing.add((m.x, m.y))
                    mouse_segments[m.id] = [(m.x, m.y)]
                    move_results[m.id] = {
                        "mouseId": m.id, "action": "move", "alive": True,
                        "completed": False, "reason": "invalid",
                        "position": [m.x, m.y], "facing": DIR_NAMES[m.facing],
                        "requested": len(pts), "steps": 0,
                    }
                    continue

                trunc: List[Tuple[int, int]] = []
                trunc_reason = ""
                for px, py in pts:
                    if not (0 <= px < W and 0 <= py < H) or self.maze.grid[py, px] == CELL_VOID:
                        trunc_reason = "border"
                        break
                    c = self.maze.grid[py, px]
                    if c == CELL_WALL:
                        trunc_reason = "wall"
                        break
                    if c == CELL_SPAWN and not m.in_spawn:
                        trunc_reason = "spawn"
                        break
                    trunc.append((px, py))
                    trap = self.stationary_traps.get((px, py))
                    if trap is not None and turn >= trap.active_from_turn:
                        trunc_reason = "trap"
                        break

                move_paths[m.id] = trunc
                move_starts[m.id] = (m.x, m.y)
                move_meta[m.id] = (m, t, len(pts), trunc_reason)

        resolved_move, move_collided = _resolve_collisions(move_paths, move_starts, move_standing)

        for mid, (m, t, req_steps, trunc_reason) in move_meta.items():
            final_path = resolved_move[mid]
            m.last_positions = final_path[-4:]
            steps_done = len(final_path)
            t.total_steps += steps_done
            seg = [(m.x, m.y)] + final_path
            mouse_segments[mid] = seg

            if final_path:
                prev = (m.x, m.y) if len(final_path) == 1 else final_path[-2]
                last = final_path[-1]
                dd = (last[0] - prev[0], last[1] - prev[1])
                for d_idx, dv in enumerate(DIR_VEC):
                    if dv == dd:
                        m.facing = d_idx
                        break
                for px, py in final_path:
                    if m.in_spawn and self.maze.grid[py, px] != CELL_SPAWN:
                        m.in_spawn = False
                        m.immunity_turns = SPAWN_IMMUNITY_TURNS
                m.x, m.y = last

            hit_trap_reason = ""
            trap = self.stationary_traps.get((m.x, m.y))
            if trap is not None and turn >= trap.active_from_turn:
                hit_trap_reason = self._trigger_stationary_trap(m, trap, t)

            reason = hit_trap_reason or ("collision" if mid in move_collided else trunc_reason)
            move_results[mid] = {
                "mouseId": mid, "action": "move", "alive": m.alive,
                "completed": (reason == "" and steps_done == req_steps),
                "reason": reason,
                "position": [m.x, m.y], "facing": DIR_NAMES[m.facing],
                "requested": req_steps, "steps": steps_done,
            }

        # Rolling balls hit any mouse whose path intersects the swept cells.
        for b in self.balls:
            ball_cells: List[Tuple[int, int]] = [(b.x, b.y)]
            for _ in range(BALL_SPEED):
                dx, dy = DIR_VEC[b.facing]
                nx, ny = b.x + dx, b.y + dy
                if not (0 <= nx < W and 0 <= ny < H) or self.maze.grid[ny, nx] != CELL_FLOOR:
                    b.facing = OPPOSITE_DIR[b.facing]
                    dx, dy = DIR_VEC[b.facing]
                    nx, ny = b.x + dx, b.y + dy
                    if not (0 <= nx < W and 0 <= ny < H) or self.maze.grid[ny, nx] != CELL_FLOOR:
                        break
                b.x, b.y = nx, ny
                ball_cells.append((b.x, b.y))

            if turn < b.active_from_turn:
                continue
            ball_set = set(ball_cells)
            for t in self.teams.values():
                for m in t.mice:
                    if not m.alive:
                        continue
                    seg = mouse_segments.get(m.id, [(m.x, m.y)])
                    if any(cell in ball_set for cell in seg):
                        t.last_trap_events.append({
                            "mouseId": m.id,
                            "position": [m.x, m.y],
                            "type": "ball",
                        })
                        dmg = int(round(MAX_HP * BALL_DMG_PCT))
                        if m.cap > 0:
                            m.cap = 0
                            t.cap_absorptions += 1
                            t.cap_blocked_damage += dmg
                        else:
                            t.trap_hp_lost += min(dmg, m.hp)
                            m.hp -= dmg
                            t.step_hp_lost += dmg
                            if m.hp <= 0:
                                m.hp = 0
                                m.alive = False
                                t.expedition_losses += 1
                                t.total_losses += 1
                                t.step_deaths += 1
                                self._drop_bag(m)
                                if m.id in move_results:
                                    move_results[m.id]["alive"] = False
                                    move_results[m.id]["reason"] = "dead"

        # ==================== PHASE 8: Loot pickup, Evac, Penalties, Respawn, Timers, Replenish ====================
        for t in self.teams.values():
            for m in t.mice:
                if not m.alive:
                    continue
                pos = (m.x, m.y)
                mc = mouse_cmd.get(m.id) or {}
                swap_equip = set(mc.get("equip") or [])

                # 8a. Pick up coins
                if pos in self.coins and m.coins < m.coin_cap:
                    take = min(self.coins[pos], m.coin_cap - m.coins)
                    m.coins += take
                    t.step_coins_picked += take
                    self.coins[pos] -= take
                    if self.coins[pos] <= 0:
                        del self.coins[pos]

                # 8b. Pick up cheese
                if pos in self.cheese and m.cheese < m.cheese_cap:
                    take = min(self.cheese[pos], m.cheese_cap - m.cheese)
                    m.cheese += take
                    self.cheese[pos] -= take
                    if self.cheese[pos] <= 0:
                        del self.cheese[pos]

                # 8c. Pick up ground equipment (auto into empty slots, or swap via equip[])
                for attr, gset in (("boots", self.boots), ("belt", self.belts), ("armor", self.armors), ("cap", self.caps)):
                    if pos in gset:
                        cur_v = getattr(m, attr)
                        if cur_v == 0:
                            setattr(m, attr, 1)
                            gset.remove(pos)
                            t.step_equip_picked[attr] = t.step_equip_picked.get(attr, 0) + 1
                        elif attr in swap_equip:
                            # Swapping identical 1-level item leaves old item on ground
                            pass

                # 8d. Pick up from loot bag
                bag = self.bags.get(pos)
                if bag is not None:
                    if bag.coins > 0 and m.coins < m.coin_cap:
                        take = min(bag.coins, m.coin_cap - m.coins)
                        m.coins += take
                        bag.coins -= take
                        t.step_coins_from_bags += take
                        t.step_coins_picked += take
                    if bag.cheese > 0 and m.cheese < m.cheese_cap:
                        take = min(bag.cheese, m.cheese_cap - m.cheese)
                        m.cheese += take
                        bag.cheese -= take
                    for attr in ("boots", "belt", "armor", "cap"):
                        if getattr(bag, attr) > 0 and getattr(m, attr) == 0:
                            setattr(m, attr, 1)
                            setattr(bag, attr, getattr(bag, attr) - 1)
                            t.step_equip_picked[attr] = t.step_equip_picked.get(attr, 0) + 1
                    if bag.empty():
                        del self.bags[pos]

                # 8e. Evacuate on exit cell
                if pos in self._exit_set:
                    gained = SCORE_EVAC_MOUSE + m.coins * SCORE_EVAC_COIN
                    t.score += gained
                    t.step_evac_mice += 1
                    t.step_evac_coins += m.coins
                    m.alive = False
                    m.evacuated = True
                    m.coins = m.cheese = m.boots = m.belt = m.armor = m.cap = 0

        # End-of-turn timers, expedition penalties, respawns
        self.turn_no += 1
        is_last_turn = self.turn_no >= self.max_turns

        for t in self.teams.values():
            # Save moves list for next GET /arena
            t.last_moves = [move_results[m.id] for m in t.mice if m.id in move_results]

            # Tick mouse timers
            alive_now = 0
            for m in t.mice:
                if m.alive:
                    alive_now += 1
                    if m.dash_cooldown > 0:
                        m.dash_cooldown -= 1
                    if m.immunity_turns > 0:
                        m.immunity_turns -= 1

            # Expedition end check (all mice left map)
            if alive_now == 0 and t.respawn_ready_turn < 0 and t.mice:
                if t.expedition_losses > 0 and t.score > 0:
                    pen = math.ceil(t.score * LOSS_PENALTY_RATE * t.expedition_losses)
                    t.score = max(0, t.score - pen)
                    t.step_penalty += pen
                t.expedition_losses = 0
                t.respawn_ready_turn = self.turn_no + RESPAWN_WAIT_TURNS

            # End-of-round penalty for unfinished expedition (only already dead/recalled)
            if is_last_turn and alive_now > 0 and t.expedition_losses > 0 and t.score > 0:
                pen = math.ceil(t.score * LOSS_PENALTY_RATE * t.expedition_losses)
                t.score = max(0, t.score - pen)
                t.step_penalty += pen
                t.expedition_losses = 0

            # Respawn if wait is over
            if not is_last_turn and alive_now == 0 and 0 <= t.respawn_ready_turn <= self.turn_no:
                self._try_spawn_team(t)

        # Replenish resources periodically
        if not is_last_turn and self.cfg.replenish_interval > 0 and self.turn_no % self.cfg.replenish_interval == 0:
            self._replenish_resources()

        if is_last_turn:
            self.finished = True

        self._recompute_observations()
        return self.finished

    def _replenish_resources(self) -> None:
        target_coins = (len(self.maze.coins) if self.cfg.observed_supply else
                        int(len(self._floor_cells) * self.cfg.coin_density))
        deficit = target_coins - len(self.coins)
        to_add = max(0, min(deficit, max(2, int(target_coins * self.cfg.replenish_coins_frac))))
        if to_add > 0:
            occ = self._occupied_cells()
            for _ in range(to_add * 3):
                if to_add <= 0:
                    break
                p = self.rng.choice(self._floor_cells)
                if self.cfg.observed_supply:
                    outer = ((p[0] - self.maze.cx)**2 + (p[1] - self.maze.cy)**2 >
                             (0.72 * self.cfg.radius)**2)
                    if outer and self.rng.random() >= 0.20:
                        continue
                if p not in self.coins and p not in occ and p not in self.stationary_traps:
                    self.coins[p] = 1 if self.cfg.observed_supply else (2 if self.rng.random() < 0.35 else 1)
                    to_add -= 1

    def get_standings(self) -> List[dict]:
        """Exact ranking with PDF tiebreakers (score desc, kills desc, losses asc, steps asc)."""
        rows = []
        for t in self.teams.values():
            rows.append({
                "team_id": t.team_id,
                "score": t.score,
                "kills": t.kills,
                "losses": t.total_losses,
                "steps": t.total_steps,
                "expeditions": t.expeditions,
            })
        rows.sort(key=lambda r: (-r["score"], -r["kills"], r["losses"], r["steps"]))
        for idx, r in enumerate(rows):
            r["rank"] = idx + 1
        return rows

    def get_full_frame_for_vis(self, focus_team_id: Optional[str] = None) -> dict:
        """Compact JSON frame for HTML5 live visualizer (both global map + step view)."""
        teams_summary = []
        mice_list = []
        for tid, t in self.teams.items():
            teams_summary.append({
                "id": tid,
                "score": t.score,
                "kills": t.kills,
                "losses": t.total_losses,
                "exp_losses": t.expedition_losses,
                "expeditions": t.expeditions,
                "alive": sum(1 for m in t.mice if m.alive),
            })
            for m in t.mice:
                if m.alive:
                    mice_list.append({
                        "id": m.id,
                        "team": tid,
                        "x": m.x,
                        "y": m.y,
                        "f": m.facing,
                        "hp": m.hp,
                        "coins": m.coins,
                        "cheese": m.cheese,
                        "boots": m.boots,
                        "belt": m.belt,
                        "armor": m.armor,
                        "cap": m.cap,
                        "cd": m.dash_cooldown,
                        "imm": m.immunity_turns,
                    })
        return {
            "turn": self.turn_no,
            "maxTurns": self.max_turns,
            "roundId": self.round_id,
            "focusTeam": focus_team_id,
            "teams": teams_summary,
            "mice": mice_list,
            "coins": [[x, y, amt] for (x, y), amt in self.coins.items()],
            "cheese": [[x, y, amt] for (x, y), amt in self.cheese.items()],
            "boots": [[x, y] for (x, y) in self.boots],
            "belts": [[x, y] for (x, y) in self.belts],
            "armors": [[x, y] for (x, y) in self.armors],
            "caps": [[x, y] for (x, y) in self.caps],
            "bags": [[b.x, b.y, b.coins] for b in self.bags.values()],
            "balls": [[b.x, b.y, b.facing, 1 if self.turn_no >= b.active_from_turn else 0] for b in self.balls],
            "traps": [
                [tr.x, tr.y, 0 if tr.kind == "hatch" else 1, max(0, tr.active_from_turn - self.turn_no)]
                for tr in self.stationary_traps.values()
            ],
        }

    def get_static_map_for_vis(self) -> dict:
        return {
            "width": self.maze.width,
            "height": self.maze.height,
            "cx": self.maze.cx,
            "cy": self.maze.cy,
            "radius": self.maze.radius,
            "grid": self.maze.grid.tolist(),
        }
