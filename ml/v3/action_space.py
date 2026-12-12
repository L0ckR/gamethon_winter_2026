"""Macro Action Space (NUM_MACROS = 26 + team RECALL) & Ball-6 Safe Joint Decoder for ml/v3."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from ml.v3.focus_fire import boost_worth_it, coordinate_finish
from ml.v3.formation import PACK_RADIUS, distance
from agents.peek_convoy import PeekConvoyAgent
from sim.constants import (
    BASE_COIN_CAP,
    BELT_BONUS,
    CELL_EXIT,
    CELL_FLOOR,
    CELL_SPAWN,
    CELL_WALL,
    DIR_NAMES,
    DIR_VEC,
    NAME_TO_DIR,
    RECALL_MAX_ALIVE,
    mouse_speed,
)

MAX_LOOT = 8
MAX_ENEMIES = 6
MAX_MICE = 10

M_PUSH_CENTER = 0
M_PUSH_RAY0 = 1       # 1..4: -22, -11, +11, +22 deg
RAY_ANGLES = (-0.384, -0.192, 0.192, 0.384)
M_LOOT0 = 5           # 5..12: 8 loot candidates
M_DASH0 = 13          # 13..18: 6 enemy dash slots
M_FLANK0 = 19         # 19..24: 6 enemy flank/pincer slots
M_HEAL_EVADE = 25     # heal / threat-evade / peek-wait
NUM_MACROS = 26

LOOT_KINDS = ("bag", "coin", "cheese", "boots", "belt", "cap", "armor", "frontier")
LOOT_KIND_IDX = {k: i for i, k in enumerate(LOOT_KINDS)}


@dataclass
class LootCand:
    x: int
    y: int
    kind: str
    amount: int
    dist: int
    detour: float
    visited: bool
    in_ball: bool
    roi: float


@dataclass
class SquadContext:
    mice: List[dict]
    enemies: List[dict]                   # up to 6
    pred_enemies: List[dict]              # with predicted positions
    loot_cands: List[LootCand]            # shared top-8 squad loot candidates
    dash_opts: List[Dict[int, Tuple[List[Tuple[int, int]], bool, int]]]  # per mouse: enemy_idx -> (path, boost, dmg)
    flank_cells: List[Optional[Tuple[int, int]]]  # per enemy_idx: best flank cell
    action_mask: List[List[bool]]         # [M, 26]
    recall_legal: bool
    threat_cells: Set[Tuple[int, int]]
    cx: int
    cy: int
    radius: float
    known_exits: List[Tuple[int, int]]
    wave_base_angle: float


def recall_logit_offset(ctx: SquadContext) -> float:
    """Shift the Bernoulli decision boundary to the live distance-based threshold."""
    threshold = 0.65
    if ctx.recall_legal and len(ctx.mice) == 1:
        mouse = ctx.mice[0]
        x, y = mouse["position"]
        exit_near = any(abs(ex-x) + abs(ey-y) <= 25 for ex, ey in ctx.known_exits)
        if mouse.get("pocket", {}).get("coins", 0) <= 1 and not exit_near:
            distance = min(1.0, math.hypot(x-ctx.cx, y-ctx.cy) / ctx.radius)
            threshold -= 0.35 * distance
    return math.log((1 - threshold) / threshold)


def _prepare_helper(helper: PeekConvoyAgent, obs: dict) -> Tuple[int, int, float, int]:
    """Update helper memory, world grid, balls, and penalties in-place."""
    helper.mem.update(obs)
    helper._ensure_world_grid(obs)
    turn = int(obs.get("turnNo", 0))
    mice = obs.get("mice") or []

    if not mice:
        helper._record_deaths_and_ball_hits(obs, set(), turn)
        helper._evac_this_wave = 0
        helper._prev_alive_count = 0
        helper._prev_mice_ids.clear()
        helper._path_cache.clear()
        return 0, 0, 40.0, turn

    cur_ids = {m["id"] for m in mice}
    if helper._prev_alive_count == 0:
        helper._evac_this_wave = 0
        helper._wave_start_turn = turn
        helper._path_cache.clear()
        helper._recent_pos.clear()
        helper._visited_bags.clear()
        helper._best_r.clear()
        helper._last_progress_turn.clear()
        helper._force_center_until.clear()
        helper._loot_blacklist.clear()
        helper._wave_base_angle = None
        helper._mouse_ray_slot.clear()
        helper._last_enemy_seen_turn = -999
    else:
        mv_by_id = {mv.get("mouseId"): mv for mv in (obs.get("moves") or [])}
        for gone_id in (helper._prev_mice_ids - cur_ids):
            mv = mv_by_id.get(gone_id)
            if mv is not None and mv.get("alive") is True and mv.get("reason") not in ("dead", "recalled"):
                helper._evac_this_wave += 1
    helper._prev_alive_count = len(mice)
    helper._prev_mice_ids = cur_ids
    helper._record_deaths_and_ball_hits(obs, cur_ids, turn)
    enemy_near = bool(obs.get("enemy"))
    if not enemy_near and helper.mem.enemies:
        for em in helper.mem.enemies.values():
            ex, ey = int(em["position"][0]), int(em["position"][1])
            if any(abs(ex - int(m["position"][0])) + abs(ey - int(m["position"][1])) <= 22 for m in mice):
                enemy_near = True
                break
    if enemy_near:
        helper._last_enemy_seen_turn = turn

    for m in mice:
        mid = m["id"]
        pos = (int(m["position"][0]), int(m["position"][1]))
        if pos in helper.mem.bags:
            helper._visited_bags.setdefault(mid, set()).add(pos)
            if int((m.get("equipment") or {}).get("belt", 0)) == 0:
                helper._bag_depleted_eq.add(pos)
    if helper._bag_depleted_eq:
        helper._bag_depleted_eq &= set(helper.mem.bags.keys())

    helper._update_balls(obs, turn)
    helper._rebuild_base_penalties(turn)
    if getattr(helper, "adaptive_tactics", False):
        # Shared across mice and waves. Penalize the failed approach as well as
        # the impact tile, so a cached A* route is reconsidered before entry.
        failed = getattr(helper, "_failed_approach", {})
        for cell in list(failed):
            if failed[cell] <= turn:
                del failed[cell]
        if getattr(helper, "_sent_turn", -2) == turn-1:
            for move in obs.get("moves", []):
                if move.get("reason") in ("trap", "dead", "collision"):
                    path = helper.mem.last_cmd_paths.get(move.get("mouseId"), [])
                    steps = max(0, int(move.get("steps", 0)))
                    for cell in path[max(0, steps-2):steps+1]:
                        failed[tuple(cell)] = turn + (6 if move["reason"] == "collision" else 24)
        helper._failed_approach = failed
        for cell, expiry in failed.items():
            helper._set_pen(*cell, 16.0 + expiry-turn)
        for cell, expiry in helper._death_zones.items():
            if expiry > turn:
                helper._set_pen(*cell, 90.0)
    cx, cy, radius = helper._get_center_radius()

    for m in mice:
        mid = m["id"]
        mx, my = int(m["position"][0]), int(m["position"][1])
        dq = helper._recent_pos.setdefault(mid, __import__("collections").deque(maxlen=16))
        dq.append((mx, my))
        r_now = math.hypot(mx - cx, my - cy)
        if r_now < helper._best_r.get(mid, 1e9) - 2.0:
            helper._best_r[mid] = r_now
            helper._last_progress_turn[mid] = turn
        elif mid not in helper._last_progress_turn:
            helper._last_progress_turn[mid] = turn

    return cx, cy, radius, turn


def build_squad_context(helper: PeekConvoyAgent, obs: dict, update_helper: bool = True) -> SquadContext:
    """Compile shared squad macro-options and strict legality masks."""
    if update_helper:
        cx, cy, radius, turn = _prepare_helper(helper, obs)
    else:
        cx, cy, radius = helper._get_center_radius()
        turn = int(obs.get("turnNo", 0))

    mice = (obs.get("mice") or [])[:MAX_MICE]
    if not mice:
        return SquadContext([], [], [], [], [], [], [], False, set(), cx, cy, radius, [], 0.0)

    avg_x = sum(float(m["position"][0]) for m in mice) / len(mice)
    avg_y = sum(float(m["position"][1]) for m in mice) / len(mice)
    base_ang = math.atan2(avg_y - cy, avg_x - cx)

    # Top-6 closest / richest enemies
    all_enemies = list(helper.mem.enemies.values())
    all_enemies.sort(
        key=lambda e: (
            min(abs(int(e["position"][0]) - int(m["position"][0])) + abs(int(e["position"][1]) - int(m["position"][1])) for m in mice),
            -int(e.get("pocket", {}).get("coins", 0)),
        )
    )
    enemies = all_enemies[:MAX_ENEMIES]
    pred_enemies = []
    flank_cells: List[Optional[Tuple[int, int]]] = []
    g = helper._world_grid
    W, H = helper._W, helper._H
    for em in enemies:
        px_e, py_e = helper._predict_enemy_pos(em)
        em_c = dict(em)
        em_c["position"] = [px_e, py_e]
        pred_enemies.append(em_c)
        ef = NAME_TO_DIR.get(em.get("facing", "up"), 0)
        efx, efy = helper.mem.dir_vec(ef)
        chosen_fl = None
        for step_b in (2, 1, 3):
            bx, by = px_e - efx * step_b, py_e - efy * step_b
            if 0 <= bx < W and 0 <= by < H and g[by, bx] == CELL_FLOOR and (bx, by) not in helper._ball_danger:
                chosen_fl = (bx, by)
                break
        if chosen_fl is None:
            lfx, lfy = -efy, efx
            for fx, fy in ((px_e + lfx * 2, py_e + lfy * 2), (px_e - lfx * 2, py_e - lfy * 2)):
                if 0 <= fx < W and 0 <= fy < H and g[fy, fx] == CELL_FLOOR and (fx, fy) not in helper._ball_danger:
                    chosen_fl = (fx, fy)
                    break
        flank_cells.append(chosen_fl)

    # Shared top-8 squad loot candidates
    visited_all: Set[Tuple[int, int]] = set()
    for m in mice:
        visited_all |= helper._visited_bags.get(m["id"], set())

    raw_loot: List[LootCand] = []
    seen_xy: Set[Tuple[int, int]] = set()

    def _add_loot(x: int, y: int, kind: str, amt: int, base_val: float) -> None:
        if (x, y) in seen_xy:
            return
        d_min = 999999
        best_det = 9999.0
        for m in mice:
            mx, my = int(m["position"][0]), int(m["position"][1])
            d = abs(x - mx) + abs(y - my)
            if d < d_min:
                d_min = d
                r_m = math.hypot(mx - cx, my - cy)
                r_i = math.hypot(x - cx, y - cy)
                best_det = d + (r_i - r_m)
        if d_min == 0 or d_min > 55:
            return
        vis = (x, y) in visited_all
        in_b = (
            (x, y) in helper._ball_danger
            or helper._ball_lane_memory.get((x, y), 0) > turn
            or (kind != "cheese" and helper._is_death_zone(x, y, turn))
        )
        roi = base_val / max(2.5, d_min + max(0.0, best_det) * 0.65)
        if vis or in_b:
            roi *= 0.05
        seen_xy.add((x, y))
        raw_loot.append(LootCand(x, y, kind, amt, d_min, best_det, vis, in_b, roi))

    any_low_hp_no_cheese = any(
        int(m.get("hp", 100)) <= 50 and int((m.get("pocket") or {}).get("cheese", 0)) == 0
        for m in mice
    )
    bag_val = 96.0 if any_low_hp_no_cheese else 72.0
    cheese_val = 115.0 if any_low_hp_no_cheese else 52.0
    for (bx, by) in helper.mem.bags:
        _add_loot(bx, by, "bag", 2, bag_val)
    for (kx, ky), amt in helper.mem.coins.items():
        _add_loot(kx, ky, "coin", int(amt), 48.0 * min(3, int(amt)))
    for (kx, ky), amt in helper.mem.cheese.items():
        _add_loot(kx, ky, "cheese", int(amt), cheese_val)
    for (kx, ky) in helper.mem.boots:
        _add_loot(kx, ky, "boots", 1, 55.0)
    for (kx, ky) in helper.mem.belts:
        _add_loot(kx, ky, "belt", 1, 52.0)
    for (kx, ky) in helper.mem.caps:
        _add_loot(kx, ky, "cap", 1, 40.0)
    for (kx, ky) in helper.mem.armors:
        _add_loot(kx, ky, "armor", 1, 34.0)

    raw_loot.sort(key=lambda c: -c.roi)
    loot_cands = raw_loot[:MAX_LOOT]

    # Per-mouse dash options & action masks
    dash_opts: List[Dict[int, Tuple[List[Tuple[int, int]], bool, int]]] = []
    action_mask: List[List[bool]] = []
    threats = helper.mem.build_enemy_dash_threats()
    threat_cells = set(threats.keys())
    turns_left = max(1, helper.mem.max_turns - turn)

    for m in mice:
        mask = [False] * NUM_MACROS
        mask[M_PUSH_CENTER] = True
        mx, my = int(m["position"][0]), int(m["position"][1])
        r_me = math.hypot(mx - cx, my - cy)
        # Ray pushes legal when outside inner convergence zone
        if r_me > radius * 0.20:
            for r_i in range(4):
                mask[M_PUSH_RAY0 + r_i] = True
        coin_capacity = BASE_COIN_CAP + BELT_BONUS * (int(m.get("equipment", {}).get("belt", 0)) > 0)
        can_take_coins = int(m.get("pocket", {}).get("coins", 0)) < coin_capacity
        for l_i, lc in enumerate(loot_cands):
            if lc.kind == "coin" and not can_take_coins:
                continue
            if not lc.visited and not lc.in_ball:
                mask[M_LOOT0 + l_i] = True
        d_map: Dict[int, Tuple[List[Tuple[int, int]], bool, int]] = {}
        for e_i, em in enumerate(enemies):
            res = helper._find_dash_path(m, em, allow_boost=True)
            if res is not None:
                d_map[e_i] = res
                mask[M_DASH0 + e_i] = True
            if flank_cells[e_i] is not None:
                ex, ey = int(em["position"][0]), int(em["position"][1])
                if abs(ex - mx) + abs(ey - my) <= 14:
                    mask[M_FLANK0 + e_i] = True
        mask[M_HEAL_EVADE] = True
        dash_opts.append(d_map)
        action_mask.append(mask)

    total_coins = sum(int(m.get("pocket", {}).get("coins", 0)) for m in mice)
    min_r_frac = min(
        math.hypot(int(m["position"][0]) - cx, int(m["position"][1]) - cy) for m in mice
    ) / max(40.0, radius)
    all_hard_stuck = all(helper.mem.mouse_stuck_turns.get(m["id"], 0) >= 24 for m in mice)
    lone_light = len(mice) == 1 and total_coins <= 1
    recall_legal = (
        0 < len(mice) <= RECALL_MAX_ALIVE
        and (turns_left >= 200 or lone_light)
        and (lone_light or (turn - helper._wave_start_turn) >= 15)
        and (
            all_hard_stuck
            or lone_light
            or (len(mice) == 2 and total_coins <= 1 and min_r_frac >= 0.55)
        )
    )

    return SquadContext(
        mice=mice,
        enemies=enemies,
        pred_enemies=pred_enemies,
        loot_cands=loot_cands,
        dash_opts=dash_opts,
        flank_cells=flank_cells,
        action_mask=action_mask,
        recall_legal=recall_legal,
        threat_cells=threat_cells,
        cx=cx,
        cy=cy,
        radius=radius,
        known_exits=list(helper.mem.exit_cells),
        wave_base_angle=base_ang,
    )


def map_teacher_cmd_to_macros(
    helper: PeekConvoyAgent,
    ctx: SquadContext,
    teacher_cmd: dict,
) -> Tuple[List[int], int]:
    """Convert any heuristic teacher command dict into exact legal (macro_ids[M], recall_flag) labels."""
    if teacher_cmd.get("recall") and ctx.recall_legal:
        return [M_HEAL_EVADE] * len(ctx.mice), 1

    cmd_by_id = {mc["id"]: mc for mc in (teacher_cmd.get("mice") or []) if "id" in mc}
    eid_to_slot = {str(em["id"]): idx for idx, em in enumerate(ctx.enemies)}
    macros: List[int] = []

    for m_idx, m in enumerate(ctx.mice):
        mid = m["id"]
        mask = ctx.action_mask[m_idx]
        mc = cmd_by_id.get(mid)
        if mc is None:
            macros.append(M_HEAL_EVADE)
            continue

        if "heal" in mc or "facing" in mc:
            macros.append(M_HEAL_EVADE)
            continue

        tgt_id = mc.get("target")
        if tgt_id is not None:
            slot = eid_to_slot.get(str(tgt_id))
            if slot is not None and mask[M_DASH0 + slot]:
                macros.append(M_DASH0 + slot)
                continue

        path = mc.get("path") or []
        if not path:
            macros.append(M_HEAL_EVADE)
            continue

        end_x, end_y = int(path[-1][0]), int(path[-1][1])
        mx, my = int(m["position"][0]), int(m["position"][1])

        # Check if heading toward a loot candidate
        best_l = -1
        best_ld = 999999
        for l_i, lc in enumerate(ctx.loot_cands):
            if not mask[M_LOOT0 + l_i]:
                continue
            d_end = abs(lc.x - end_x) + abs(lc.y - end_y)
            d_start = abs(lc.x - mx) + abs(lc.y - my)
            if d_end < d_start and d_end <= 14 and d_end < best_ld:
                best_ld = d_end
                best_l = l_i
        if best_l >= 0 and best_ld <= 6:
            macros.append(M_LOOT0 + best_l)
            continue

        # Check if heading toward a flank cell
        best_f = -1
        best_fd = 999999
        for e_i, fc in enumerate(ctx.flank_cells):
            if fc is None or not mask[M_FLANK0 + e_i]:
                continue
            d_end = abs(fc[0] - end_x) + abs(fc[1] - end_y)
            d_start = abs(fc[0] - mx) + abs(fc[1] - my)
            if d_end < d_start and d_end <= 4 and d_end < best_fd:
                best_fd = d_end
                best_f = e_i
        if best_f >= 0:
            macros.append(M_FLANK0 + best_f)
            continue

        # Otherwise compare straight PUSH_CENTER vs ray angles
        r_end = math.hypot(end_x - ctx.cx, end_y - ctx.cy)
        r_start = math.hypot(mx - ctx.cx, my - ctx.cy)
        if r_end <= r_start + 1.5:
            macros.append(M_PUSH_CENTER)
        else:
            # Sideway detour: pick matching ray angle
            ang_m = math.atan2(end_y - ctx.cy, end_x - ctx.cx) - ctx.wave_base_angle
            ang_m = math.atan2(math.sin(ang_m), math.cos(ang_m))
            best_r_idx = min(range(4), key=lambda k: abs(RAY_ANGLES[k] - ang_m))
            if mask[M_PUSH_RAY0 + best_r_idx]:
                macros.append(M_PUSH_RAY0 + best_r_idx)
            else:
                macros.append(M_PUSH_CENTER)

    return macros, 0


def _far_wave_reset(helper, obs, ctx):
    """One optional reroll per round, only for a distant, cargo-free squad."""
    round_id, turn = obs["roundId"], obs["turnNo"]
    wave = (round_id, helper._wave_start_turn)
    if any(m.get("pocket", {}).get("coins", 0) for m in ctx.mice):
        return None
    if getattr(helper, "_reroll_wave", None) != wave:
        if (getattr(helper, "_reroll_round", None) == round_id or ctx.known_exits
                or helper.mem.max_turns-turn < 200
                or min(math.hypot(m["position"][0]-ctx.cx, m["position"][1]-ctx.cy) for m in ctx.mice) < 500):
            return None
    if len(ctx.mice) <= RECALL_MAX_ALIVE:
        helper._reroll_round, helper._reroll_wave = round_id, wave
        return {"roundId":round_id, "turnNo":turn, "recall":True, "mice":[]}
    hazards = {p for p,(kind,active) in helper.mem.traps.items() if kind=="hatch" and turn>=active}
    hazards.update(helper._ball_danger)
    moves = []
    for m in ctx.mice:
        start = tuple(m["position"])
        for goal in sorted(hazards,key=lambda p:abs(p[0]-start[0])+abs(p[1]-start[1])):
            if abs(goal[0]-start[0])+abs(goal[1]-start[1]) > 24:
                break
            route = helper._local_bfs_path(start,goal,24,allow_own_spawn=helper._is_in_own_spawn(*start,turn),
                                           avoid_danger=False,avoid_hatches=False)
            if route is not None:
                moves.append({"id":m["id"], "path":[list(c) for c in route[:mouse_speed(m)]]})
                break
    if len(moves) != len(ctx.mice):
        return None
    helper._reroll_round, helper._reroll_wave = round_id, wave
    return {"roundId":round_id,"turnNo":turn,"mice":moves}


def decode_squad_actions(
    helper: PeekConvoyAgent,
    obs: dict,
    ctx: SquadContext,
    macro_ids: List[int],
    do_recall: bool,
) -> dict:
    """Decode [M] macro decisions + team recall into 100% legal Ball-6 safe server commands."""
    round_id = obs.get("roundId", "")
    turn = int(obs.get("turnNo", 0))
    if not ctx.mice:
        return {"roundId": round_id, "turnNo": turn, "mice": []}
    adaptive = getattr(helper, "adaptive_tactics", False)
    if adaptive:
        reroll = _far_wave_reset(helper, obs, ctx)
        if reroll is not None:
            helper.mem.last_cmd_paths = {m["id"]:m["path"] for m in reroll["mice"]}
            helper._sent_turn = turn
            return reroll
    all_hard_stuck = all(helper.mem.mouse_stuck_turns.get(m["id"], 0) >= 24 for m in ctx.mice)
    if (do_recall or all_hard_stuck) and ctx.recall_legal:
        return {"roundId": round_id, "turnNo": turn, "recall": True, "mice": []}

    cmds_by_id: Dict[str, dict] = {}
    reserved_ends: Set[Tuple[int, int]] = set()
    decided: Set[str] = set()
    starts = {m["id"]: tuple(m["position"]) for m in ctx.mice}
    # Dashes resolve before regular movement, with all walking allies still at their starts.
    occupied = set(starts.values())
    enemy_cells = {tuple(e["position"]) for e in (obs.get("enemy") or []) if e.get("position")}
    swept = set(enemy_cells)

    def unsafe(cell):
        trap = helper.mem.traps.get(cell)
        return (cell in helper._ball_danger or helper._death_zones.get(cell, 0) > turn
                or (trap is not None and trap[0] == "hatch" and turn >= trap[1]))

    if getattr(helper, "policy_focus_fire", False):
        visible = {e["id"]: e for e in (obs.get("enemy") or [])}
        macro_ids = coordinate_finish(ctx, macro_ids, visible, unsafe, M_DASH0, M_FLANK0, M_HEAL_EVADE,
                                     allow_duel=getattr(helper, "policy_duel", False))

    # Priority 1: Execute dashes and heals first (highest precedence in phases 3-5)
    for idx, (m, mac) in enumerate(zip(ctx.mice, macro_ids)):
        mid = m["id"]
        mx, my = int(m["position"][0]), int(m["position"][1])
        hp = int(m.get("hp", 100))
        cheese = int(m.get("pocket", {}).get("cheese", 0))
        coins_p1 = int(m.get("pocket", {}).get("coins", 0))
        needs_heal = mac == M_HEAL_EVADE or hp <= 50 or (coins_p1 >= 3 and hp <= 75)
        if needs_heal and hp < 100 and cheese and not unsafe((mx, my)):
            cmds_by_id[mid] = {"id": mid, "heal": 2 if hp <= 45 and cheese >= 2 else 1}
            reserved_ends.add((mx, my))
            decided.add(mid)
            continue
        if adaptive and coins_p1 < 3 and hp > 50:
            finishers = []
            for slot, (path, boost, damage) in ctx.dash_opts[idx].items():
                enemy = ctx.enemies[slot]
                stop = path[-2] if len(path)>1 else (mx,my)
                if (enemy.get("equipment", {}).get("armor",0) or damage < enemy.get("hp",100)
                        or stop in reserved_ends or any(unsafe(c) for c in path)
                        or stop in ctx.threat_cells):
                    continue
                if boost and not boost_worth_it(m, enemy, is_kill=True):
                    continue
                finishers.append((boost, len(path), slot))
            if finishers:
                mac = M_DASH0 + min(finishers)[2]
        if M_DASH0 <= mac < M_FLANK0:
            e_i = mac - M_DASH0
            res = ctx.dash_opts[idx].get(e_i)
            if res is not None:
                dpath, used_boost, raw_dmg = res
                boost_ok = True
                if used_boost:
                    enemy = ctx.enemies[e_i]
                    has_armor = bool((enemy.get("equipment") or {}).get("armor", 0))
                    solo_kill = (not has_armor) and (raw_dmg >= int(enemy.get("hp", 100)))
                    joint_attack = sum(1 for j in range(len(ctx.mice)) if macro_ids[j] == M_DASH0 + e_i) >= 2
                    boost_ok = (solo_kill or joint_attack) and boost_worth_it(m, enemy, is_kill=True)
                stop_c = dpath[-2] if len(dpath) >= 2 else (mx, my)
                if boost_ok and stop_c not in reserved_ends and (stop_c == (mx,my) or stop_c not in occupied) and not any(unsafe(cell) for cell in dpath):
                    mc: Dict[str, Any] = {
                        "id": mid,
                        "target": str(ctx.enemies[e_i]["id"]),
                        "path": [[px, py] for px, py in dpath],
                    }
                    if used_boost:
                        mc["boost"] = True
                    cmds_by_id[mid] = mc
                    swept.update(dpath[:-1])
                    reserved_ends.add(stop_c)
                    decided.add(mid)

    # Priority 2: Healthy/equipped mice break fog first; fragile low-HP mice follow cleared floor.
    order = sorted(
        [i for i in range(len(ctx.mice)) if ctx.mice[i]["id"] not in decided],
        key=lambda i: (
            1 if (
                int(ctx.mice[i].get("hp", 100)) <= 50
                and int((ctx.mice[i].get("equipment") or {}).get("cap", 0)) == 0
                and int((ctx.mice[i].get("pocket") or {}).get("cheese", 0)) == 0
            ) else 0,
            -int(ctx.mice[i].get("pocket", {}).get("coins", 0)),
            math.hypot(int(ctx.mice[i]["position"][0]) - ctx.cx, int(ctx.mice[i]["position"][1]) - ctx.cy),
        ),
    )

    # Reserve unprocessed allies too: a heal, blocked route or peek may leave them standing.
    reserved_ends.update(starts[ctx.mice[i]["id"]] for i in order)
    anchor = None
    ally_pen = min(0.04, float(helper._p("ally_path_penalty")))
    roles = helper._assign_convoy_roles(ctx.mice, (ctx.cx, ctx.cy))
    quiet_turns = turn - getattr(helper, "_last_enemy_seen_turn", -999)
    allow_quiet_explore = bool(getattr(helper, "quiet_explore", True)) and quiet_turns >= 10
    claimed_search: Set[Tuple[int, int]] = set()
    for idx in order:
        m = ctx.mice[idx]
        mac = macro_ids[idx]
        mid = m["id"]
        reserved_ends.discard(starts[mid])
        # A wall, trap or interrupted action can stop either mouse at any prefix.
        blocked = (occupied - {starts[mid]}) | reserved_ends | swept
        role = roles.get(mid, "vanguard")
        dq = helper._recent_pos.get(mid)
        if dq and len(dq) >= 10 and len(set(dq)) <= 4:
            mac = M_PUSH_CENTER
            helper._path_cache.pop(mid, None)
        mx, my = int(m["position"][0]), int(m["position"][1])
        hp = int(m.get("hp", 100))
        spd = mouse_speed(m)
        coins = int(m.get("pocket", {}).get("coins", 0))
        has_cap = int((m.get("equipment") or {}).get("cap", 0)) > 0
        hp_low_no_cap = (hp <= 50 and not has_cap)
        in_spawn = helper._is_in_own_spawn(mx, my, turn)
        r_me = math.hypot(mx - ctx.cx, my - ctx.cy)
        soft_outer_r = min(ctx.radius - 18.0, helper._best_r.get(mid, r_me) + 22.0) if r_me < ctx.radius - 22.0 else 0.0
        uk_override = 1.22 if (role == "carrier" and coins >= 2) else 0.0
        if hp_low_no_cap and int(m.get("pocket", {}).get("cheese", 0)) == 0:
            uk_override = max(uk_override, 1.28)

        if ctx.known_exits:
            target_goal = min(
                ctx.known_exits,
                key=lambda p: (abs(p[0] - mx) + abs(p[1] - my), math.hypot(p[0] - mx, p[1] - my)),
            )
        elif r_me <= 28.0 or (0 <= ctx.cx < helper._W and 0 <= ctx.cy < helper._H and helper._world_grid[ctx.cy, ctx.cx] in (CELL_FLOOR, CELL_WALL)):
            target_goal = helper._find_center_search_target(mx, my, ctx.cx, ctx.cy, ctx.radius, claimed_search)
        else:
            target_goal = (ctx.cx, ctx.cy)

        full_path: List[Tuple[int, int]] = []

        if hp <= 50 and int(m.get("pocket", {}).get("cheese", 0)) == 0 and mac < M_DASH0:
            cheese_cands = [
                lc for lc in ctx.loot_cands
                if lc.kind in ("cheese", "bag") and not lc.visited and not lc.in_ball
                and abs(lc.x - mx) + abs(lc.y - my) <= 18
            ]
            if cheese_cands:
                lc0 = min(cheese_cands, key=lambda c: (0 if c.kind == "cheese" else 1, abs(c.x - mx) + abs(c.y - my)))
                full_path = helper._local_bfs_path(
                    (mx, my), (lc0.x, lc0.y), max_steps=24,
                    allow_own_spawn=in_spawn, avoid_danger=True,
                    avoid_hatches=True, allow_unknown=True,
                ) or []
        if not full_path and M_LOOT0 <= mac < M_DASH0:
            l_i = mac - M_LOOT0
            if l_i < len(ctx.loot_cands):
                lc = ctx.loot_cands[l_i]
                full_path = helper._local_bfs_path(
                    (mx, my), (lc.x, lc.y), max_steps=min(75, lc.dist + 20),
                    allow_own_spawn=in_spawn, avoid_danger=True,
                    avoid_hatches=True, allow_unknown=True,
                ) or []
        elif M_FLANK0 <= mac < M_HEAL_EVADE:
            e_i = mac - M_FLANK0
            if e_i < len(ctx.flank_cells) and ctx.flank_cells[e_i] is not None:
                fx, fy = ctx.flank_cells[e_i]
                full_path = helper._local_bfs_path(
                    (mx, my), (fx, fy), max_steps=20,
                    allow_own_spawn=in_spawn, avoid_danger=True,
                    avoid_hatches=True, allow_unknown=True,
                ) or []
        elif M_PUSH_RAY0 <= mac < M_LOOT0:
            ang = ctx.wave_base_angle + RAY_ANGLES[mac - M_PUSH_RAY0]
            r_tgt = max(ctx.radius * 0.12, r_me - 68.0)
            gx = max(2, min(helper._W - 3, int(round(ctx.cx + math.cos(ang) * r_tgt))))
            gy = max(2, min(helper._H - 3, int(round(ctx.cy + math.sin(ang) * r_tgt))))
            if helper._world_grid[gy, gx] not in (CELL_WALL, CELL_SPAWN):
                full_path = helper._plan_freespace(
                    mid, (mx, my), (gx, gy),
                    allow_own_spawn=in_spawn,
                    center=(float(ctx.cx), float(ctx.cy)),
                    radius=ctx.radius,
                    hp_low_no_cap=hp_low_no_cap,
                    soft_outer_r=soft_outer_r,
                )

        if mac == M_HEAL_EVADE and not full_path and not in_spawn and not unsafe((mx,my)):
            # Safe evade off ball or enemy threat
            if (mx, my) in helper._ball_danger or (mx, my) in ctx.threat_cells:
                for dx, dy in DIR_VEC:
                    nx, ny = mx + dx, my + dy
                    if 0 <= nx < helper._W and 0 <= ny < helper._H:
                        c = helper._world_grid[ny, nx]
                        if c != CELL_WALL and (c != CELL_SPAWN or in_spawn):
                            if (nx, ny) not in helper._ball_danger and (nx, ny) not in ctx.threat_cells and (nx, ny) not in reserved_ends:
                                full_path = [(nx, ny)]
                                break
            # Otherwise fall through to center/exit navigation instead of standing idle.

        if not full_path:
            full_path = helper._plan_freespace(
                mid, (mx, my), target_goal,
                allow_own_spawn=in_spawn,
                center=(float(ctx.cx), float(ctx.cy)),
                radius=ctx.radius,
                hp_low_no_cap=hp_low_no_cap,
                soft_outer_r=soft_outer_r,
                unknown_cost_override=uk_override,
            )

        # Follow the leading walker through the same corridor when a macro would split the pack.
        # Keep emergency escape, attacks, and an immediately reachable exit available.
        proposed = full_path[min(len(full_path), spd) - 1] if full_path else (mx, my)
        eff_pack_r = 16 if (allow_quiet_explore and coins < 4 and role != "carrier") else PACK_RADIUS
        if (anchor is not None and coins < 4 and distance(proposed, anchor) > eff_pack_r
                and not in_spawn and not unsafe((mx, my)) and (mx, my) not in ctx.threat_cells
                and mac < M_DASH0 and distance((mx, my), anchor) > eff_pack_r
                and proposed not in ctx.known_exits):
            regroup = helper._local_bfs_path(
                (mx, my), anchor, max_steps=min(75, distance((mx, my), anchor) + 18),
                allow_own_spawn=False, avoid_danger=True, avoid_hatches=True, allow_unknown=True,
            )
            if regroup and len(regroup) > 3:
                full_path = regroup[:-3]

        est_end = full_path[min(len(full_path), spd) - 1] if full_path else (mx, my)
        pref_vec = helper._choose_peek_facing(est_end[0], est_end[1], ctx.cx, ctx.cy, ctx.pred_enemies)
        spawn_phase = (turn - helper._wave_start_turn) <= 20 or in_spawn
        carrier_avoid = ctx.threat_cells if (coins >= 4 or spawn_phase or (role == "carrier" and coins >= 2)) else None
        if not carrier_avoid and ctx.pred_enemies:
            near_e = min(
                ctx.pred_enemies,
                key=lambda e: abs(int(e["position"][0]) - est_end[0]) + abs(int(e["position"][1]) - est_end[1]),
            )
            dx_e = int(near_e["position"][0]) - est_end[0]
            dy_e = int(near_e["position"][1]) - est_end[1]
            if abs(dx_e) + abs(dy_e) <= 12 and (dx_e != 0 or dy_e != 0):
                pref_vec = ((1 if dx_e > 0 else -1), 0) if abs(dx_e) >= abs(dy_e) else (0, (1 if dy_e > 0 else -1))
        step_path = helper._step_from_path(
            (mx, my), full_path, spd,
            allow_own_spawn=in_spawn,
            reserved_ends=blocked,
            carrier_threat_cells=carrier_avoid,
            prefer_facing_vec=pref_vec,
        )
        if step_path and pref_vec is not None:
            step_path = helper._apply_free_l_corner_swap((mx, my), step_path, pref_vec, in_spawn)

        # Final check includes corner swaps, cached routes, and emergency sidesteps.
        for j, cell in enumerate(step_path):
            if unsafe(cell) or cell in blocked:
                step_path = step_path[:j]
                helper._path_cache.pop(mid, None)
                break
        while step_path and step_path[-1] in reserved_ends:
            step_path.pop()
        if not step_path and full_path and not unsafe((mx, my)):
            # Route around allies along known floor. Preserve the original move budget.
            goal = full_path[min(len(full_path), spd) - 1]
            seen = {(mx, my)}
            wave = [((mx, my), [])]
            best = (distance((mx, my), goal), 0)
            for _ in range(spd):
                following = []
                for (x, y), prefix in wave:
                    for dx, dy in DIR_VEC:
                        q = (x + dx, y + dy)
                        if (q in seen or q in blocked or unsafe(q)
                                or not (0 <= q[0] < helper._W and 0 <= q[1] < helper._H)
                                or helper._world_grid[q[1], q[0]] not in (CELL_FLOOR, CELL_EXIT)
                                or (carrier_avoid and q in carrier_avoid)):
                            continue
                        seen.add(q)
                        path = prefix + [q]
                        following.append((q, path))
                        cost = (distance(q, goal), len(path))
                        if cost < best:
                            best, step_path = cost, path
                wave = following
        if not step_path and (unsafe((mx,my)) or in_spawn):
            options = [(mx+dx,my+dy) for dx,dy in DIR_VEC]
            safe = [(x,y) for x,y in options if 0 <= x < helper._W and 0 <= y < helper._H
                    and helper._world_grid[y,x] in (CELL_FLOOR,CELL_EXIT)
                    and not unsafe((x,y)) and (x,y) not in blocked and (x,y) not in ctx.threat_cells]
            if safe:
                step_path = [min(safe,key=lambda q: (q in helper.mem.current_spawn_zone,
                                 abs(q[0]-target_goal[0])+abs(q[1]-target_goal[1])))]
        if step_path:
            cmds_by_id[mid] = {"id": mid, "path": [[px, py] for px, py in step_path]}
            swept.update(step_path)
            reserved_ends.add(step_path[-1])
            if anchor is None:
                anchor = step_path[-1]
            if ally_pen > 0.0:
                for px, py in full_path[:20]:
                    if 0 <= px < helper._W and 0 <= py < helper._H and helper._world_pen[py, px] < 10.0:
                        if helper._world_pen[py, px] == 0.0:
                            helper._dirty_pen.append((px, py))
                        helper._world_pen[py, px] += ally_pen
        elif pref_vec is not None:
            for d_idx, dv in enumerate(DIR_VEC):
                if dv == pref_vec:
                    cmds_by_id[mid] = {"id": mid, "facing": DIR_NAMES[d_idx]}
                    break
            reserved_ends.add((mx, my))
        else:
            reserved_ends.add((mx, my))

    if adaptive:
        helper.mem.last_cmd_paths = {mid:cmd["path"] for mid,cmd in cmds_by_id.items() if cmd.get("path")}
        helper._sent_turn = turn
    return {"roundId": round_id, "turnNo": turn, "mice": list(cmds_by_id.values())}
