"""Deterministic synthetic BC episodes for solo combat and item pickup.

The generator deliberately uses :class:`sim.engine.GameEngine` for movement,
visibility, dash validation, damage and pickup resolution.  Scenario placement
only selects existing walkable cells, so generated paths are reachable terrain.
"""
from __future__ import annotations

import argparse
import json
from collections import deque
from copy import deepcopy
import random
from pathlib import Path

import numpy as np

from agents.beam_agent import WaveSyncBeamAgent
from ml.features import MAX_CANDS, MAX_ENEMIES, extract_entity_features
from sim.constants import CELL_FLOOR, CELL_EXIT, DIR_VEC, DIR_NAMES, dash_target_reach
from sim.engine import GameEngine, LootBag, StationaryTrap
from sim.maze_gen import MazeConfig

OUT = Path(__file__).resolve().parent
EPS = 1e-6
EQUIP_VALUE = {"boots": 9.0, "belt": 8.0, "armor": 7.0, "cap": 6.0}


def neighbors(eng, p):
    x, y = p
    for dx, dy in DIR_VEC:
        q = (x + dx, y + dy)
        if 0 <= q[1] < eng.maze.grid.shape[0] and 0 <= q[0] < eng.maze.grid.shape[1]:
            if int(eng.maze.grid[q[1], q[0]]) in (CELL_FLOOR, CELL_EXIT):
                yield q


def path_map(eng, start):
    prev = {start: None}
    q = deque([start])
    while q:
        p = q.popleft()
        for n in neighbors(eng, p):
            if n not in prev:
                prev[n] = p
                q.append(n)
    return prev


def path_to(prev, target):
    if target not in prev:
        return None
    out = []
    p = target
    while prev[p] is not None:
        out.append(p)
        p = prev[p]
    return list(reversed(out))


def make_engine(seed, teams=("hero",), squad_size=1):
    cfg = MazeConfig(radius=28, num_spawns=4, squad_size=squad_size,
                     num_balls=0, max_turns=80, replenish_interval=0,
                     coin_density=0.0, cheese_density=0.0, equip_density=0.0,
                     hatch_density=0.0, teleport_density=0.0)
    return GameEngine(list(teams), cfg, seed=seed, fov_range=40)


def floor_cells(eng):
    return [(x, y) for y in range(eng.maze.grid.shape[0])
            for x in range(eng.maze.grid.shape[1])
            if int(eng.maze.grid[y, x]) in (CELL_FLOOR, CELL_EXIT)]


def policy_inputs(eng):
    obs = dict(eng.get_observation("hero"))
    obs.pop("_simMeta", None)
    helper = WaveSyncBeamAgent()
    helper.mem.update(obs)
    mouse = obs["mice"][0]
    cands = helper._gather_candidates_for_mouse(mouse, set(), helper.mem.get_frontiers(26))[:MAX_CANDS]
    enemies = list(helper.mem.enemies.values())[:MAX_ENEMIES]
    flags = [not mouse["dashCooldown"] and not e["immunityTurns"] and mouse["id"] in e["seenBy"]
             and sum(abs(a - b) for a, b in zip(mouse["position"], e["position"])) <= dash_target_reach(mouse) for e in enemies]
    return extract_entity_features(helper.mem, mouse, [mouse], cands, enemies, flags), cands, enemies


def combat_episode(seed, label):
    eng = make_engine(seed, ("hero", "foe"), 1)
    pairs = [(p, n) for p in floor_cells(eng) if p not in eng._exit_set
             for n in neighbors(eng, p) if n not in eng._exit_set]
    p, target_p = random.Random(seed).choice(pairs)
    attacker = eng.teams["hero"].mice[0]
    target = eng.teams["foe"].mice[0]
    attacker.x, attacker.y, attacker.in_spawn = *p, False
    target.x, target.y, target.in_spawn = *target_p, False
    direction = DIR_VEC.index((target_p[0] - p[0], target_p[1] - p[1]))
    attacker.facing = direction
    target.facing = direction
    target.hp = 40
    dash = {"id": attacker.id, "target": target.id, "path": [list(target_p)]}
    response = []
    if label == "bad_attack":
        attacker.facing = (direction + 1) % 4
        expert = {"id": attacker.id, "facing": DIR_NAMES[direction]}
    elif label == "dangerous_attack":
        attacker.hp, attacker.cheese = 15, 1
        target.armor = 1
        target.facing = (direction + 2) % 4
        response = [{"id": target.id, "target": attacker.id, "path": [list(p)]}]
        expert = {"id": attacker.id, "heal": 1}
    else:
        expert = dash
    eng._recompute_observations()
    feats, _, foes = policy_inputs(eng)
    if label == "safe_attack":
        action = MAX_CANDS + next(i for i, foe in enumerate(foes) if foe["id"] == target.id)
    elif label == "bad_attack":
        if not foes:  # Hidden threats do not produce supervised turn labels.
            return None
        action = MAX_CANDS + MAX_ENEMIES + direction
    else:
        action = MAX_CANDS + MAX_ENEMIES + 4

    alternative = deepcopy(eng) if expert != dash else None
    eng.step({"hero": {"mice": [dash]}, "foe": {"mice": response}})
    move = eng.teams["hero"].last_moves[0]
    expert_alive = attacker.alive
    if alternative is not None:
        alternative.step({"hero": {"mice": [expert]}, "foe": {"mice": response}})
        expert_alive = alternative.teams["hero"].mice[0].alive
    if label == "dangerous_attack":
        assert move["completed"] and not attacker.alive and expert_alive
    if label == "safe_attack":
        assert not target.alive and attacker.alive
    row = dict(kind="combat", seed=seed, label=label, start=p, target=target_p,
               attack=dash, expert=expert, move=move, attack_survived=attacker.alive,
               expert_survived=expert_alive, attack_kill=not target.alive)
    return row, feats, action


def pickup_episode(seed):
    eng = make_engine(seed)
    m = eng.teams["hero"].mice[0]
    rng = random.Random(seed)
    start = rng.choice([p for p in floor_cells(eng) if p not in eng._exit_set])
    m.x, m.y, m.in_spawn = *start, False
    prev = path_map(eng, start)
    candidates = []
    # Vary the distance/value assignment deterministically across seeds so the
    # utility policy produces a non-degenerate mix of expert choices.
    attrs = list(EQUIP_VALUE)
    shift = seed % len(attrs)
    attrs = attrs[shift:] + attrs[:shift]
    reachable = sorted((p for p in prev if p not in eng._exit_set and p != start),
                       key=lambda q: (len(path_to(prev, q)), q))
    slots = [min(len(reachable) - 1, 2), min(len(reachable) - 1, 8),
             min(len(reachable) - 1, 16), min(len(reachable) - 1, 28)]
    for i, attr in enumerate(attrs):
        value = EQUIP_VALUE[attr]
        # Select reachable cells at distinct distances, and place ground loot.
        used = {tuple(c["position"]) for c in candidates}
        target = next(p for p in (reachable[slots[i]:] + reachable[:slots[i]]) if p not in used)
        getattr(eng, {"boots": "boots", "belt": "belts", "armor": "armors", "cap": "caps"}[attr]).add(target)
        dist = len(path_to(prev, target))
        prob = 1.0  # No opponents in these controlled pickups.
        pickup_delay = 1
        turns = (dist + m.speed - 1) // m.speed + pickup_delay
        utility = value * prob / (dist + turns + EPS)
        candidates.append({"item": attr, "position": list(target), "distance": dist,
                           "value": value, "probability": prob, "utility": utility, "turns": turns})
    eng._recompute_observations()
    feats, cands, _ = policy_inputs(eng)
    index_by_pos = {(c.x, c.y, c.kind): i for i,c in enumerate(cands)}
    visible = [c for c in candidates if (*c["position"], c["item"]) in index_by_pos]
    if not visible:
        return None
    chosen = max(visible, key=lambda c: c["utility"])
    action = index_by_pos[(*chosen["position"], chosen["item"])]
    route = path_to(prev, tuple(chosen["position"]))
    picked = []
    while route:
        chunk, route = route[:m.speed], route[m.speed:]
        eng.step({"hero": {"mice": [{"id": m.id, "path": [list(p) for p in chunk]}]}})
        picked.append(eng.teams["hero"].step_equip_picked.copy())
    if not m.to_dto()["equipment"].get(chosen["item"]):
        return None
    return dict(kind="pickup", seed=seed, label="pickup", start=start, candidates=visible,
                chosen=chosen, picked_events=picked, equipment_after=m.to_dto()["equipment"]), feats, action


def resource_episode(seed, resource):
    eng = make_engine(seed); m = eng.teams["hero"].mice[0]; rng = random.Random(seed)
    start = rng.choice([p for p in floor_cells(eng) if p not in eng._exit_set]); m.x, m.y, m.in_spawn = *start, False
    prev = path_map(eng, start)
    target = next(p for p in sorted(prev, key=lambda q: (len(path_to(prev, q)), q)) if p != start and p not in eng._exit_set and len(path_to(prev, p)) >= 2)
    if resource == "coins": eng.coins[target] = 3
    elif resource == "cheese": eng.cheese[target] = 1
    else: eng.bags[target] = LootBag(*target, coins=2, cheese=1)
    eng._recompute_observations(); feats, cands, _ = policy_inputs(eng)
    kind = {"coins":"coin", "cheese":"cheese", "bag":"bag"}[resource]
    matches = [i for i,c in enumerate(cands) if c.kind == kind and (c.x,c.y) == target]
    if not matches: return None
    route = path_to(prev, target)
    while route:
        chunk, route = route[:m.speed], route[m.speed:]
        eng.step({"hero":{"mice":[{"id":m.id,"path":[list(p) for p in chunk]}]}})
    dto = m.to_dto(); acquired = (dto["pocket"]["coins"] >= 3 if resource == "coins" else dto["pocket"]["cheese"] >= 1 if resource == "cheese" else dto["pocket"]["coins"] >= 2 and dto["pocket"]["cheese"] >= 1)
    if not acquired: return None
    return dict(kind="pickup", seed=seed, label=f"pickup_{resource}", start=start, target=target, resource=resource, acquired=True, pocket=dto["pocket"]), feats, matches[0]


def delivery_episode(seed):
    eng = make_engine(seed); m = eng.teams["hero"].mice[0]
    rough = path_map(eng, next(iter(eng._exit_set)))
    start = min((p for p in floor_cells(eng) if p not in eng._exit_set), key=lambda p: len(path_to(rough,p) or [999999]))
    m.x, m.y, m.in_spawn = *start, False; eng.coins[start] = 4
    eng.turn_no = 5
    eng._recompute_observations(); feats, _, _ = policy_inputs(eng)
    eng.step({"hero":{"mice":[{"id":m.id,"path":[]}]}}); prev = path_map(eng, start)
    exit_cell = min(eng._exit_set, key=lambda p: len(path_to(prev,p) or [999999])); route = path_to(prev, exit_cell)
    if route is None: return None
    eng._recompute_observations(); move_feats, move_cands, _ = policy_inputs(eng)
    next_cell = route[min(len(route)-1, m.speed-1)]
    move_matches = [i for i,c in enumerate(move_cands) if (c.x,c.y) == next_cell]
    while route:
        chunk, route = route[:m.speed], route[m.speed:]
        eng.step({"hero":{"mice":[{"id":m.id,"path":[list(p) for p in chunk]}]}})
    score = eng.teams["hero"].score
    if score < 60: return None
    return dict(kind="delivery", seed=seed, label="pickup_to_evac", start=start, exit=exit_cell, delivered_coins=4, score=score, delivered=True), move_feats, (move_matches[0] if move_matches else 42)


def guarded_loot_episode(seed):
    eng = make_engine(seed); m = eng.teams["hero"].mice[0]; rng = random.Random(seed); start = rng.choice([p for p in floor_cells(eng) if p not in eng._exit_set]); m.x,m.y,m.in_spawn = *start,False
    prev = path_map(eng,start); cells = [p for p in sorted(prev,key=lambda q:len(path_to(prev,q))) if p != start and p not in eng._exit_set]; direct,safe = cells[min(5,len(cells)-1)],cells[min(12,len(cells)-1)]
    eng.boots.add(direct); eng.belts.add(safe); eng.stationary_traps[direct] = StationaryTrap(*direct,"hatch",0); eng._recompute_observations(); feats,cands,_ = policy_inputs(eng)
    matches = [i for i,c in enumerate(cands) if c.kind == "belt" and (c.x,c.y) == safe]
    if not matches: return None
    route=path_to(prev,safe); hp=m.hp
    while route:
        chunk,route=route[:m.speed],route[m.speed:]; eng.step({"hero":{"mice":[{"id":m.id,"path":[list(p) for p in chunk]}]}})
    if not m.belt or m.hp != hp: return None
    return dict(kind="pickup",seed=seed,label="guarded_loot_detour",start=start,direct=direct,safe=safe,trap_crossed=False,hp_after=m.hp,chosen="belt",acquired=True),feats,matches[0]


def generate(n=16, seed_start=36000):
    rows = []
    for seed in range(seed_start, seed_start + n):
        for label in ("safe_attack", "bad_attack", "dangerous_attack"):
            rows.append(combat_episode(seed, label))
        rows.append(pickup_episode(seed))
        for resource in ("coins", "cheese", "bag"):
            rows.append(resource_episode(seed + 100000, resource))
        rows.append(delivery_episode(seed + 200000))
        rows.append(guarded_loot_episode(seed + 300000))
    return [row for row in rows if row is not None]


def write_npz(samples, path):
    actions = np.asarray([idx for _, _, idx in samples], dtype=np.int64)
    keys = samples[0][1]
    batch = {key: np.stack([feats[key] for _, feats, _ in samples]) for key in keys}
    assert batch["action_mask"][np.arange(len(actions)), actions].all()
    bad_actions = []
    for (row, feats, expert_action) in samples:
        legal = np.flatnonzero(feats["action_mask"])
        if row["kind"] == "pickup":
            choices = [int(x) for x in legal if int(x) != int(expert_action)]
        elif row["label"] == "dangerous_attack":
            # Tempting enemy dash instead of the expert heal/defend action.
            choices = [int(x) for x in legal if MAX_CANDS <= int(x) < MAX_CANDS + MAX_ENEMIES]
        else:
            choices = [int(x) for x in legal if int(x) != int(expert_action)]
        bad_actions.append(choices[0] if choices else -1)
    np.savez_compressed(path, **batch, action=actions,
                        bad_action=np.asarray(bad_actions, dtype=np.int64),
                        seed=np.asarray([int(row["seed"]) for row, _, _ in samples], dtype=np.int64),
                        scenario=np.array([row["label"] for row, _, _ in samples]),
                        group=np.array([row["kind"] for row, _, _ in samples]))



if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--out", type=Path, default=OUT / "pilot.jsonl")
    ap.add_argument("--npz", type=Path, default=None)
    ap.add_argument("--seed-start", type=int, default=36000)
    args = ap.parse_args()
    samples = generate(args.n, args.seed_start)
    rows = [row for row, _, _ in samples]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n")
    if args.npz:
        write_npz(samples, args.npz)
    print(json.dumps({"rows": len(rows), "combat": sum(r["kind"] == "combat" for r in rows),
                      "pickup": sum(r["kind"] == "pickup" for r in rows), "out": str(args.out)}))
