"""One learned choice among complete, compatible squads of actions."""
from __future__ import annotations

from collections import Counter, deque
import random
import zlib

import numpy as np
import torch
from torch import nn

from agents.beam_agent import MacroCandidate, WaveSyncBeamAgent
from ml.features import MAX_ALLIES, MAX_CANDS, MAX_ENEMIES, NUM_ACTIONS
from ml.model import DatsTransformerPolicy
from ml.train_ppo import _decode_team_cmd, _movement_context
from ml.train_ppo_cuda import _fast_extract_team
from sim.constants import CELL_EXIT, CELL_FLOOR, CELL_SPAWN

WAIT = NUM_ACTIONS - 1
PLAN_SIZE = 12
FIELDS = ("ego", "global", "allies", "ally_mask", "enemies", "enemy_mask",
          "cands", "cand_mask", "action_mask")


class JointPlanPolicy(nn.Module):
    def __init__(self, encoder: DatsTransformerPolicy):
        super().__init__()
        self.encoder = encoder.requires_grad_(False)
        self.action = nn.Embedding(NUM_ACTIONS, 32)
        self.member = nn.Linear(2 * encoder.d_model + 32 + 3, 96)
        self.interactions = nn.TransformerEncoderLayer(
            96, 4, dim_feedforward=192, batch_first=True, dropout=0.
        )
        self.score = nn.Linear(96, 1)
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)

    def encode(self, features, active):
        batch, mice = active.shape
        self.encoder.eval()
        with torch.no_grad():
            base, context = self.encoder(*(f[active] for f in features), return_context=True)
            base = base.log_softmax(-1)
            context_all = context.new_zeros(batch, mice, context.shape[-1])
            context_all[active] = context
            base_all = base.new_zeros(batch, mice, NUM_ACTIONS)
            base_all[active] = base
        return base_all, context_all

    def forward(self, features, actions, endpoints, active, feasible):
        return self.score_encoded(*self.encode(features, active), actions, endpoints, active, feasible)

    def score_encoded(self, base_all, context_all, actions, endpoints, active, feasible):
        batch, mice = active.shape
        prior = base_all[:, None, :, :].expand(-1, actions.shape[1], -1, -1)
        prior = prior.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        valid = active[:, None, :].expand_as(actions)
        members = torch.cat((context_all[:, None].expand(-1, actions.shape[1], -1, -1),
                             self.action(actions), endpoints), dim=-1)
        tokens = self.member(members).flatten(0, 1)
        hidden = self.interactions(tokens, src_key_padding_mask=~valid.flatten(0, 1))
        hidden = hidden.reshape(batch, actions.shape[1], mice, -1)
        size = active.sum(-1, keepdim=True)
        team = (hidden * valid.unsqueeze(-1)).sum(dim=2) / size.unsqueeze(-1)
        logits = self.score(team).squeeze(-1) + (prior * valid).sum(-1) / size.sqrt()
        return logits.masked_fill(~feasible, -1e9)


def option_pool(helper, obs, mice, features, candidates, enemies, escapes=None):
    """Compile legal command options before scoring any whole-team plan."""
    starts = {tuple(m["position"]) for m in mice}
    movement_context = _movement_context(helper)
    pool = []
    for mouse, feature, choices in zip(mice, features, candidates):
        start = tuple(mouse["position"])
        mask = feature["action_mask"]
        legal = [i for i in range(len(choices)) if mask[i]][:5]
        for kind in ("exit", "coin", "bag", "frontier"):
            match = next((i for i, c in enumerate(choices) if c.kind == kind and mask[i]), None)
            if match is not None and match not in legal:
                legal.append(match)
        extras = [i for i in range(MAX_CANDS, WAIT) if mask[i]
                  and (enemies or i >= MAX_CANDS + MAX_ENEMIES + 4)]
        escape = (escapes or {}).get(mouse["id"])
        if escape and len(choices)-1 not in legal:
            legal.append(len(choices)-1)
        options = []
        seen = set()
        for idx in (*legal, *extras):
            if escape and idx == len(choices)-1:
                command = {"id":mouse["id"], "path":[list(p) for p in escape]}
            else:
                decoded = _decode_team_cmd(helper, obs, [mouse], [idx], [choices], enemies, False,
                                           movement_context=movement_context)["mice"]
                if not decoded:
                    continue
                command = decoded[0]
            is_dash = bool(command.get("target"))
            path = tuple(map(tuple, command.get("path", ())))
            approach = path[:-1] if is_dash else path
            end = approach[-1] if approach else start
            if is_dash and set(approach) & (starts - {start}):
                continue
            signature = (path, command.get("target"), command.get("facing"), command.get("heal"))
            if signature in seen:
                continue
            seen.add(signature)
            options.append((idx, command, end, frozenset(approach) if is_dash else frozenset()))
        pool.append([*options, (WAIT, None, start, frozenset())])
    return pool


def propose_plans(obs, pool, limit, cover_attack=False):
    rng = random.Random(zlib.crc32(f"{obs['roundId']}:{obs['turnNo']}".encode()))
    seen, plans = set(), []
    for attempt in range(limit * 6):
        order = list(range(len(pool)))
        if attempt:
            rng.shuffle(order)
        force_attack = cover_attack and attempt == 1
        attackers = [i for i in order if any(o[1] and o[1].get("target") for o in pool[i])] if force_attack else []
        if attackers:
            order.remove(attackers[0])
            order.insert(0, attackers[0])
        draft = [None] * len(pool)
        ends, dashes = set(), set()
        for i in order:
            choices = [option for option in pool[i]
                       if option[2] not in ends and not option[3] & dashes]
            if attackers and i == attackers[0]:
                choices = [o for o in choices if o[1] and o[1].get("target")]
            if not choices:
                break
            pick = (choices[0] if not attempt else
                    rng.choices(choices, weights=[1.0 / (1 + j * 0.30) for j in range(len(choices))], k=1)[0])
            draft[i] = pick
            ends.add(pick[2])
            dashes.update(pick[3])
        else:
            key = tuple(x[0] for x in draft)
            if key not in seen:
                seen.add(key)
                plans.append(draft)
                if len(plans) == limit:
                    break
    if not plans:
        plans.append([options[-1] for options in pool])
    return plans


def recent_positions(helper, obs, mice):
    stamp = obs["roundId"], obs["turnNo"]
    previous = getattr(helper, "_position_stamp", None)
    if previous != stamp:
        history = getattr(helper, "_position_history", {}) if previous == (stamp[0], stamp[1]-1) else {}
        exited = getattr(helper, "_exited_spawn", set()) if previous and previous[0] == stamp[0] else set()
        helper._exited_spawn = {m["id"] for m in mice if m["id"] in exited or m.get("immunityTurns",0)>0}
        helper._position_history = {m["id"]:history.get(m["id"],deque(maxlen=9)) for m in mice}
        for m in mice:
            helper._position_history[m["id"]].append(tuple(m["position"]))
        helper._position_stamp = stamp
    return [Counter(helper._position_history[m["id"]]) for m in mice]


def escape_paths(helper, obs, mice, visits):
    """Offer a walk on confirmed floor when a mouse has already revisited its cell."""
    paths = {}
    if not any(seen[tuple(m["position"])] >= 2 for m,seen in zip(mice,visits)):
        return paths
    occupied = {tuple(m["position"]) for m in [*mice, *obs.get("enemy", ())]}
    blocked = helper.mem.ball_danger_cells | set(helper.mem.temp_blocked) | helper.mem.forbidden_cells | set(helper.mem.traps)
    for mouse, seen in zip(mice, visits):
        start = tuple(mouse["position"])
        if seen[start] < 2:
            continue
        own_pocket = helper.mem.current_spawn_zone if mouse["id"] not in helper._exited_spawn and start in helper.mem.current_spawn_zone else set()
        queue = deque([(start, [])])
        reached = {start}
        best = None
        while queue:
            pos, path = queue.popleft()
            if len(path) >= mouse["speed"]:
                continue
            for dx, dy in ((0,-1),(1,0),(0,1),(-1,0)):
                nxt = pos[0]+dx, pos[1]+dy
                if nxt in reached or nxt in blocked:
                    continue
                cell = helper.mem.get_cell(*nxt)
                if cell not in (CELL_EXIT, CELL_FLOOR, CELL_SPAWN):
                    continue
                if cell == CELL_SPAWN and not (pos in own_pocket and nxt in own_pocket):
                    continue
                reached.add(nxt)
                route = [*path,nxt]
                queue.append((nxt,route))
                # Movement resolves occupancy at the landing cell. Teammates may cross.
                if nxt in occupied:
                    continue
                rank = (-seen[nxt], nxt not in own_pocket, cell != CELL_SPAWN, -sum(seen[p] for p in route)/len(route),len(route))
                if best is None or rank > best[0]:
                    best = rank, route
        if best and seen[best[1][-1]] < 2:
            paths[mouse["id"]] = best[1]
    return paths


def repeat_penalty(plan, visits):
    cost = 0
    for (_, cmd, end, _), seen in zip(plan, visits):
        if seen[end] < 2:
            continue
        if cmd and (cmd.get("target") or cmd.get("heal")):
            continue

        cost += seen[end] - 1
    return cost


def prepare_turn(helper, obs, limit=PLAN_SIZE, *, audit=None, cover_attack=False, avoid_loops=False):
    observed = obs.get("mice") or []
    visits = recent_positions(helper, obs, observed) if avoid_loops else []
    escapes = {}
    def add_escape(mice, per_mouse):
        escapes.update(escape_paths(helper, obs, mice, visits))
        for m, candidates in zip(mice, per_mouse):
            route = escapes.get(m["id"])
            if route:
                if len(candidates) >= MAX_CANDS:
                    remove = -2 if candidates[-1].kind == "exit" else -1
                    candidates.pop(remove)
                candidates.append(MacroCandidate(*route[-1], "frontier"))
    mice, feats, choices, enemies, _ = _fast_extract_team(helper, obs, augment_candidates=add_escape if avoid_loops else None)
    if not mice:
        return None
    if len(mice) > MAX_ALLIES:
        raise ValueError(f"Joint policy supports at most {MAX_ALLIES} mice")
    pool = option_pool(helper, obs, mice, feats, choices, enemies, escapes)
    plans = propose_plans(obs, pool, limit, cover_attack)
    if avoid_loops:
        costs = [repeat_penalty(p, visits) for p in plans]
        minimum = min(costs)
        plans = [p for p,c in zip(plans,costs) if c == minimum]
    if audit is not None:
        audit["active"] += 1
        audit["contact"] += bool(obs.get("enemy"))
        audit["masked_attack"] += any(f["action_mask"][MAX_CANDS:MAX_CANDS + MAX_ENEMIES].any() for f in feats)
        audit["decoded_attack"] += any(o[1] and o[1].get("target") for options in pool for o in options)
        audit["proposed_attack"] += any(o[1] and o[1].get("target") for plan in plans for o in plan)
    active = np.arange(MAX_ALLIES) < len(mice)
    features = {}
    for key in FIELDS:
        sample = feats[0][key]
        values = np.zeros((MAX_ALLIES, *sample.shape), dtype=sample.dtype)
        values[:len(mice)] = np.stack([f[key] for f in feats])
        features[key] = values
    actions = np.full((limit, MAX_ALLIES), WAIT, dtype=np.int64)
    endpoints = np.zeros((limit, MAX_ALLIES, 3), dtype=np.float32)
    centre = np.mean([m["position"] for m in mice], axis=0)
    feasible = np.arange(limit) < len(plans)
    commands = []
    for i, plan in enumerate(plans):
        for j, (action, command, end, _) in enumerate(plan):
            actions[i, j] = action
            endpoints[i, j, :2] = np.clip((np.asarray(end) - centre) / 32, -4, 4)
            endpoints[i, j, 2] = bool(command and (command.get("path") or command.get("target")))
        commands.append({"roundId": obs["roundId"], "turnNo": obs["turnNo"],
                         "mice": [p[1] for p in plan if p[1] is not None]})
    return dict(features=features, actions=actions, endpoints=endpoints, active=active,
                feasible=feasible), commands


def tensor_batch(rows, device):
    features = [torch.as_tensor(np.stack([r["features"][k] for r in rows]), device=device) for k in FIELDS]
    rest = [torch.as_tensor(np.stack([r[k] for r in rows]), device=device)
            for k in ("actions", "endpoints", "active", "feasible")]
    return features, *rest


def load_joint(path, device, warm_start=False):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    metadata = {k: checkpoint[k] for k in ("d_model", "nhead", "num_layers")}
    encoder = DatsTransformerPolicy(**metadata, dropout=0.)
    model = JointPlanPolicy(encoder).to(device)
    if warm_start:
        model.encoder.load_state_dict(checkpoint["model"])
    else:
        model.load_state_dict(checkpoint["joint_model"])
    return model, metadata


class JointSquadAgent(WaveSyncBeamAgent):
    name = "joint_cmpo_bc"

    def __init__(self, params):
        super().__init__(params)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, _ = load_joint(params["ckpt"], self.device)
        self.model.eval()
        self.cover_attack = bool(params.get("cover_attack"))
        self.avoid_loops = bool(params.get("avoid_loops"))
        self.cuda_search_depth = int(params.get("cuda_search_depth", 4))
        self.cuda_search_width = int(params.get("cuda_search_width", 0))
        self.beam_guard = int(params.get("beam_guard", 0))
        self.fight_model = None
        self.fight_trace = None
        if params.get("fight_model"):
            from experiments.exp_044_fight_value.policy import FightModel
            self.fight_model = FightModel(params["fight_model"])
        self.trace_fights = bool(params.get("trace_fights"))
        self.beam_leaf = params.get("beam_leaf")
        self.stall_recall = bool(params.get("stall_recall", False))
        self.reserve_attack_plies = int(params.get("reserve_attack_plies", 0))
        self.beam_roots = int(params.get("beam_roots", PLAN_SIZE))
        self.audit = None

    @torch.no_grad()
    def act(self, obs):
        self.fight_trace = {} if self.trace_fights else None
        search = self.cuda_search_width and obs.get("enemy") and obs.get("mice")
        prepared = prepare_turn(
            self, obs, limit=self.beam_roots if search else PLAN_SIZE, audit=self.audit,
            cover_attack=self.cover_attack, avoid_loops=self.avoid_loops,
        )
        if prepared is None:
            return {"roundId": obs["roundId"], "turnNo": obs["turnNo"], "mice": []}
        if self.stall_recall:
            from experiments.exp_043_cuda_beam.selector import should_recall
            if should_recall(obs, self.mem):
                self.mem.last_cmd_paths = {}
                if self.audit is not None:
                    self.audit["stall_recalls"] += 1
                return {"roundId": obs["roundId"], "turnNo": obs["turnNo"], "mice": [], "recall": True}
        row, commands = prepared
        logits = self.model(*tensor_batch([row], self.device))[0]
        index = int(logits.argmax().item())
        if search and len(commands) > 1:
            from experiments.exp_043_cuda_beam.selector import choose_plan
            prior = logits[:len(commands)].cpu().numpy()
            index = choose_plan(obs, self.mem, commands, prior, self.cuda_search_width, self.beam_guard, self.audit, self.beam_leaf, self.fight_model, self.fight_trace, depth=self.cuda_search_depth, reserve_plies=self.reserve_attack_plies)
        command = commands[index]
        if self.audit is not None:
            self.audit["selected_attack"] += any(m.get("target") for m in command["mice"])
        self.mem.last_cmd_paths = {m["id"]: m["path"] for m in command["mice"] if m.get("path")}
        return command
