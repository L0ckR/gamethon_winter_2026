"""One-decision group rollouts from identical DatsEscape states."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
import multiprocessing as mp
from pathlib import Path
import random

import numpy as np
import torch
import torch.nn.functional as F

from ml.muon import MatrixMuon
from agents.archetypes import create_agent
from agents.squad_paths import coordinate_paths
from experiments.exp_037_bc_ppo.fit_bc import read_model
from ml.event_reward import GAMMA, EventReward, EventWeights
from ml.features import MAX_CANDS, MAX_ENEMIES
from ml.train_ppo import _decode_team_cmd, _stack_feats_to_gpu
from ml.train_ppo_cuda import _fast_extract_team
from sim.engine import GameEngine
from sim.maze_gen import random_maze_config

OUT = Path(__file__).resolve().parent
PARENT = OUT.parent / "exp_035_bc_combat" / "best.pt"
HERO = "hero"
POLICIES = ("assassin_pack", "center_camper_ganker", "hydra_pack_breakthrough",
            "wave_sync_beam", "greedy_farmer", "tank_survivor")
WEIGHTS = EventWeights(kill_bonus=2.0, death_cost=2.0)


def public(eng, team):
    return {k: v for k, v in eng.get_observation(team).items() if k != "_simMeta"}


def branches(eng, agents, commands, mouse_id, alternatives, horizon):
    scores = {}
    detail = {}
    evaluated = {}
    for action, alternative in alternatives.items():
        key = json.dumps(alternative, sort_keys=True, separators=(",", ":"))
        if key in evaluated:
            scores[action], detail[action] = evaluated[key]
            continue
        sim, actors = deepcopy((eng, agents))
        initial = commands.copy()
        lineup = [cmd for cmd in commands[HERO]["mice"] if cmd["id"] != mouse_id]
        if alternative:
            lineup.append(alternative)
        initial[HERO] = dict(commands[HERO], mice=coordinate_paths(public(sim, HERO), lineup, actors[HERO].mem), recall=False)
        tracker = EventReward(sim, HERO, WEIGHTS)
        reward = 0.
        immediate = 0.
        for t in range(horizon):
            step = initial if t == 0 else {tid: agent.act(public(sim, tid)) for tid, agent in actors.items()}
            actors[HERO].mem.last_cmd_paths = {m["id"]: m["path"] for m in step[HERO]["mice"] if m.get("path")}
            tracker.before_step(sim, public(sim, HERO))
            done = sim.step(step)
            gained = 100 * tracker.after_step(sim, step[HERO])
            if t == 0:
                immediate = gained
            reward += GAMMA ** t * gained
            if done:
                break
        scores[action] = reward
        detail[action] = dict(immediate=immediate, discounted_later=reward - immediate,
                              utility=reward, reward_parts=dict(tracker.totals), action=alternative)
        evaluated[key] = (scores[action], detail[action])
    return scores, detail


def candidate_commands(helper, obs, mouse, choices, enemies, actions):
    out = {}
    for action in actions:
        action = int(action)
        command = _decode_team_cmd(helper, obs, [mouse], [action], [choices], enemies, False)["mice"]
        if command or action == MAX_CANDS + MAX_ENEMIES + 6:
            out[action] = command[0] if command else None
    return out


def collect(model, device, seeds, groups_per_seed, group_size, horizon, evaluate=False):
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        cfg = random_maze_config(random.Random(seed), "small")
        cfg.num_spawns = max(cfg.num_spawns, 7)
        cfg.max_turns = 120
        foes = {f"opp{i}": create_agent(name) for i, name in enumerate(POLICIES)}
        actors = {HERO: create_agent("wave_sync_beam", {"enable_recall": False}), **foes}
        eng = GameEngine(list(actors), cfg, seed=seed, round_id=f"group-{seed}")
        count = 0
        while not eng.finished and count < groups_per_seed:
            obs = public(eng, HERO)
            choices = None
            if eng.turn_no >= 8 and eng.turn_no % 4 == 0 and obs["mice"]:
                helper = actors[HERO]
                mice, feats, cands, enemies, _ = _fast_extract_team(helper, obs, solo_inputs=True)
                def priority(i):
                    mask = feats[i]["action_mask"]
                    return (bool(mask[MAX_CANDS:MAX_CANDS+MAX_ENEMIES].any()),
                            bool(mice[i]["pocket"]["coins"]), int(mask.sum()))

                i = max(range(len(mice)), key=priority)
                legal = np.flatnonzero(feats[i]["action_mask"])
                commands_by_action = candidate_commands(helper, obs, mice[i], cands[i], enemies, legal)
                if len(commands_by_action) > 1:
                    feature = feats[i]
                    with torch.no_grad():
                        logits = model(*_stack_feats_to_gpu([feature], device))[0][0]
                    choices = (mice[i]["id"], feature, logits, commands_by_action)
            commands = {tid: agent.act(public(eng, tid)) for tid, agent in actors.items()}
            if choices is not None:
                mid, feature, logits, options = choices
                allowed = np.array(list(options))
                masked = torch.full_like(logits, -1e9)
                masked[allowed] = logits[allowed]
                log_probs = masked.log_softmax(-1).cpu().numpy()
                if evaluate:
                    actions = allowed
                else:
                    probs = np.exp(log_probs[allowed].astype(np.float64))
                    probs /= probs.sum()
                    actions = rng.choice(allowed, group_size, replace=True, p=probs)
                if len(set(actions)) > 1:
                    unique = {int(a): options[a] for a in dict.fromkeys(actions)}
                    utilities, detail = branches(eng, actors, commands, mid, unique, horizon)
                    returns = np.asarray([utilities[a] for a in actions], dtype=np.float32)
                    if np.ptp(returns) > 0.1:
                        rows.append(dict(seed=seed, turn=eng.turn_no, feature=feature,
                                         allowed=allowed, actions=actions, returns=returns,
                                         old_logp=log_probs[actions], detail=detail))
                        count += 1
            eng.step(commands)
        print(f"seed={seed} informative_groups={count}", flush=True)
    return rows


def collect_seed(task):
    seed, states, copies, horizon, evaluate = task
    torch.set_num_threads(1)
    model, _ = read_model(PARENT, "cpu")
    model.eval()
    return collect(model, "cpu", [seed], states, copies, horizon, evaluate)


def group_loss(logits, actions, returns, old_logp, allowed, mode):
    logits = logits.masked_fill(~allowed, -1e9)
    selected = logits.gather(1, actions)
    log_probs = F.log_softmax(logits, dim=-1)
    if mode == "ce":
        winner = actions.gather(1, returns.argmax(1, keepdim=True))
        return -log_probs.gather(1, winner).mean()
    advantage = (returns - returns.mean(1, keepdim=True)) / returns.std(1, keepdim=True, unbiased=False).clamp_min(1e-4)
    if mode == "grpo":
        ratio = (log_probs.gather(1, actions) - old_logp).exp()
        return -torch.minimum(ratio * advantage, ratio.clamp(0.85, 1.15) * advantage).mean()
    if mode == "soft":
        # Proposals are sampled from the old policy. Sample frequency supplies
        # the policy prior before reweighting by the measured group returns.
        improved = F.softmax(advantage.clamp(-2, 2), dim=1)
        return -(improved * log_probs.gather(1, actions)).sum(1).mean()
    same_action = actions[:, :, None] == actions[:, None, :]
    first_occurrence = ~same_action.tril(diagonal=-1).any(dim=2)
    unique_pair = first_occurrence[:, :, None] & first_occurrence[:, None, :]
    gaps = advantage[:, :, None] - advantage[:, None, :]
    scores = selected[:, :, None] - selected[:, None, :]
    weights = gaps.relu().clamp_max(3) * unique_pair
    per_group = (F.softplus(-scores) * weights).sum((1, 2)) / weights.sum((1, 2)).clamp_min(1e-6)
    return per_group.mean()


def fit(rows, device, mode, epochs, out):
    torch.manual_seed(3800)
    model, meta = read_model(PARENT, device)
    model.eval()  # Rollout and optimization use the same deterministic logits.
    opt = MatrixMuon(model.parameters(), lr=1e-5)
    features = _stack_feats_to_gpu([r["feature"] for r in rows], device)
    acts, returns, logp = [torch.as_tensor(np.stack([r[key] for r in rows]), device=device)
                          for key in ("actions", "returns", "old_logp")]
    allowed = torch.zeros((len(rows), features[-1].shape[-1]), dtype=torch.bool, device=device)
    for i, row in enumerate(rows):
        allowed[i, row["allowed"]] = True
    for _ in range(epochs):
        for batch in torch.randperm(len(rows), device=device).split(32):
            logits = model(*(f[batch] for f in features))[0]
            loss = group_loss(logits.float(), acts[batch], returns[batch], logp[batch], allowed[batch], mode)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
    tmp = out / f"{mode}.tmp"
    torch.save(dict(meta, model=model.state_dict()), tmp)
    tmp.replace(out / f"{mode}.pt")
    return model


@torch.no_grad()
def assess(model, rows, device):
    all_logits = model(*_stack_feats_to_gpu([r["feature"] for r in rows], device))[0].cpu().numpy()
    regrets, rates, winners, infeasible = [], [], [], []
    for logits, row in zip(all_logits, rows):
        actions, returns = row["actions"], row["returns"]
        values = logits[actions]
        infeasible.append(int(logits.argmax()) not in row["allowed"])
        best = returns.max()
        regrets.append(float(best - returns[values.argmax()]))
        winners.append(bool(np.isclose(regrets[-1], 0)))
        better = returns[:, None] > returns[None, :] + 1e-4
        rates.append(float((values[:, None] > values[None, :])[better].mean()))
    return dict(groups=len(rows), mean_regret=float(np.mean(regrets)),
                top_action_optimal=float(np.mean(winners)), pair_accuracy=float(np.mean(rates)),
                infeasible_argmax=float(np.mean(infeasible)))


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parent, _ = read_model(PARENT, device)
    parent.eval()
    train_seeds = list(range(38000, 38000 + args.seeds))
    test_seeds = list(range(39000, 39000 + args.test_seeds))
    if args.workers > 1:
        jobs = [(seed, args.states, args.copies, args.horizon, is_test)
                for is_test, seeds in ((False, train_seeds), (True, test_seeds)) for seed in seeds]
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
            results = list(pool.map(collect_seed, jobs))
        train = [row for whole_seed in results[:args.seeds] for row in whole_seed]
        test = [row for whole_seed in results[args.seeds:] for row in whole_seed]
    else:
        train = collect(parent, device, train_seeds, args.states, args.copies, args.horizon)
        test = collect(parent, device, test_seeds, args.states, args.copies, args.horizon, evaluate=True)
    if not train or not test:
        raise RuntimeError("No informative branch groups")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    report = {"setup": {"train_groups": len(train), "copies": args.copies, "horizon": args.horizon},
              "parent": assess(parent, test, device)}
    for mode in args.modes:
        report[mode] = assess(fit(train, device, mode, args.epochs, out), test, device)
    for name, rows in (("train", train), ("test", test)):
        (out / f"{name}_branches.jsonl").write_text("\n".join(
            json.dumps(dict(seed=r["seed"], turn=r["turn"], options=r["detail"]))
            for r in rows) + "\n")
    (out / "results.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--test-seeds", type=int, default=3)
    parser.add_argument("--states", type=int, default=8)
    parser.add_argument("--copies", type=int, default=10)
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--modes", nargs="+", choices=("ce", "rank", "soft", "grpo"),
                        default=("ce", "rank", "soft", "grpo"))
    parser.add_argument("--out", type=Path, default=OUT)
    main(parser.parse_args())
