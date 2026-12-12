"""Train a CUDA policy on CMPO distributions over whole-squad commands."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
import multiprocessing as mp
import pickle
from pathlib import Path
import random
import time

import numpy as np
import torch

from ml.muon import MatrixMuon
from agents.archetypes import create_agent
from experiments.bc_live_league import LEAGUE_OPPONENTS
from ml.event_reward import GAMMA, EventReward, EventWeights
from ml.joint_squad import load_joint, prepare_turn, tensor_batch
from sim.engine import GameEngine
from sim.maze_gen import random_maze_config

OUT = Path(__file__).resolve().parent
PARENT = OUT.parent / "exp_035_bc_combat" / "best.pt"
HERO = "hero"
RIVALS = LEAGUE_OPPONENTS
WEIGHTS = EventWeights(kill_bonus=7.0, death_cost=2.0)


def public(eng, team):
    return {k: v for k, v in eng.get_observation(team).items() if k != "_simMeta"}


def rollout(eng, actors, first, horizon, root_tracker, *, snapshot=None, stats=None):
    sim, agents, tracker = (deepcopy((eng, actors, root_tracker)) if snapshot is None
                            else pickle.loads(snapshot))
    total = 0.
    for step in range(horizon):
        cmds = first if step == 0 else {tid: ag.act(public(sim, tid)) for tid, ag in agents.items()}
        agents[HERO].mem.last_cmd_paths = {m["id"]: m["path"] for m in cmds[HERO]["mice"] if m.get("path")}
        tracker.before_step(sim, public(sim, HERO))
        done = sim.step(cmds)
        if stats is not None:
            team = sim.teams[HERO]
            stats["kills"] += team.step_kills
            stats["deaths"] += team.step_deaths
            stats["picked"] += team.step_coins_picked
        total += GAMMA ** step * 100 * tracker.after_step(sim, cmds[HERO])
        if done:
            break
    return total, (tracker.totals["kills"], tracker.totals["delivered_coins"], tracker.totals["collisions"])


def collect(job):
    seed, count, horizon, limit = job
    cfg = random_maze_config(random.Random(seed), "small")
    cfg.max_turns = 135
    cfg.num_spawns = max(cfg.num_spawns, 1 + len(RIVALS))
    actors = {HERO: create_agent("wave_sync_beam", {"enable_recall": False}),
              **{f"opp{i}": create_agent(name, {"enable_recall": False}) for i,name in enumerate(RIVALS)}}
    eng = GameEngine(list(actors), cfg, seed=seed, round_id=f"joint-{seed}")
    tracker = EventReward(eng, HERO, WEIGHTS)
    rows = []
    parity = seed % 4
    while not eng.finished and len(rows) < count:
        obs = public(eng, HERO)
        candidate = None
        if eng.turn_no >= 8 and eng.turn_no % 5 == parity and len(obs["mice"]) >= 2:
            candidate = prepare_turn(actors[HERO], obs, limit)
        ordinary = {tid: ag.act(public(eng, tid)) for tid,ag in actors.items()}
        if candidate is not None:
            row, plans = candidate
            members = int(row["active"].sum())
            actions = row["actions"][:len(plans), :members]
            max_changes = int((actions[:, None] != actions[None, :]).sum(axis=2).max())
            if max_changes >= 2:
                completed = [rollout(eng, actors, dict(ordinary, hero=plan), horizon, tracker) for plan in plans]
                chosen_returns = [r[0] for r in completed]
                if np.ptp(chosen_returns) >= 0.1:
                    n = len(plans)
                    values = np.zeros(limit, dtype=np.float32)
                    values[:n] = chosen_returns
                    rows.append(dict(row, seed=seed, turn=eng.turn_no, returns=values,
                                     mice=members, max_changes=max_changes,
                                     outcomes=[r[1] for r in completed]))
        tracker.before_step(eng, obs)
        eng.step(ordinary)
        tracker.after_step(eng, ordinary[HERO])
    print(f"seed={seed} groups={len(rows)}", flush=True)
    return rows


def returns(rows, device):
    return torch.as_tensor(np.stack([r["returns"] for r in rows]), device=device)


def target_distribution(prior, utility, feasible):
    count = feasible.sum(dim=1, keepdim=True)
    mean = (utility * feasible).sum(dim=1, keepdim=True) / count
    delta = (utility - mean).masked_fill(~feasible, 0)
    std = ((delta.square().sum(dim=1, keepdim=True) / count).sqrt()).clamp_min(.1)
    target_logits = .35 * prior + (delta / std).clamp(-3, 3)
    return target_logits.masked_fill(~feasible, -1e9).softmax(-1)


@torch.no_grad()
def measure(model, rows, device):
    model.eval()
    regret = []
    comparison = []
    for start in range(0, len(rows), 32):
        batch = rows[start:start+32]
        tensors = tensor_batch(batch, device)
        actual = returns(batch, device)
        best = actual.masked_fill(~tensors[-1], -torch.inf).max(dim=1).values
        selected = model(*tensors).argmax(dim=1)
        regret.extend((best - actual.gather(1, selected[:, None]).squeeze(1)).tolist())
        comparison.extend(batch[i]["outcomes"][idx] for i, idx in enumerate(selected.tolist()))
    return dict(groups=len(rows), regret=float(np.mean(regret)),
                best=int(np.count_nonzero(np.isclose(regret, 0.0))),
                kill_reward=float(np.sum([x[0] for x in comparison])),
                delivered_coin_reward=float(np.sum([x[1] for x in comparison])),
                collision_penalty=float(np.sum([x[2] for x in comparison])))


def save(path, model, meta):
    tmp = path.with_suffix(".tmp")
    torch.save(dict(meta, joint_model=model.state_dict()), tmp)
    tmp.replace(path)


def main(args):
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for joint CMPO training")
    print(f"Training device: CUDA — {torch.cuda.get_device_name(0)}", flush=True)
    device = torch.device("cuda")
    torch.manual_seed(4000)
    started = time.monotonic()
    seeds = [list(range(40000, 40000 + args.seeds)), list(range(41000, 41004)), list(range(42000, 42004))]
    jobs = [(seed, args.states, args.horizon, args.plans) for split in seeds for seed in split]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
        groups = list(pool.map(collect, jobs))
    n = args.seeds
    train, val, test = ([row for bucket in buckets for row in bucket]
                        for buckets in (groups[:n], groups[n:n+4], groups[n+4:]))
    if not all((train, val, test)):
        raise RuntimeError("Need informative groups in all splits")
    sim_seconds = time.monotonic() - started
    fit_start = time.monotonic()
    model, meta = load_joint(PARENT, device, warm_start=True)
    report = {"setup": {"train": len(train), "validation": len(val), "test": len(test),
                        "plans_per_group": args.plans, "horizon": args.horizon,
                        "mean_active_mice": float(np.mean([r["mice"] for r in train])),
                        "mean_max_changed_mice": float(np.mean([r["max_changes"] for r in train])),
                        "groups_with_kill": sum(any(x[0] for x in r["outcomes"]) for r in train),
                        "groups_with_delivery": sum(any(x[1] for x in r["outcomes"]) for r in train),
                        "device": torch.cuda.get_device_name(0), "simulation_seconds": sim_seconds},
              "prior_test": measure(model, test, device)}
    model.eval()
    targets = []
    with torch.no_grad():
        for start in range(0, len(train), 24):
            batch = train[start:start+24]
            data = tensor_batch(batch, device)
            targets.append(target_distribution(model(*data), returns(batch, device), data[-1]))
    targets = torch.cat(targets)
    optimizer = MatrixMuon((p for p in model.parameters() if p.requires_grad), lr=3e-4)
    best = float("inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for ids in torch.randperm(len(train)).split(24):
            data = tensor_batch([train[i] for i in ids], device)
            loss = -(targets[ids.to(device)] * model(*data).log_softmax(dim=1)).sum(dim=1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            losses.append(float(loss.detach()))
        metric = measure(model, val, device)
        history.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), **metric))
        if metric["regret"] < best:
            best = metric["regret"]
            save(OUT / "best.pt", model, meta)
        print(f"epoch={epoch} loss={np.mean(losses):.4f} validation_regret={metric['regret']:.3f}", flush=True)
    trained, _ = load_joint(OUT / "best.pt", device)
    report["cmpo_test"] = measure(trained, test, device)
    report["fit_seconds"] = time.monotonic() - fit_start
    report["history"] = history
    (OUT / "results.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--states", type=int, default=10)
    parser.add_argument("--plans", type=int, default=12)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=12)
    main(parser.parse_args())
