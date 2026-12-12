"""Fit a small CUDA leaf-value model to the four turns after the search horizon."""

import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from random import Random

import torch

from experiments.exp_042_arena_return.tactics import (
    HERO,
    WEIGHTS,
    EventReward,
    prepare_turn,
    public,
    scene_root,
)
from experiments.exp_043_cuda_beam.evaluate import OUT
from ml.event_reward import GAMMA


def features(obs):
    ours = obs["mice"]
    enemies = obs["enemy"]
    return [
        1.0,
        len(ours),
        len(enemies),
        sum(m["hp"] for m in ours) / 100,
        sum(m["hp"] for m in enemies) / 100,
        sum(m["pocket"]["coins"] for m in ours),
        sum(m["pocket"]["cheese"] for m in ours),
        sum(
            min(
                (
                    abs(m["position"][0] - e["position"][0])
                    + abs(m["position"][1] - e["position"][1])
                    for e in enemies
                ),
                default=16,
            )
            < 4
            for m in ours
        ),
    ]


def sample(seed):
    root = scene_root(seed)
    if not root:
        return []
    _, eng, actors, obs = root
    _row, plans = prepare_turn(actors[HERO], obs, cover_attack=True, avoid_loops=True)
    tracker = EventReward(eng, HERO, WEIGHTS)
    snapshot = pickle.dumps((eng, actors, tracker), protocol=5)
    result = []
    for plan in Random(seed).sample(plans, min(4, len(plans))):
        sim, agents, tracked = pickle.loads(snapshot)
        value = 0.0
        for t in range(8):
            observed = public(sim, HERO)
            if t == 4:
                leaf = features(observed)
            cmds = {
                tid: plan if t == 0 and tid == HERO else ag.act(public(sim, tid))
                for tid, ag in agents.items()
            }
            agents[HERO].mem.last_cmd_paths = {
                m["id"]: m["path"] for m in cmds[HERO]["mice"] if m.get("path")
            }
            tracked.before_step(sim, observed)
            sim.step(cmds)
            reward = 100 * tracked.after_step(sim, cmds[HERO])
            if t >= 4:
                value += GAMMA ** (t - 4) * reward
        result.append((seed, leaf, value))
    return result


def main():
    with ProcessPoolExecutor(2, mp_context=get_context("spawn")) as workers:
        splits = [
            [
                r
                for group in workers.map(sample, range(start, start + count))
                for r in group
            ]
            for start, count in ((480000, 100), (481000, 48))
        ]

    def tensors(rows):
        return tuple(
            torch.tensor(q, dtype=torch.float64, device="cuda")
            for q in ([r[1] for r in rows], [r[2] for r in rows])
        )

    x, y = tensors(splits[0])
    v, z = tensors(splits[1])
    ridge = 10 * torch.eye(x.shape[1], dtype=x.dtype, device=x.device)
    ridge[0, 0] = 0.0
    weights = torch.linalg.solve(x.T @ x + ridge, x.T @ y)
    rmse = lambda err: float(err.square().mean().sqrt())
    detail = {
        "weights": weights.tolist(),
        "train": len(y),
        "heldout": len(z),
        "heldout_seeds": len({r[0] for r in splits[1]}),
        "model_rmse": rmse(v @ weights - z),
        "constant_rmse": rmse(y.mean() - z),
        "gamma": GAMMA,
    }
    (OUT / "leaf.json").write_text(json.dumps(detail, indent=2))


if __name__ == "__main__":
    main()
