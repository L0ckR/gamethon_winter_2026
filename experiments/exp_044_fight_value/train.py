"""Train three eight-turn event probabilities on counterfactual squad plans, split by map seed."""

import json
import pickle
import random
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from experiments.exp_042_arena_return.tactics import (
    HERO,
    prepare_turn,
    public,
    scene_root,
)

from .features import vector

OUT = Path(__file__).resolve().parent


def sample(seed):
    root = scene_root(seed)
    if not root:
        return []
    _, eng, actors, _ = root
    rng = random.Random(seed + 1)
    team = eng.teams[HERO]
    if seed % 4 == 0:
        for m in team.mice[1:]:
            m.alive = False
    live = [m for t in eng.teams.values() for m in t.mice if m.alive]
    if seed % 3 == 1:
        tiles = np.argwhere(
            (eng.maze.grid == 2)
            & (eng.maze.dist_to_exit > 0)
            & (eng.maze.dist_to_exit <= 8)
        ).tolist()
        if len(tiles) >= len(live):
            for m, (y, x) in zip(live, rng.sample(tiles, len(live))):
                m.x, m.y = x, y
                m.last_positions = [(x, y)]
    for m in team.mice:
        if m.alive:
            m.coins = rng.choice((0, 0, 1, 3, 5))
    eng._recompute_observations()
    obs = public(eng, HERO)
    _, plans = prepare_turn(actors[HERO], obs, cover_attack=True, avoid_loops=True)
    data = []
    snapshot = pickle.dumps((eng, actors), protocol=5)
    for plan in rng.sample(plans, min(4, len(plans))):
        x = vector(obs, actors[HERO].mem, plan)
        sim, agents = pickle.loads(snapshot)
        t = sim.teams[HERO]
        cohort = [m for m in t.mice if m.alive]
        carriers = [m for m in cohort if m.coins]
        kills = 0
        for step in range(8):
            cmds = {
                tid: plan if step == 0 and tid == HERO else ag.act(public(sim, tid))
                for tid, ag in agents.items()
            }
            agents[HERO].mem.last_cmd_paths = {
                m["id"]: m["path"] for m in cmds[HERO]["mice"] if m.get("path")
            }
            sim.step(cmds)
            kills += t.step_kills
            if not any(m.alive for m in cohort):
                break
        data.append(
            (
                x,
                [
                    int(kills > 0),
                    int(all(m.hp <= 0 for m in cohort)),
                    int(any(m.evacuated for m in carriers)),
                ],
            )
        )
    return data


def main():
    print(torch.cuda.get_device_name(), flush=True)
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as workers:
        splits = [
            [
                r
                for group in workers.map(sample, range(start, start + count))
                for r in group
            ]
            for start, count in ((444000, 360), (446000, 120))
        ]

    def tensors(rows):
        return [torch.tensor(a, device="cuda", dtype=torch.float32) for a in zip(*rows)]

    x, y = tensors(splits[0])
    v, z = tensors(splits[1])
    center = x.mean(0)
    scale = x.std(0).clamp_min(0.2)
    net = torch.nn.Linear(x.shape[1], 3).cuda()
    with torch.no_grad():
        net.weight.zero_()
        net.bias.zero_()
    opt = torch.optim.LBFGS(
        net.parameters(), max_iter=100, line_search_fn="strong_wolfe"
    )

    def closure():
        opt.zero_grad()
        loss = (
            torch.nn.functional.binary_cross_entropy_with_logits(
                net((x - center) / scale), y
            )
            + 0.008 * net.weight.square().sum() / 3
        )
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        prob = net(((v - center) / scale).clamp(-5, 5)).sigmoid()
        prob[v[:, 5] == 0, 2] = 0
        model = {
            "center": center.tolist(),
            "scale": scale.tolist(),
            "weight": net.weight.tolist(),
            "bias": net.bias.tolist(),
            "train": len(x),
            "test": len(v),
            "train_pos": y.sum(0).tolist(),
            "test_pos": z.sum(0).tolist(),
            "brier": ((prob - z) ** 2).mean(0).tolist(),
            "constant_brier": ((y.mean(0) - z) ** 2).mean(0).tolist(),
        }
    (OUT / "heads.json").write_text(json.dumps(model, indent=2))


if __name__ == "__main__":
    main()
