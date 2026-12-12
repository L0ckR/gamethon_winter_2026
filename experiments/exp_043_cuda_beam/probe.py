"""Held-out paired tactical alternatives, with an independent four-turn GameEngine evaluator."""

import json
import pickle
import random
from time import perf_counter

import numpy as np
import torch

from experiments.exp_042_arena_return.tactics import (
    HERO,
    WEIGHTS,
    EventReward,
    public,
    rollout,
    scene_root,
)
from experiments.exp_043_cuda_beam.evaluate import BASE, OUT
from experiments.exp_043_cuda_beam.selector import Position, choose_plan
from ml.joint_squad import load_joint, prepare_turn, tensor_batch


@torch.inference_mode()
def main():
    policy, _ = load_joint(BASE / "current.pt", "cuda")
    policy.eval()
    rows = []
    for seed in range(470001, 470037):
        root = scene_root(seed)
        if not root:
            continue
        kind, eng, actors, obs = root
        if not obs.get("enemy"):
            continue
        opp = {t: a.act(public(eng, t)) for t, a in actors.items() if t != HERO}
        row, plans = prepare_turn(
            actors[HERO], obs, cover_attack=True, avoid_loops=True
        )
        if len(plans) < 2:
            continue
        tracker = EventReward(eng, HERO, WEIGHTS)
        snapshot = pickle.dumps((eng, actors, tracker), protocol=5)
        prior = policy(*tensor_batch([row], "cuda"))[0, : len(plans)].cpu().numpy()
        pos = Position(obs, actors[HERO].mem, plans, prior)
        reference = []
        attacks = []
        start = perf_counter()
        for plan in plans:
            attacks.append(any(m.get("target") for m in plan["mice"]))
            ref, _ = rollout(
                eng, actors, dict(opp, hero=plan), 4, tracker, snapshot=snapshot
            )
            reference.append(ref)
        choices = {"policy": int(prior.argmax())}
        reference_ms = 1000 * (perf_counter() - start)
        times = {}
        transitions = {}
        schedule = [32, 128, 512] * 5
        random.Random(seed).shuffle(schedule)
        samples = {str(width): [] for width in set(schedule)}
        pos.scores(32)
        for width in schedule:
            t = perf_counter()
            score = pos.scores(width)
            samples[str(width)].append((perf_counter() - t) * 1000)
            choices[str(width)] = int(score.argmax())
            transitions[str(width)] = pos.transitions
        times = {k: float(np.median(v)) for k, v in samples.items()}
        choices["fog"] = choose_plan(obs, actors[HERO].mem, plans, prior, 32, 2)
        rows.append(
            {
                "seed": seed,
                "kind": kind,
                "utility": reference,
                "attacks": attacks,
                "choices": choices,
                "ms": times,
                "samples_ms": samples,
                "transitions": transitions,
                "reference_ms": reference_ms,
            }
        )
    (OUT / "probe.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
