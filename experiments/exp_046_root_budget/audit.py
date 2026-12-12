"""Measure available and selected profitable attacks on identical procedural encounters."""

import json
import pickle
import random
from collections import Counter
from copy import deepcopy
from dataclasses import replace

import numpy as np
import torch

from experiments.exp_040_joint_cmpo.train import HERO, WEIGHTS, public, rollout
from experiments.exp_042_arena_return.tactics import scene_root
from experiments.exp_043_cuda_beam.selector import choose_plan
from experiments.exp_044_fight_value.audit import attack
from experiments.exp_044_fight_value.policy import FightModel
from ml.event_reward import EventReward
from ml.joint_squad import load_joint, prepare_turn, tensor_batch

from .evaluate import OUT, params


@torch.inference_mode()
def inspect(
    seed, model, fights, budgets=None, reference_passive=None, reserve_plies=None
):
    random.seed(seed)
    np.random.seed(seed)
    root = scene_root(seed)
    if root is None:
        return None
    kind, eng, actors, obs = root
    obs["size"] = [eng.maze.width, eng.maze.height]
    groups = {}
    alternatives = {}

    def key(plan):
        return json.dumps(plan, sort_keys=True, separators=(",", ":"))

    if budgets is None:
        budgets = {limit: (limit, 1024) for limit in (12, 24, 48)}
    for name, (limit, width) in budgets.items():
        helper = deepcopy(actors[HERO])
        row, plans = prepare_turn(
            helper, obs, limit, cover_attack=True, avoid_loops=True
        )
        prior = model(*tensor_batch([row], "cuda"))[0, : len(plans)].cpu().numpy()
        trace = {}
        idx = (
            choose_plan(
                obs,
                helper.mem,
                plans,
                prior,
                width,
                2,
                fight_model=fights,
                trace=trace,
                depth=6,
                reserve_plies=(reserve_plies or {}).get(name, 0),
            )
            if len(plans) > 1
            else 0
        )
        ids = [key(p) for p in plans]
        alternatives.update(zip(ids, plans))
        scores = trace.get("scores", [0.0] * len(ids))
        survivors = {i for i, score in zip(ids, scores) if np.isfinite(score)}
        groups[name] = (ids, ids[idx], survivors, ids[int(np.argmax(scores))])
    passive = {"roundId": obs["roundId"], "turnNo": obs["turnNo"], "mice": []}
    alternatives[key(passive)] = passive
    others = {
        tid: agent.act(public(eng, tid)) for tid, agent in actors.items() if tid != HERO
    }
    tracker = EventReward(eng, HERO, replace(WEIGHTS, first_return_cost=0.5))
    snapshot = pickle.dumps((eng, actors, tracker), protocol=5)
    outcomes = {}
    for i, plan in alternatives.items():
        random.seed(seed)
        np.random.seed(seed)
        events = Counter()
        utility, _ = rollout(
            eng,
            actors,
            dict(others, hero=plan),
            6,
            tracker,
            snapshot=snapshot,
            stats=events,
        )
        outcomes[i] = {"utility": float(utility), "attack": attack(plan), **events}
    baseline = max(v["utility"] for v in outcomes.values() if not v["attack"])
    good = {
        i for i, v in outcomes.items() if v["attack"] and v["utility"] > baseline + 0.05
    }
    historical = {
        i
        for i, v in outcomes.items()
        if reference_passive is not None
        and v["attack"]
        and v["utility"] > reference_passive + 0.05
    }
    return {
        "seed": seed,
        "kind": kind,
        "best_passive": baseline,
        "budgets": {
            limit: {
                **(
                    {
                        "historical_offered": bool(set(ids) & historical),
                        "historical_survived": bool(survivors & historical),
                        "historical_selected": chosen in historical,
                    }
                    if reference_passive is not None
                    else {}
                ),
                "plans": len(ids),
                "attacks": sum(outcomes[i]["attack"] for i in ids),
                "profitable": len(set(ids) & good),
                "surviving_profitable": len(survivors & good),
                "top_before_guard_profitable": top in good,
                "selected_attack": outcomes[chosen]["attack"],
                "selected_profitable": chosen in good,
                "selected_utility": outcomes[chosen]["utility"],
            }
            for limit, (ids, chosen, survivors, top) in groups.items()
        },
    }


def main():
    conf = params(12)
    model, _ = load_joint(conf["ckpt"], "cuda")
    fights = FightModel(conf["fight_model"])
    cases = []
    for seed in range(463200, 463236):
        if seed % 3 != 1:
            case = inspect(seed, model.eval(), fights)
            if case:
                cases.append(case)
    (OUT / "audit.json").write_text(json.dumps(cases, indent=2))


if __name__ == "__main__":
    main()
