"""Verify recovered forks and summarize actual paired returns, including ties."""

import json
import pickle

import numpy as np

from experiments.exp_043_cuda_beam.selector import Position, choose_plan

from .evaluate import OUT, SEEDS
from .policy import FightModel


def read(path):
    return json.loads(path.read_text())


def write(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, allow_nan=False))


class Ablation:
    def __init__(self, model, heads):
        self.model = model
        self.heads = heads

    def predict(self, obs, mem, plans):
        bonus, weights, probs = self.model.predict(obs, mem, plans)
        if self.heads:
            weights.fill(1 / 3)
        else:
            bonus.fill(0)
        return bonus, weights, probs


def forks():
    old = read(OUT.parent / "exp_043_cuda_beam/reconstructed.json")
    expected = {}
    for batch in old:
        for r in batch["positions"]:
            u = np.array(r["utility"])
            attack = np.array(r["attack"])
            if (
                attack.any()
                and (~attack).any()
                and u[attack].max() > u[~attack].max() + 0.05
                and not attack[r["indices"].index(r["baseline"])]
            ):
                expected[f"{r['seed']}-{r['turn']}"] = r
    assert len(expected) == 13
    model = FightModel(OUT / "model.json")
    rows = []
    for stem, r in expected.items():
        path = OUT / "forks" / (stem + ".pkl")
        obs, mem, plans, historical, utility, indices, idx = pickle.loads(
            path.read_bytes()
        )
        assert (
            indices == r["indices"]
            and idx == r["baseline"]
            and np.allclose(utility, r["utility"], atol=1e-5)
        )
        released = np.load(path.with_suffix(".npy"))
        modes = {}
        for label, prior, m in (
            ("043", released, None),
            ("044", released, model),
            ("heads_only", released, Ablation(model, True)),
            ("responses_only", released, Ablation(model, False)),
            ("historical043", historical, None),
            ("historical044", historical, model),
        ):
            tr = {}
            choice = choose_plan(obs, mem, plans, prior, 32, 2, fight_model=m, trace=tr)
            modes[label] = {
                "index": indices[choice],
                "attack": r["attack"][choice],
                "utility": float(utility[choice]),
            }
            if m:
                modes[label]["p"] = tr["probabilities"][choice]
        bonus, weights, _ = model.predict(obs, mem, plans)
        pos = Position(obs, mem, plans, released + bonus, counterdash=2)
        assert pos.supported
        attack = np.array(r["attack"])
        profitable = attack & (utility > utility[indices.index(idx)] + 0.05)
        survives = []
        for depth in range(1, 5):
            scores = pos.scores(32, depth=depth, weights=weights)
            survives.append(bool(np.isfinite(scores[profitable]).any()))
        raw = int(scores.argmax())
        # Counterfactual budget: advance every root independently so none disappears.
        standalone = [
            float(
                Position(
                    obs,
                    mem,
                    [plan],
                    released[j : j + 1] + bonus[j : j + 1],
                    counterdash=2,
                ).scores(32, weights=weights[j : j + 1])[0]
            )
            for j, plan in enumerate(plans)
        ]
        separate = int(np.argmax(standalone))

        rows.append(
            {
                "seed": r["seed"],
                "turn": r["turn"],
                "profitable_attack_survives_by_depth": survives,
                "independent_pre_guard_profitable": bool(profitable[separate]),
                "raw_search_index": indices[raw],
                "guard_changed": indices[raw] != modes["044"]["index"],
                "old_bc": float(utility[indices.index(idx)]),
                "best": float(max(utility)),
                "choices": modes,
            }
        )
    write("fork_results.json", rows)
    return rows


def analyze():
    rows = forks()
    historical = {}
    for mode in rows[0]["choices"]:
        actions = [r["choices"][mode] for r in rows]
        historical[mode] = {
            "attacks": sum(c["attack"] for c in actions),
            "profitable_attacks": sum(
                c["attack"] and c["utility"] > r["old_bc"] + 0.05
                for c, r in zip(actions, rows)
            ),
            "regret": float(
                np.mean([r["best"] - c["utility"] for r, c in zip(rows, actions)])
            ),
        }
    totals = {}
    for arm in ("043", "044"):
        games = [read(OUT / f"{arm}_{s}.json") for s in SEEDS]
        totals[arm] = {
            k: sum(r[k] for r in games)
            for k in (
                "score",
                "kills",
                "losses",
                "squad_wipes",
                "picked_coins",
                "delivered_coins",
                "attacks",
            )
        }
        totals[arm].update(
            ranks=[g["rank"] for g in games],
            scores=[g["score"] for g in games],
            p95=[g["turn_ms_p95"] for g in games],
            repeats=round(sum(-g["reward_components"]["repeats"] / 3 for g in games)),
        )
    fights = [dict(seed=s, **r) for s in SEEDS for r in read(OUT / f"fights_{s}.json")]
    groups = {}
    for label, condition in (
        ("all", lambda r: True),
        ("lethal", lambda r: r["attack"]["features"][10] > 0),
        ("not_lethal", lambda r: r["attack"]["features"][10] == 0),
        ("fragile_squad", lambda r: r["attack"]["features"][0] <= 2),
        ("three_plus", lambda r: r["attack"]["features"][0] > 2),
        (
            "evac_estimate_down",
            lambda r: r["attack"]["prob"][2] < r["passive"]["prob"][2] - 0.01,
        ),
        (
            "evac_estimate_up",
            lambda r: r["attack"]["prob"][2] > r["passive"]["prob"][2] + 0.01,
        ),
        ("chosen_attack", lambda r: r["chose_attack"]),
        ("chosen_passive", lambda r: not r["chose_attack"]),
        ("carrying", lambda r: r["attack"]["features"][5] > 0),
        ("empty", lambda r: r["attack"]["features"][5] == 0),
    ):
        sub = [r for r in fights if condition(r)]
        diff = [r["attack"]["points"] - r["passive"]["points"] for r in sub]
        groups[label] = {
            "n": len(sub),
            "better": sum(x > 0 for x in diff),
            "tie": diff.count(0),
            "worse": sum(x < 0 for x in diff),
            "median_delta_points": float(np.median(diff)) if sub else None,
            "mean_delta_points": float(np.mean(diff)) if sub else None,
            "delta": {
                k: sum(r["attack"][k] - r["passive"][k] for r in sub)
                for k in ("kills", "losses", "delivered")
            },
        }
    outputs = [r[key] for r in fights for key in ("attack", "passive")]
    y = np.array([r["events"] for r in outputs])
    p = np.array([r["prob"] for r in outputs])
    write(
        "metrics.json",
        {
            "matches": totals,
            "missed": historical,
            "groups": groups,
            "observed_8": y.mean(0).tolist(),
            "predicted_8": p.mean(0).tolist(),
            "brier_8": ((p - y) ** 2).mean(0).tolist(),
        },
    )


if __name__ == "__main__":
    analyze()
