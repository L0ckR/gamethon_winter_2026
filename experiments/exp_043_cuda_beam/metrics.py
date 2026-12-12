"""Summarize paired rounds, timing and reconstruction without pooling different seeds."""

import json

import numpy as np

from experiments.exp_043_cuda_beam.evaluate import OUT


def read(name):
    return json.loads((OUT / name).read_text())


def summarize(mode, seeds):
    rows = [read(f"{mode}_{seed}.json") for seed in seeds]
    if mode in ("current", "parent"):
        assert not any(r["attack_funnel"].get("search_turns", 0) for r in rows), (
            "Contaminated control"
        )
    metrics = {
        k: sum(r[k] for r in rows)
        for k in (
            "score",
            "kills",
            "losses",
            "squad_wipes",
            "picked_coins",
            "delivered_coins",
            "collisions",
            "trap_hits",
            "attacks",
        )
    }
    metrics["ranks"] = [r["rank"] for r in rows]
    metrics["turn_p95_ms"] = [round(r["turn_ms_p95"], 2) for r in rows]
    metrics["mean_turn_ms"] = np.mean([r["turn_ms"] for r in rows])
    metrics["repeats_3_in_10"] = round(
        sum(-r["reward_components"]["repeats"] / 3 for r in rows)
    )
    metrics["attack_funnel"] = {
        key: sum(r["attack_funnel"].get(key, 0) for r in rows)
        for key in (
            "contact",
            "decoded_attack",
            "proposed_attack",
            "selected_attack",
            "search_turns",
            "changed_choice",
            "search_capacity_fallback",
            "stall_recalls",
        )
    }
    return metrics


def main():
    development = (20779, 20780)
    holdout = (20781, 20782)
    fog = "beam-32-12-fog"
    guard = "beam-32-12-guard"
    modes = [
        "parent",
        "current",
        "beam-32-12",
        "beam-128-12",
        "beam-512-12",
        "beam-32-36",
        guard,
        fog,
    ]
    results = {
        "development": {m: summarize(m, development) for m in modes},
        "holdout": {m: summarize(m, holdout) for m in ("current", guard, fog)},
        "25teams": {
            m: summarize(m, [20800, 20801, 20802])
            for m in ("current", fog, "beam-32-12-recall", "beam-32-12-leaf")
        },
    }
    results["fresh25"] = {
        m: summarize(m, (20803, 20804)) for m in ("current", "beam-32-12-recall")
    }
    probe = read("probe.json")
    results["held_out_tactics"] = {}
    for mode in ("policy", "32", "128", "512", "fog"):
        regret = [max(r["utility"]) - r["utility"][r["choices"][mode]] for r in probe]
        entry = {
            "positions": len(regret),
            "mean_regret": np.mean(regret),
            "best_choices": int(np.isclose(regret, 0).sum()),
        }
        if mode in probe[0]["samples_ms"]:
            lat = [ms for r in probe for ms in r["samples_ms"][mode]]
            entry.update(
                p95_search_ms=np.percentile(lat, 95),
                mean_transitions=np.mean([r["transitions"][mode] for r in probe]),
            )
        results["held_out_tactics"][mode] = entry
    records = read("reconstructed.json")
    assert len(records) == 6
    fixes = gains = positive = misses = 0
    exact = True
    for it in records:
        missed = 0
        for r in it["positions"]:
            baseline = r["indices"].index(r["baseline"])
            choice = r["indices"].index(r["beam"])
            attack = [u for u, a in zip(r["utility"], r["attack"]) if a]
            other = [u for u, a in zip(r["utility"], r["attack"]) if not a]
            if attack and other and max(attack) > max(other) + 0.05:
                positive += 1
                if not r["attack"][baseline]:
                    missed += 1
                    fixes += int(r["attack"][choice])
                    gains += int(
                        r["attack"][choice]
                        and r["utility"][choice] > r["utility"][baseline] + 0.05
                    )
        misses += missed
        exact &= (
            abs(it["historical_loss"] - it["loss"]) < 1e-6
            and missed == it["historical_misses"]
        )
    results["historical"] = {
        "all_iterations_match": exact,
        "positions": sum(len(r["positions"]) for r in records),
        "better_attack": positive,
        "misses": misses,
        "chose_attack": fixes,
        "chose_attack_and_gained": gains,
    }
    (OUT / "metrics.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
