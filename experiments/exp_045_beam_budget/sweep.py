"""Factorial budget sweep on the thirteen frozen, labelled squad decisions."""

import itertools
import json
import pickle
import random
import time

import numpy as np

from experiments.exp_043_cuda_beam.selector import choose_plan
from experiments.exp_044_fight_value.policy import FightModel

from .evaluate import OUT, PARENT


def main():
    model = FightModel(PARENT / "model.json")
    cases = []
    for f in sorted((PARENT / "forks").glob("*.pkl")):
        obs, mem, plans, _, utility, indices, initial = pickle.loads(f.read_bytes())
        prior = np.load(f.with_suffix(".npy"))
        attacking = np.array(
            [any(m.get("target") for m in plan["mice"]) for plan in plans]
        )
        cases.append(
            (f.stem, obs, mem, plans, prior, utility, attacking, indices.index(initial))
        )
    assert len(cases) == 13
    ref = {
        f"{r['seed']}-{r['turn']}": r
        for r in json.loads((PARENT / "fork_results.json").read_text())
    }
    configs = list(itertools.product((32, 128, 512, 1024), (4, 6, 8, 12)))
    rng = random.Random(4511)
    results = {c: [] for c in configs}
    for repeat in range(3):
        rng.shuffle(configs)
        for w, d in configs:
            for name, obs, mem, plans, prior, u, attack, base in cases:
                tr = {}
                start = time.perf_counter()
                idx = choose_plan(
                    obs, mem, plans, prior, w, 2, fight_model=model, trace=tr, depth=d
                )
                ms = (time.perf_counter() - start) * 1000
                good = attack & (u > u[base] + 0.05)
                if (w, d) == (32, 4):
                    assert (
                        abs(float(u[idx]) - ref[name]["choices"]["044"]["utility"])
                        < 1e-5
                    )
                results[w, d].append(
                    {
                        "case": name,
                        "repeat": repeat,
                        "index": idx,
                        "regret": float(u.max() - u[idx]),
                        "profitable": bool(good[idx]),
                        "survives": bool(
                            np.isfinite(np.array(tr["scores"])[good]).any()
                        ),
                        "ms": ms,
                        "transitions": tr["transitions"],
                    }
                )
    summary = []
    for (w, d), records in sorted(results.items()):
        warm = [r for r in records if r["repeat"] > 0]
        rows = [r for r in records if r["repeat"] == 0]
        summary.append(
            {
                "width": w,
                "depth": d,
                "regret": np.mean([r["regret"] for r in rows]),
                "profitable": sum(r["profitable"] for r in rows),
                "survives": sum(r["survives"] for r in rows),
                "transitions": np.mean([r["transitions"] for r in rows]),
                "p95_ms": np.percentile([r["ms"] for r in warm], 95),
            }
        )
    # Force a deeper AND wider arm into the fresh comparison even if the diagnostic favours the control.
    best = min(
        (r for r in summary if r["depth"] > 4 and r["width"] > 32),
        key=lambda r: (r["regret"], -r["profitable"], r["p95_ms"]),
    )
    (OUT / "sweep.json").write_text(
        json.dumps(
            {
                "summary": summary,
                "selected": best,
                "cases": {
                    f"w{w}d{d}": [r for r in records if r["repeat"] == 0]
                    for (w, d), records in results.items()
                },
            },
            indent=2,
        )
    )
    print(best, flush=True)


if __name__ == "__main__":
    main()
