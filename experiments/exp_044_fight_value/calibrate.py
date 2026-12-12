"""Fit movement-response frequencies on chronologically earlier server rounds."""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .features import context, distance, focus_enemy

OUT = Path(__file__).resolve().parent


def main():
    turns = defaultdict(dict)
    logs = OUT.parent / "live_logs"
    manifest = OUT / "log_snapshot.json"
    if not manifest.exists():
        manifest.write_text(json.dumps({f.name:f.stat().st_size for f in sorted(logs.glob("dats-escape-test-*.jsonl"))
                                        if int(re.search(r"test-(\d+)_",f.name)[1]) <= 11},indent=2))
    for name, size in json.loads(manifest.read_text()).items():
        n = int(re.search(r"test-(\d+)_", name)[1])
        with (logs/name).open("rb") as stream:
            lines = stream.read(size).splitlines()
        for line in lines:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            o = d.get("obs") or {}
            if "roundId" not in o or "turnNo" not in o:
                continue
            turns[n, o["roundId"]].setdefault(
                o["turnNo"],
                (
                    {k: o.get(k) or [] for k in ("mice", "enemy")},
                    d.get("cmd") or {"mice": []},
                ),
            )
    bins = defaultdict(Counter)
    test = []
    coverage = Counter()
    for (n, _), rr in turns.items():
        for t, (obs, cmd) in rr.items():
            if t + 1 not in rr or not obs["mice"]:
                continue
            e = focus_enemy(obs, cmd)
            if not e:
                continue
            coverage["visible"] += 1
            later = next((x for x in rr[t + 1][0]["enemy"] if x["id"] == e["id"]), None)
            if not later:
                continue
            coverage["tracked"] += 1

            def near(p, obs=obs):
                return min(distance(p, m["position"]) for m in obs["mice"])

            delta = near(later["position"]) - near(e["position"])
            dash = later.get("dashCooldown", 0) > e.get("dashCooldown", 0)
            label = 1 if dash or delta < 0 else 2 if delta > 0 else 0
            key = context(obs, cmd, e)
            if n <= 8:
                bins[key][label] += 1
            else:
                test.append((key, label))
    total = np.array([sum(c[i] for c in bins.values()) for i in range(3)])
    base = (total + 1) / (total.sum() + 3)
    weights = {
        k: (
            (np.array([v[i] for i in range(3)]) + 12 * base) / (sum(v.values()) + 12)
        ).tolist()
        for k, v in bins.items()
    }
    y = np.eye(3)[[a for k, a in test]]
    pred = np.array([weights.get(k, base) for k, a in test])
    out = {
        "order": ["unchanged_distance", "approach_or_dash", "retreat"],
        "base": base.tolist(),
        "weights": weights,
        "counts": {k: [c[i] for i in range(3)] for k, c in bins.items()},
        "coverage": coverage,
        "train": int(total.sum()),
        "test": len(test),
        "heldout_counts": y.sum(0).tolist(),
        "brier": float(np.square(pred - y).sum(1).mean()),
        "base_brier": float(np.square(base - y).sum(1).mean()),
    }
    (OUT / "responses.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
