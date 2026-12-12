"""Interleaved end-to-end decisions on the same recorded public observations."""

import json
import random
import time
from itertools import islice

import numpy as np
import torch

from agents.archetypes import create_agent

from .evaluate import OUT, params


def measure(budgets, configurations, out):
    source = (
        OUT.parent
        / "live_logs"
        / "dats-escape-test-12_exp_045_beam_budget_20261211_232000.jsonl"
    )
    budgets = list(budgets)
    agents = {n: create_agent("joint_cmpo_bc", configurations(n)) for n in budgets}
    rng = random.Random(46)
    rows = []
    with source.open() as stream:
        obs_rows = (
            r["obs"]
            for line in stream
            if (r := json.loads(line)).get("think_ms") is not None
        )
        for i, obs in enumerate(islice(obs_rows, 100)):
            rng.shuffle(budgets)
            elapsed = {}
            for n in budgets:
                torch.cuda.synchronize()
                start = time.perf_counter()
                agents[n].act(obs)
                torch.cuda.synchronize()
                elapsed[n] = (time.perf_counter() - start) * 1000
            if i >= 10:
                rows.append(
                    {
                        "turn": obs["turnNo"],
                        "enemy": bool(obs.get("enemy")),
                        "ms": elapsed,
                    }
                )
    assert len(rows) == 90
    summary = {n: float(np.percentile([r["ms"][n] for r in rows], 95)) for n in budgets}
    (out / "latency.json").write_text(
        json.dumps({"source": source.name, "p95_ms": summary, "rows": rows}, indent=2)
    )


if __name__ == "__main__":
    measure((12, 24, 48), params, OUT)
