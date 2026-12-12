"""Measure whole-device utilization during sustained searches on archived positions."""

import json
import pickle
import subprocess
import threading
import time

import numpy as np

from experiments.exp_043_cuda_beam.selector import choose_plan
from experiments.exp_044_fight_value.policy import FightModel

from .evaluate import OUT, PARENT


def measure(run, seconds=6):
    monitor = subprocess.Popen(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu",
            "--format=csv,noheader,nounits",
            "-i",
            "0",
            "-lms",
            "200",
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    samples = []

    def collect():
        for line in monitor.stdout:
            if line.strip().isdigit():
                samples.append(int(line.strip()))

    reader = threading.Thread(target=collect)
    reader.start()
    start = time.perf_counter()
    latencies = []
    try:
        while time.perf_counter() - start < seconds:
            tick = time.perf_counter()
            run(len(latencies))
            latencies.append((time.perf_counter() - tick) * 1000)
    finally:
        monitor.terminate()
        reader.join()
        monitor.wait()
    samples = samples[5:]
    return {
        "util_avg": float(np.mean(samples)),
        "samples": samples,
        "calls": len(latencies),
        "p95_ms": float(np.percentile(latencies, 95)),
    }


def main():
    cases = []
    for path in sorted((PARENT / "forks").glob("*.pkl")):
        obs, mem, plans, *_ = pickle.loads(path.read_bytes())
        cases.append((obs, mem, plans, np.load(path.with_suffix(".npy"))))
    model = FightModel(PARENT / "model.json")
    results = {"background": measure(lambda _: time.sleep(0.1))}
    for width, depth in ((32, 4), (1024, 6), (1024, 12)):

        def search(i, width=width, depth=depth):
            return choose_plan(
                *cases[i % len(cases)], width, 2, fight_model=model, depth=depth
            )

        search(0)
        results[f"w{width}d{depth}"] = measure(search)
    (OUT / "gpu_profile.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
