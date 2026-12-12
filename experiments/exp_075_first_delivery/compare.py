"""Run full paired games with fresh seeds and report first deliveries by expedition."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from experiments.exp_059_evac_scout import evaluate as ev

def match(job):
    ev.OUT = Path(__file__).parent
    return ev.evaluate((*job, True, True, 8))

if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        for report in pool.map(match, [(sys.argv[1], int(seed)) for seed in sys.argv[2:]]):
            print(report, flush=True)
