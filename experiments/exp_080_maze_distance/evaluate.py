"""Compare maze-aware frontier distances on the same recorded seeds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from experiments.exp_059_evac_scout import evaluate as ev

def match(job):
    ev.OUT = Path(__file__).parent
    return ev.evaluate((*job, True, True, 8))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("variants", nargs="+", choices=ev.VARIANTS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[97901,97902,97903])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for report in pool.map(match, [(v,s) for s in args.seeds for v in args.variants]):
            print(report, flush=True)
