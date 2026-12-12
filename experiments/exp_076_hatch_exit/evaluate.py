"""Common-seed comparisons using the observed five-turn hatch timer on both sides."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from experiments.exp_059_evac_scout import evaluate as ev

def match(job):
    ev.OUT=Path(__file__).parent
    return ev.evaluate((*job, True, True, 8))

if __name__=="__main__":
    with ProcessPoolExecutor(6) as pool:
        for report in pool.map(match,[(variant,seed) for seed in range(97401,97404)
                                     for variant in ("patient_retry","leave_hatch")]):
            print(report,flush=True)
