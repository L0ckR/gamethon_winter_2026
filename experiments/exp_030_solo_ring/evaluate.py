import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from experiments.evaluate_solo import OPPONENTS, register
from experiments.run_benchmark import run_single_match

if __name__=="__main__":
    eid="exp_030_solo_ring"
    jobs=[(eid,"solo_ring_hunter",{},OPPONENTS,seed,360,"large",False) for seed in range(9131,9135)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(run_single_match,jobs))
    Path(__file__).with_name("comparison.json").write_text(json.dumps(rows,indent=2))
    register(eid,"solo_ring_hunter",{},"Independent ring hunters with split patrol direction and loaded evacuation","exp_020_hydra_v3",rows)
    print([(r["score"],r["rank"]) for r in rows],flush=True)
