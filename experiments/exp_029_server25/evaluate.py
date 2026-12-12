from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
import json
from experiments.run_benchmark import run_single_match
from experiments.evaluate_solo import OPPONENTS,register

if __name__=="__main__":
    d=Path(__file__).resolve().parent
    params={"ckpt":str(d/"best.pt")}
    jobs=[(d.name,"solo_history_bc",params,OPPONENTS,seed,360,"large",False) for seed in range(9131,9135)]
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(run_single_match,jobs))
    (d/"comparison.json").write_text(json.dumps(rows,indent=2))
    register(d.name,"solo_history_bc",params,"Server-scale BC; 25-team demonstrations, independent action history","exp_027_solo_history",rows)
    print([(r["score"],r["rank"]) for r in rows],flush=True)
