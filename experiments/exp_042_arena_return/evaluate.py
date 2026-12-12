"""Full, matched 900-turn 29-team games before and after the tactical stage."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import json
import sys
from experiments.bc_live_league import LEAGUE_OPPONENTS
from experiments.exp_042_arena_return.train import OUT
from experiments.run_benchmark import run_single_match

def match(job):
    ckpt,seed=job
    args=("paired042","joint_cmpo_bc",dict(ckpt=str(OUT/ckpt),cover_attack=True,avoid_loops=True,attack_audit=True),
          LEAGUE_OPPONENTS*2,seed,900,"large",False)
    r=run_single_match(args,server_observations=True,reward_audit=True,
                       stream_variant=OUT.name if ckpt=="tactics.pt" and seed==20779 else None)
    r.pop("standings")
    return r

if __name__=="__main__":
    ckpt=sys.argv[1]
    with ProcessPoolExecutor(2,mp_context=get_context("spawn")) as workers:
        rows=list(workers.map(match,[(ckpt,seed) for seed in (20779,20780)]))
    (OUT/(ckpt.split(".")[0]+"_matches.json")).write_text(json.dumps(rows,indent=2))
