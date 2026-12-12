"""Full paired matches, one immutable checkpoint per run."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from experiments.run_benchmark import run_single_match
from experiments.bc_live_league import LEAGUE_OPPONENTS

OUT = Path(__file__).resolve().parent
def match(job):
    path, seed, cover, scale = job
    params = dict(ckpt=str(path), attack_audit=True, cover_attack=cover)
    rivals = (LEAGUE_OPPONENTS * 2)[:24]
    result = run_single_match(("paired041", "joint_cmpo_bc", params, rivals, seed, 900, scale, False),
                              reward_audit=True, server_observations=True,
                              stream_variant=OUT.name if cover and seed == 20390 else None)
    result.pop("standings")
    return result

if __name__ == "__main__":
    path = Path(sys.argv[1]).resolve()
    scale = sys.argv[2] if len(sys.argv)>2 else "server"
    suffix = "" if scale == "server" else "_" + scale
    with ProcessPoolExecutor(2, mp_context=get_context("spawn")) as workers:
        rows = list(workers.map(match, [(path, s, path.parent == OUT, scale) for s in (20390,20491)]))
    (OUT / (path.parent.name + "_" + path.stem + suffix + "_matches.json")).write_text(json.dumps(rows, indent=2))
