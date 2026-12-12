"""Compare the combat BC and its parent on paired held-out combat maps."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from experiments.bc_live_league import COMBAT_OPPONENTS
from experiments.evaluate_solo import register
from experiments.run_benchmark import run_server_match

OUT = Path(__file__).resolve().parent
PARENT = "exp_034_bc_live_loot"


def evaluate():
    params = {
        PARENT: {"ckpt": str(OUT.parent / PARENT / "best.pt"), "delivery_targets": True},
        OUT.name: {"ckpt": str(OUT / "best.pt")},
    }
    opponent_roster = list(COMBAT_OPPONENTS) * 4
    seeds = (35100, 35101)
    variants = [eid for eid in params for _ in seeds]
    tasks = [
        (("bc-combat-compare", "solo_history_bc", opts, opponent_roster, seed, 260, "large", False),
         eid if eid == OUT.name else False)
        for eid, opts in params.items() for seed in seeds
    ]
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run_server_match, tasks))
    by_variant = {eid: [] for eid in params}
    for eid, row in zip(variants, results):
        by_variant[eid].append(row)
    (OUT / "comparison.json").write_text(json.dumps(by_variant, indent=2))
    register(OUT.name, "solo_history_bc", params[OUT.name],
             "BC combat fine-tune with extra weight on surviving credited attacks",
             PARENT, by_variant[OUT.name])


if __name__ == "__main__":
    import multiprocessing as mp
    mp.set_start_method("spawn")
    evaluate()
