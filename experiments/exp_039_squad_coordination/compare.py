"""Paired check of planning arbitration with the unchanged combat BC weights."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path

from experiments.bc_live_league import COMBAT_OPPONENTS
from experiments.run_benchmark import run_server_match


if __name__ == "__main__":
    mp.set_start_method("spawn")
    out = Path(__file__).resolve().parent
    checkpoint = out.parent / "exp_035_bc_combat/best.pt"
    variants = {"per_mouse": False, "squad": True}
    jobs = [
        (("squad-coordination", "solo_history_bc", {
            "ckpt": str(checkpoint), "coordinate_paths": coordinate
        }, list(COMBAT_OPPONENTS) * 4, seed, 160, "large", False), False)
        for coordinate in variants.values() for seed in (35106, 35107)
    ]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(run_server_match, jobs))
    for row in rows:
        row.pop("standings")
    results = dict(zip(variants, (rows[:2], rows[2:])))
    (out / "comparison.json").write_text(json.dumps(results, indent=2))
    print({name: [(r["seed"], r["collisions"], r["healthy_steps"], r["losses"]) for r in results[name]]
           for name in results})
