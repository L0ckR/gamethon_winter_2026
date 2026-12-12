"""Full, matched public-observation rounds against the previous individual policy."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
from pathlib import Path

from experiments.bc_live_league import COMBAT_OPPONENTS
from experiments.run_benchmark import run_server_match

OUT = Path(__file__).resolve().parent
PARENT_ID = "exp_035_bc_combat"
ARCH = "joint_cmpo_bc"


if __name__ == "__main__":
    mp.set_start_method("spawn")
    variants = {
        PARENT_ID: ("solo_history_bc", {"ckpt": str(OUT.parent / PARENT_ID / "best.pt")}),
        OUT.name: (ARCH, {"ckpt": str(OUT / "best.pt")}),
    }
    by_variant = {name: [] for name in variants}
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures = {
            pool.submit(run_server_match, (("joint-cmpo-full", arch, params, list(COMBAT_OPPONENTS) * 4,
                                           seed, 900, "server", False), OUT.name if name == OUT.name else False)): name
            for name, (arch, params) in variants.items() for seed in (20390, 20491)
        }
        for f in as_completed(futures):
            name = futures[f]
            row = f.result()
            row.pop("standings")
            custody = sum(row[field] for field in ("delivered_coins", "dropped_coins", "recalled_coins", "held_end"))
            if row["picked_coins"] != custody:
                raise RuntimeError(f"Unbalanced cargo for {name} on seed {row['seed']}")
            by_variant[name].append(row)
            path = OUT / "full_matches.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps({eid: sorted(games, key=lambda g: g["seed"])
                                       for eid, games in by_variant.items()}, indent=2))
            tmp.replace(path)
            print(name, row["seed"], row["rank"], row["score"], row["kills"], row["losses"],
                  row["delivered_coins"], row["collisions"], flush=True)
