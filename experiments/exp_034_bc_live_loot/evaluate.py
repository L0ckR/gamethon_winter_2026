"""Full 25-team paired matches. Count custody episodes, including bag pickups."""
import argparse
import json
from pathlib import Path

from experiments.evaluate_solo import register
from experiments.run_benchmark import evaluate_full_rounds

OUT = Path(__file__).resolve().parent
VARIANTS = {
    "control": ("ppo_mobile_solo", OUT.parent / "exp_032_event_reward/route.pt"),
    "parent": ("solo_history_bc", OUT.parent / "exp_029_server25/best.pt"),
    "bc": ("solo_history_bc", OUT / "best.pt"),
}


def evaluate(name):
    arch, checkpoint = VARIANTS[name]
    params = {"ckpt": str(checkpoint)}
    if name == "bc":
        params["delivery_targets"] = True
    variant = {"bc": OUT.name, "parent": "exp_029_server25", "control": "exp_033_ppo_delivery_control"}[name]
    rows = evaluate_full_rounds(variant, arch, params)
    file_name = "bc_verified_server.json" if name == "bc" else name + "_server.json"
    (OUT / file_name).write_text(json.dumps(rows, indent=2))
    if name == "bc":
        register(OUT.name, arch, params, "BC fine-tuned on archived live observations; two full 25-team maps",
                 "exp_029_server25", rows)


if __name__ == "__main__":
    import multiprocessing as mp
    mp.set_start_method("spawn")
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=VARIANTS)
    evaluate(parser.parse_args().name)
