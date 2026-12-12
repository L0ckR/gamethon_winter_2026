"""Full rounds with the same maps and rivals for every variant."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from experiments.exp_059_evac_scout import evaluate as ev


def match(job):
    ev.OUT = Path(__file__).parent
    choices = []

    def observe(engine, agents, commands, focus):
        choices.extend(agents[focus].portal_plans)

    result = ev.evaluate((*job, True, True, 8), decision_observer=observe)
    if "portal" in job[0]:
        (ev.OUT / f"decisions_{job[0]}_{job[1]}.json").write_text(
            json.dumps(choices, indent=2)
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "variants",
        nargs="*",
        default=["portal_detour", "patient_retry", "hatch_deadline", "portal_only", "portal_known_walk"],
    )
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for report in pool.map(
            match,
            [(variant, s) for s in [97501, 97502, 97503] for variant in args.variants],
        ):
            print(report, flush=True)
