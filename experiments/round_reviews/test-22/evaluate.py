import json
import sys
from pathlib import Path

import experiments.exp_050_giga_rl_v3.evaluate as ev

create = ev.create_agent


def make(name, params=None):
    if name == "giga_v3":
        return create(name, dict(params, adaptive_tactics=True))
    return create(name, params)


ev.create_agent = make
seed = int(sys.argv[1])
r = ev.run_match(seed, "experiments/round_reviews/test-21/v4_best.pt")
Path(f"experiments/round_reviews/test-22/adaptive_{seed}.json").write_text(
    json.dumps(r, indent=2)
)
