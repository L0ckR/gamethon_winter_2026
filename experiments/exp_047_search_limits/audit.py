"""Re-evaluate generation and pruning on the previous seventeen labelled positions."""

import json

from experiments.exp_046_root_budget.audit import FightModel, inspect, load_joint
from experiments.exp_046_root_budget.evaluate import OUT as PREVIOUS

from .evaluate import CONFIGS, OUT, config


def main():
    conf = config("r48w1024")
    model, _ = load_joint(conf["ckpt"], "cuda")
    fights = FightModel(conf["fight_model"])
    cases = []
    for old in json.loads((PREVIOUS / "audit.json").read_text()):
        case = inspect(
            old["seed"],
            model.eval(),
            fights,
            CONFIGS,
            old["best_passive"],
            {"r96w2048reserve": 4},
        )
        assert case and case["seed"] == old["seed"]
        historical = case["budgets"]["r48w1024"]
        reference = old["budgets"]["48"]
        assert historical["historical_offered"] == bool(reference["profitable"])
        assert historical["historical_survived"] == bool(
            reference["surviving_profitable"]
        )
        assert historical["historical_selected"] == reference["selected_profitable"]
        case["previously_pruned"] = (
            bool(reference["profitable"]) and not reference["surviving_profitable"]
        )
        cases.append(case)
    assert sum(c["previously_pruned"] for c in cases) == 5
    (OUT / "audit.json").write_text(json.dumps(cases, indent=2))


if __name__ == "__main__":
    main()
