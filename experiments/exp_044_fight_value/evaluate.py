"""Predeclared fresh paired evaluation, 25 teams and the same round ID for both arms."""

import json
import sys
from pathlib import Path

from experiments.exp_043_cuda_beam.evaluate import (
    BASE,
    LEAGUE_OPPONENTS,
    run_single_match,
)

OUT = Path(__file__).resolve().parent
SEEDS = (441301, 441302, 441303, 441304)


def match(arm, seed):
    assert seed in SEEDS and arm in ("043", "044")
    params = {
        "ckpt": str(BASE / "current.pt"),
        "cuda_search_width": 32,
        "beam_roots": 12,
        "beam_guard": 2,
        "stall_recall": True,
        "cover_attack": True,
        "avoid_loops": True,
        "attack_audit": True,
    }
    if arm == "044":
        params["fight_model"] = str(OUT / "model.json")
    from .audit import Audit

    audit = Audit() if arm == "044" else None
    params["trace_fights"] = bool(audit)
    args = (
        "paired044",
        "joint_cmpo_bc",
        params,
        (LEAGUE_OPPONENTS * 2)[:24],
        seed,
        900,
        "large",
        arm == "044" and seed == SEEDS[0],
    )
    r = run_single_match(
        args, server_observations=True, reward_audit=True, observe_decision=audit
    )
    if "replay" in r:
        replay = r.pop("replay")
        replay.update(exp_id=OUT.name, seed=seed)
        with (OUT / "replay.json").open("w") as f:
            json.dump(replay, f, separators=(",", ":"))
    if audit:
        (OUT / f"fights_{seed}.json").write_text(json.dumps(audit.rows, indent=2))
    r.pop("standings")
    (OUT / f"{arm}_{seed}.json").write_text(json.dumps(r, indent=2))


if __name__ == "__main__":
    for seed in map(int, sys.argv[2:]):
        match(sys.argv[1], seed)
