"""Paired full-match evaluation. Keep simulation/team identifiers identical across selectors."""

import argparse
import json
from pathlib import Path

from experiments.bc_live_league import LEAGUE_OPPONENTS
from experiments.run_benchmark import run_single_match

OUT = Path(__file__).resolve().parent
BASE = OUT.parent / "exp_042_arena_return"


def match(mode, seed, teams=29, record=False):
    params = {
        "ckpt": str(BASE / ("parent.pt" if mode == "parent" else "current.pt")),
        "cover_attack": True,
        "avoid_loops": True,
        "attack_audit": True,
    }
    if mode.startswith("beam"):
        params.update(
            cuda_search_width=int(mode.split("-")[1]),
            beam_roots=int(mode.split("-")[2]),
            stall_recall=mode.endswith(("-recall", "-leaf")),
            beam_guard=2
            if mode.endswith(("-fog", "-recall", "-leaf"))
            else int(mode.endswith("-guard")),
        )
    if mode.endswith("-leaf"):
        fit = json.loads((OUT / "leaf.json").read_text())
        params["beam_leaf"] = [w * fit["gamma"] ** 4 for w in fit["weights"]]
    args = (
        "paired042",
        "joint_cmpo_bc",
        params,
        (LEAGUE_OPPONENTS * 2)[: teams - 1],
        seed,
        900,
        "large",
        record,
    )
    row = run_single_match(args, server_observations=True, reward_audit=True)
    if not mode.startswith("beam") and row["attack_funnel"].get("search_turns", 0):
        raise AssertionError("Control must use the original joint policy")
    row.pop("standings")
    row["teams"] = teams
    if record:
        replay = row.pop("replay")
        replay.update(exp_id=OUT.name, seed=seed, mode=mode)
        with (OUT / "replay.json").open("w") as stream:
            json.dump(replay, stream, separators=(",", ":"))
    (OUT / f"{mode}_{seed}.json").write_text(json.dumps(row, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--teams", type=int, choices=(25, 29), default=29)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("mode")
    parser.add_argument("seeds", type=int, nargs="+")
    args = parser.parse_args()
    for seed in args.seeds:
        match(args.mode, seed, args.teams, args.record)
