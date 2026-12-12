"""Structural audit of synthetic alternatives before any use in training."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

FEATURES = ("ego", "global", "allies", "ally_mask", "enemies", "enemy_mask",
            "cands", "cand_mask", "action_mask")


def audit(paths):
    report, seeds_seen, inputs_seen = {}, set(), set()
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            actions, rewards, mask = [data[k] for k in ("branch_actions", "branch_returns", "branch_mask")]
            if actions.shape != rewards.shape or mask.shape != actions.shape or actions.ndim not in (2, 3):
                raise ValueError(f"{path}: branch arrays do not agree")
            if mask.dtype != np.bool_:
                raise ValueError(f"{path}: branch mask must be boolean")
            legal = data["action_mask"]
            shape = (len(actions),) + (1,) * (actions.ndim - 1)
            rows = np.broadcast_to(np.arange(len(actions)).reshape(shape), actions.shape)
            used = actions[mask]
            if ((used < 0) | (used >= legal.shape[1])).any() or not legal[rows[mask], used].all():
                raise ValueError(f"{path}: illegal branch action")
            if not np.isfinite(rewards[mask]).all():
                raise ValueError(f"{path}: branch returns must be finite")
            if (actions[~mask] != -1).any():
                raise ValueError(f"{path}: unscored branch has an action ID")
            for ids, valid in zip(actions.reshape(-1, actions.shape[-1]), mask.reshape(-1, mask.shape[-1])):
                selected = ids[valid]
                if len(selected) < 2 or len(set(selected)) != len(selected):
                    raise ValueError(f"{path}: response needs at least two distinct scored actions")
            seeds = set(map(int, data["seed"]))
            if seeds_seen & seeds:
                raise ValueError(f"{path}: maze seeds overlap another split")
            seeds_seen |= seeds
            features = [data[key] for key in FEATURES]
            input_keys = set()
            for idx in range(len(actions)):
                digest = hashlib.blake2b(digest_size=16)
                for values in features:
                    digest.update(values[idx].tobytes())
                input_keys.add(digest.digest())
            report[path.stem] = {
                "groups": len(actions), "maze_seeds": len(seeds),
                "scored_branches": int(mask.sum()), "families": dict(Counter(data["scenario"].tolist())),
                "distinct_policy_inputs": len(input_keys),
                "cross_split_duplicate_inputs": len(input_keys & inputs_seen),
            }
            inputs_seen |= input_keys
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    print(json.dumps(audit(parser.parse_args().paths), indent=2))
