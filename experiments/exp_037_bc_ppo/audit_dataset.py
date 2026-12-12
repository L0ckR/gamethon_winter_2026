"""Validate deployment-shaped BC tensors and dataset separation."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from ml.features import (
    ALLY_DIM, CAND_DIM, ENEMY_DIM, GLOBAL_DIM, GRID_CHANNELS, GRID_SIZE,
    MAX_ALLIES, MAX_CANDS, MAX_ENEMIES, NUM_ACTIONS,
)

SHAPES = {
    "ego": (GRID_CHANNELS, GRID_SIZE, GRID_SIZE),
    "global": (GLOBAL_DIM,),
    "allies": (MAX_ALLIES, ALLY_DIM),
    "ally_mask": (MAX_ALLIES,),
    "enemies": (MAX_ENEMIES, ENEMY_DIM),
    "enemy_mask": (MAX_ENEMIES,),
    "cands": (MAX_CANDS, CAND_DIM),
    "cand_mask": (MAX_CANDS,),
    "action_mask": (NUM_ACTIONS,),
}


def audit(path):
    with np.load(path, allow_pickle=False) as data:
        actions = data["action"]
        scenarios = data["scenario"]
        n = len(actions)
        if not n or scenarios.shape != (n,) or not np.issubdtype(actions.dtype, np.integer):
            raise ValueError(f"{path}: invalid action or scenario column")
        arrays = {key: data[key] for key in SHAPES}
        for key, shape in SHAPES.items():
            value = arrays[key]
            if value.shape != (n, *shape) or not np.isfinite(value).all():
                raise ValueError(f"{path}: invalid shape or nonfinite values in {key}")
            if key.endswith("_mask") and value.dtype != np.bool_:
                raise ValueError(f"{path}: {key} must have boolean dtype")
        if actions.shape != (n,) or not ((0 <= actions) & (actions < NUM_ACTIONS)).all():
            raise ValueError(f"{path}: out-of-range action")
        if not arrays["action_mask"][np.arange(n), actions].all():
            raise ValueError(f"{path}: action disabled by mask")
        if "bad_action" in data:
            negative = data["bad_action"]
            if negative.shape != (n,) or not np.issubdtype(negative.dtype, np.integer):
                raise ValueError(f"{path}: invalid bad-action column")
            has_negative = negative >= 0
            if (negative < -1).any() or (negative >= NUM_ACTIONS).any() or (negative == actions).any():
                raise ValueError(f"{path}: invalid counterfactual action")
            if not arrays["action_mask"][has_negative, negative[has_negative]].all():
                raise ValueError(f"{path}: counterfactual action excluded by the mask")
        features = {}
        conflicting = 0
        for i in range(n):
            digest = hashlib.blake2b(digest_size=16)
            for value in arrays.values():
                digest.update(value[i].tobytes())
            before = features.setdefault(digest.digest(), int(actions[i]))
            conflicting += int(before != actions[i])
        seeds = None
        if "seed" in data:
            if data["seed"].shape != (n,) or not np.issubdtype(data["seed"].dtype, np.integer):
                raise ValueError(f"{path}: invalid maze seed column")
            seeds = set(map(int, data["seed"]))
        return features, seeds, {
            "rows": n, "distinct_inputs": len(features), "conflicting_labels": conflicting,
            "scenarios": dict(Counter(scenarios.tolist())),
            "actions": dict(Counter(actions.tolist())),
        }


def verify(paths):
    splits, seen_features, seen_seeds = {}, set(), set()
    for path in paths:
        features, seeds, info = audit(path)
        overlapping_inputs = len(seen_features.intersection(features))
        overlapping_seeds = len(seen_seeds.intersection(seeds)) if seeds is not None else None
        if overlapping_seeds:
            raise ValueError(f"{path}: maze seeds overlap another split")
        splits[path.stem] = dict(info, cross_split_duplicate_inputs=overlapping_inputs,
                                 cross_split_maze_seeds=overlapping_seeds)
        seen_features.update(features)
        if seeds is not None:
            seen_seeds.update(seeds)
    return splits


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("splits", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.splits), indent=2))
