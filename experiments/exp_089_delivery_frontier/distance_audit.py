"""Measure necessary remaining steps from real server positions, with two wall snapshots."""

import json
from pathlib import Path
import math
import numpy as np
from experiments.exp_083_wall_evidence.audit import read
from sim.pathfinder import bfs_distance_field

OUT = Path(__file__).parent
MID = "5bca8377-d775-401a-978c-8bf59b07c169"


def audit():
    rows = read(54)
    ticks = [841, 854, 860, 870, 879, 887, 899]
    positions = {
        t: next(m["position"] for m in rows[t]["obs"]["mice"] if m["id"] == MID)
        for t in ticks
    }
    walkable = np.ones((823, 823), dtype=np.uint8)
    snapshots = {}
    for t, r in sorted(rows.items()):
        for x, y in r["obs"].get("walls") or []:
            walkable[y, x] = 0
        if t in ticks:
            field = bfs_distance_field(walkable, np.array([411]), np.array([411]))
            snapshots[t] = {k: int(field[y, x]) for k, (x, y) in positions.items()}
    return {
        "round": 54,
        "mouse": MID,
        "positions": positions,
        "radii": {t: round(math.dist(p, (411, 411)), 1) for t, p in positions.items()},
        "min_steps_by_wall_snapshot": snapshots,
    }


if __name__ == "__main__":
    (OUT / "test54_bounds.json").write_text(json.dumps(audit(), indent=2))
