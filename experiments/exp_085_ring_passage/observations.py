"""Summarize logged server terrain and loaded mice, with one vote per cell and round."""

import json
import math
from collections import Counter
from pathlib import Path

from experiments.exp_083_wall_evidence.audit import read


def observed_round(number):
    rows = read(number)
    floor, walls = set(), set()
    eligible, crossed = set(), set()
    band_ticks = 0
    inner_ticks = 0
    for t, row in sorted(rows.items()):
        obs = row["obs"]
        if obs["size"] != [823, 823]:
            continue
        floor.update(map(tuple, obs.get("cells") or []))
        walls.update(map(tuple, obs.get("walls") or []))
        for m in obs.get("mice") or []:
            if not m["pocket"]["coins"]:
                continue
            d = math.dist(m["position"], (411, 411))
            if 193 < d < 220:
                band_ticks += 1
                eligible.add(m["id"])
            if d <= 193:
                inner_ticks += 1
                crossed.add(m["id"])
    by_radius = {}
    for kind, points in (("floor", floor - walls), ("wall", walls - floor)):
        for p in points:
            r = round(math.dist(p, (411, 411)))
            if 190 <= r <= 209:
                by_radius.setdefault(r, Counter())[kind] += 1
    return {
        "through": max(rows),
        "loaded_mouse_turns_193_220": band_ticks,
        "loaded_mouse_turns_inside_193": inner_ticks,
        "loaded_ids_in_band": len(eligible),
        "loaded_ids_inside": len(crossed),
        "terrain_by_radius": by_radius,
    }


if __name__ == "__main__":
    data = {n: observed_round(n) for n in range(42, 54)}
    (Path(__file__).parent / "server_terrain.json").write_text(
        json.dumps(data, indent=2)
    )
