"""Measure friendly command conflicts on observed live turns."""
import argparse
from collections import Counter
import json
from pathlib import Path

from agents.memory import WorldMemory
from agents.squad_paths import coordinate_paths
from sim.engine import _resolve_collisions


def projected_collisions(mice, commands):
    starts = {m["id"]: tuple(m["position"]) for m in mice}
    paths = {m["id"]: [tuple(p) for p in m["path"]] for m in commands
             if m["id"] in starts and m.get("path") and not m.get("target")}
    standing = {pos for mid, pos in starts.items() if mid not in paths}
    return len(_resolve_collisions(paths, starts, standing)[1])


def audit(log):
    counts = Counter()
    mem = WorldMemory()
    for line in log.open():
        row = json.loads(line)
        if row.get("_type") != "turn":
            continue
        obs, cmd = row["obs"], row["cmd"]
        mem.update(obs)
        mice = obs.get("mice") or []
        commands = cmd.get("mice") or []
        proposed = coordinate_paths(obs, commands, mem)
        counts["turns"] += 1
        counts["server_collisions"] += sum(m.get("reason") == "collision" for m in obs.get("moves", []))
        counts["server_collisions_zero_steps"] += sum(m.get("reason") == "collision" and not m.get("steps")
                                                     for m in obs.get("moves", []))
        counts["projected_friendly_conflicts_before"] += projected_collisions(mice, commands)
        counts["projected_friendly_conflicts_after"] += projected_collisions(mice, proposed)
        counts["planned_walk_steps_before"] += sum(len(m.get("path", [])) for m in commands if not m.get("target"))
        counts["planned_walk_steps_after"] += sum(len(m.get("path", [])) for m in proposed if not m.get("target"))
        mem.last_cmd_paths = {m["id"]: m["path"] for m in commands if m.get("path")}
    return dict(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    print(json.dumps(audit(parser.parse_args().log), indent=2))
