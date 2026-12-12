"""Compare decisions in the recorded cycle on the same chronological server observations."""
import argparse
import json
from pathlib import Path
import time

from agents.archetypes import create_agent

def evaluate(arch, rows):
    agent = create_agent(arch, {})
    previous = None
    known_choices = reversals = misses = 0
    durations = []
    for row in rows:
        obs = row["obs"]
        turn = obs["turnNo"]
        if previous is not None:
            current = previous["obs"]["turnNo"] + 1 == turn and previous["move_http"] == 200
            agent.mem.last_cmd_paths = {
                m["id"]: m["path"] for m in previous["cmd"].get("mice", []) if m.get("path")
            } if current else {}
        start = time.perf_counter()
        cmd = agent.act(obs)
        durations.append(1000 * (time.perf_counter() - start))
        if previous and turn >= 180 and previous["obs"]["turnNo"] + 1 == turn:
            last = {m["id"]: m for m in previous["obs"].get("mice", [])}
            mice = {m["id"]: m for m in obs.get("mice", [])}
            for mouse in cmd["mice"]:
                path = mouse.get("path", [])
                mid = mouse["id"]
                if not path or mid not in last or mid not in mice:
                    continue
                known_choices += 1
                reversals += path[-1] == last[mid]["position"]
                steps = [mice[mid]["position"]] + path
                misses += int(any(abs(b[0]-a[0])+abs(b[1]-a[1]) != 1
                                  for a, b in zip(steps, steps[1:])))
        previous = row
    return {"frames": len(rows), "movement_decisions_in_cycle": known_choices,
            "returns_to_previous_turn_position": reversals, "invalid_steps": misses,
            "p95_ms": round(sorted(durations[1:])[int(.95*(len(durations)-1))], 2)}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    rows = []
    for line in args.log.read_text().splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("_type") == "turn" and row["obs"]["turnNo"] <= 229:
            rows.append(row)
    result = {arch: evaluate(arch, rows) for arch in ("evac_scout", "waypoint_scout")}
    print(json.dumps(result, indent=2))
