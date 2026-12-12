"""Measure cargo losses and repeat trap entries from consecutive accepted server turns."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path


def audit(paths):
    rows = defaultdict(dict)
    for path in sorted(paths, key=lambda p: p.name[-21:]):
        with path.open() as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if row.get("_type") != "turn":
                    continue
                obs = row["obs"]
                rows[obs["roundId"]][obs["turnNo"]] = path.name, row

    output = defaultdict(Counter)
    for states in rows.values():
        traps = {}
        for turn, (filename, row) in sorted(states.items()):
            obs = row["obs"]
            stats = output[filename]
            mice = {m["id"]: m for m in obs.get("mice", [])}
            center = tuple(n // 2 for n in obs["size"])
            stats["frames"] += 1
            if mice:
                stats["frames_with_mice"] += 1
            for mouse in mice.values():
                radius = round(math.dist(mouse["position"], center), 1)
                if mouse["pocket"]["coins"]:
                    stats["closest_loaded"] = min(stats.get("closest_loaded", radius), radius)
                stats["closest"] = min(stats.get("closest", radius), radius)
            if (turn + 1 not in states or row.get("move_http") != 200
                    or (row.get("move_resp") or {}).get("errors")):
                continue
            next_obs = states[turn + 1][1]["obs"]
            survivors = {m["id"]: m for m in next_obs.get("mice", [])}
            cmds = {m["id"]: m for m in row["cmd"].get("mice", [])}
            events = {}
            for move in next_obs.get("moves", []):
                mid = move["mouseId"]
                if mid not in mice:
                    continue
                who = mice[mid]
                cargo = who["pocket"]["coins"]
                reason = move.get("reason")
                if mid in survivors:
                    gained = survivors[mid]["pocket"]["coins"] - cargo
                    stats["observed_coin_gains"] += max(0, gained)
                elif cargo:
                    stats["observed_cargo_disappeared"] += cargo
                    stats[f"cargo_disappeared_{reason or 'unspecified'}"] += cargo
                    if who["hp"] <= 50 and who["pocket"]["cheese"] > 0:
                        stats["loaded_disappearances_with_heal_available"] += 1
                if reason not in ("trap", "teleport"):
                    continue
                path = cmds.get(mid, {}).get("path", [])
                steps = move.get("steps", 0)
                if reason == "trap":
                    pos = tuple(move["position"])
                elif 0 < steps <= len(path):
                    pos = tuple(path[steps - 1])
                elif steps == 0:
                    pos = tuple(who["position"])
                else:
                    continue
                stats["trap_contacts"] += 1
                if pos in traps and turn >= traps[pos]:
                    stats["known_active_trap_contacts"] += 1
                    if mid not in survivors:
                        stats["lost_cargo_at_known_active_trap"] += cargo
                if reason == "trap" and mid not in survivors:
                    # The arena also uses "trap" for fatal rolling ball impacts.
                    stats["trap_disappearances"] += 1
                if reason == "teleport" or mid in survivors or pos in traps:
                    events[pos] = turn + 6
            traps.update(events)
    return dict(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("round", type=int, nargs="+")
    args = parser.parse_args()
    logs = Path(__file__).resolve().parents[1] / "live_logs"
    paths = [p for n in args.round for p in logs.glob(f"dats-escape-test-{n}_*.jsonl")]
    print(json.dumps(audit(paths), ensure_ascii=False, indent=2))
