"""Score yesterday's ball sightings against later observations on fully mapped tracks."""
import json
from collections import Counter, defaultdict
from pathlib import Path
from experiments.stats_scraper import ROOT, atomic_write

OUT = Path(__file__).resolve().parent


def read_round(number):
    rows = {}
    paths = (ROOT / "experiments/live_logs").glob(f"dats-escape-test-{number}_*.jsonl")
    for path in sorted(paths, key=lambda p: p.name[-21:]):
        with path.open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    break
                record = json.loads(line)
                if record.get("_type") == "turn":
                    obs = record["obs"]
                    rows[obs["turnNo"]] = obs
    return rows


def track(position, axis, floor, walls):
    bounds = []
    for sign in (-1, 1):
        p = list(position)
        while tuple(p) in floor:
            p[axis] += sign
        if tuple(p) not in walls:
            return None
        bounds.append(p[axis] - sign)
    if bounds[0] < bounds[1]:
        return axis, position[1-axis], *bounds


def forecast(lane, anchor, turn, offset=0):
    axis, fixed, lo, hi = lane
    last, position, sign = anchor
    width = hi-lo
    phase = (sign*(position-lo) + 6*(turn-last) + offset) % (2*width)
    coordinate = lo + min(phase, 2*width-phase)
    return (coordinate, fixed) if axis == 0 else (fixed, coordinate)


def audit(number, impacts=None):
    rows = read_round(number)
    floor, walls, ambiguous = set(), set(), set()
    anchors = {}
    metrics = defaultdict(Counter)
    misses = []
    coverage = []
    for t, obs in sorted(rows.items()):
        visible = set(map(tuple, obs.get("cells") or []))
        sightings = defaultdict(list)
        balls = set()
        for b in obs.get("traps") or []:
            if b["type"] != "ball" or b.get("active") is False:
                continue
            p = tuple(b["position"])
            axis = int(b["facing"] in ("up", "down"))
            balls.add((axis, p))
            sightings[axis].append((p, 1 if b["facing"] in ("right","down") else -1))
        for lane, anchor in list(anchors.items()):
            coordinate = forecast(lane, anchor, t)
            if coordinate not in visible:
                continue
            age = t-anchor[0]
            bucket = "1" if age == 1 else "2-9" if age < 10 else "10-49" if age < 50 else "50+"
            counts = metrics[bucket]
            counts["visible_predictions"] += 1
            if (lane[0], coordinate) in balls:
                counts["correct"] += 1
            else:
                del anchors[lane]
                if len(misses) < 30:
                    misses.append(dict(t=t, age=age, lane=lane, expected=coordinate))
        floor.update(visible)
        walls.update(map(tuple, obs.get("walls") or []))
        grouped = defaultdict(list)
        for axis, items in sightings.items():
            for p, sign in items:
                lane = track(p, axis, floor, walls)
                if lane:
                    grouped[lane].append((t,p[axis],sign))
        for lane, values in grouped.items():
            if len(values)>1:
                ambiguous.add(lane)
                anchors.pop(lane,None)
            else:
                anchors[lane] = values[0]
        for event in (impacts or {}).get(t, []):
            hits = [t-anchor[0] for lane,anchor in anchors.items()
                    if any(forecast(lane,anchor,t,offset)==tuple(event["cell"]) for offset in range(7))]
            coverage.append({**event,"prediction_age":min(hits,default=None)})
    return dict(coverage=coverage,round=number, through=max(rows,default=None), metrics=metrics, misses=misses, ambiguous_tracks=len(ambiguous))


if __name__ == "__main__":
    rounds=[audit(n) for n in range(49,58)]
    atomic_write(OUT/"ball_phase_accuracy.json", {"rounds":rounds})
    for k in ("1","2-9","10-49","50+"):
        print(k,sum((r["metrics"][k] for r in rounds),Counter()))
