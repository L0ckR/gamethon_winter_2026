"""Fit the four-turn death model from saved arena and log responses (NumPy).

Run from the repository root with python3 ml/train.py. The last three observed
rounds are reserved for evaluation. Supply --before with a UTC timestamp to
freeze the source data while the watcher is running.
"""

import argparse
import bisect
import json
import math
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
HORIZON = 4
DEATH = re.compile(r"mouse (\S+) died at ")


def load(archive, before):
    rounds = {}
    deaths = defaultdict(set)
    for path in sorted(archive.glob("*.json")):
        entry = json.loads(path.read_bytes())
        if entry.get("httpStatus") != 200 or entry.get("error"):
            continue
        timestamp = datetime.fromisoformat(entry["completedAt"]).timestamp()
        if timestamp >= before:
            continue
        data = entry["response"]
        if entry["path"] == "/api/logs":
            for event in data:
                match = DEATH.match(event["message"])
                if match:
                    deaths[match[1]].add(datetime.fromisoformat(event["time"]).timestamp())
        elif entry["path"] == "/api/arena" and data.get("roundId"):
            turns = rounds.setdefault(data["roundId"], {})
            if data["turnNo"] in turns:
                continue
            # Retain only the fields needed to generate examples.
            turns[data["turnNo"]] = {
                "time": timestamp,
                "size": data["size"],
                "mice": {m["id"]: m for m in data.get("mice", [])},
                "moves": {m["mouseId"]: m for m in data.get("moves", [])},
                "enemies": [m["position"] for m in data.get("enemy", [])],
                "balls": [t["position"] for t in data.get("traps", []) if t["type"] == "ball"],
            }
    return rounds, {k: sorted(v) for k, v in deaths.items()}


def outcome(mouse_id, future, deaths):
    for turn in future:
        if mouse_id in turn["mice"]:
            continue
        move = turn["moves"].get(mouse_id, {})
        if move.get("action") == "recall" or move.get("reason") == "recalled":
            return None
        if move.get("alive") is False:
            return 1
        # If the mouse had no order, require separate evidence of its death.
        times = deaths.get(mouse_id, [])
        index = bisect.bisect_left(times, turn["time"] - 3)
        if index < len(times) and times[index] <= turn["time"]:
            return 1
        return None
    return 0


def features(mouse, turn):
    x, y = mouse["position"]
    width, height = turn["size"]
    radius = math.hypot(x - width // 2, y - height // 2) / (width // 2)

    def nearby(positions):
        return sum(abs(x - a) + abs(y - b) <= 12 for a, b in positions)

    hp = mouse["hp"]
    return {
        "f.HP / 100": hp / 100,
        "indicator(f.HP <= 50)": hp <= 50,
        "indicator(f.HP <= 75)": hp <= 75,
        "min(f.Cheese, 1)": min(mouse["pocket"]["cheese"], 1),
        "f.Cap": int(mouse["equipment"]["cap"] > 0),
        "f.Armor": int(mouse["equipment"]["armor"] > 0),
        "f.Speed / 10": mouse["speed"] / 10,
        "f.Immunity / 5": mouse["immunityTurns"] / 5,
        "min(f.Enemies, 5)": min(nearby(turn["enemies"]), 5),
        "min(f.Balls, 2)": min(nearby(turn["balls"]), 2),
        "f.Radius": radius,
        "indicator(f.Radius > 0.96)": radius > 0.96,
        "min(f.Coins, 5) / 5": min(mouse["pocket"]["coins"], 5) / 5,
    }


def dataset(rounds, deaths):
    rows = []
    for turns in rounds:
        for number, turn in turns.items():
            future = [turns.get(number + i) for i in range(1, HORIZON + 1)]
            if None in future:
                continue
            for mouse_id, mouse in turn["mice"].items():
                label = outcome(mouse_id, future, deaths)
                if label is not None:
                    values = features(mouse, turn)
                    rows.append((1., *values.values(), label))
    if not rows:
        raise ValueError("No complete four-turn examples found in split")
    data = np.asarray(rows, dtype=float)
    return data[:, :-1], data[:, -1], list(values)


def sigmoid(scores):
    return 1 / (1 + np.exp(-scores))


def fit(x, y):
    # Ridge logistic regression, with an unpenalized intercept.
    coefficients = np.zeros(x.shape[1])
    ridge = np.eye(x.shape[1]) * 2
    ridge[0, 0] = 0
    for _ in range(40):
        prob = sigmoid(x @ coefficients)
        gradient = x.T @ (prob - y) + ridge @ coefficients
        hessian = (x.T * (prob * (1 - prob))) @ x + ridge
        update = np.linalg.solve(hessian, gradient)
        coefficients -= update
        if np.max(np.abs(update)) < 1e-8:
            return coefficients
    raise ValueError("Logistic regression failed to converge")


def fit_risk(x, y, names):
    # Visible threats can be avoided by the historical bot. Avoid ranking
    # a route as safer solely because its mouse sees more of them.
    coefficients = fit(x, y)
    threats = [names.index(name) + 1 for name in ("min(f.Balls, 2)", "min(f.Enemies, 5)")]
    active = np.ones(len(coefficients), dtype=bool)
    while any(coefficients[index] < 0 for index in threats):
        index = min(threats, key=lambda i: coefficients[i])
        active[index] = False
        coefficients[index] = 0
        coefficients[active] = fit(x[:, active], y)
    return coefficients


def evaluate(name, labels, prob):
    brier = np.mean((labels - prob) ** 2)
    loss = -np.mean(labels * np.log(prob) + (1 - labels) * np.log1p(-prob))
    print(f"{name}: Brier={brier:.5f}, log loss={loss:.5f}, mean risk={prob.mean():.2%}")


def export(coefficients, names, output):
    lines = []
    for expr, weight in zip(names, coefficients[1:]):
        if weight == 0:
            continue
        op = "+=" if weight >= 0 else "-="
        lines.append(f"\tz {op} {abs(weight):.12g} * ({expr})")
    source = f'''// Code generated by ml/train.py. DO NOT EDIT.

package strategy

import "math"

// Enemies and Balls count visible threats within Manhattan distance 12.
// Radius is distance to center divided by half the map width.
type riskFeatures struct {{
	HP, Cheese, Cap, Armor, Speed, Immunity float64
	Enemies, Balls, Radius, Coins           float64
}}

// riskEstimate predicts death in four turns under the historical policy.
func riskEstimate(f riskFeatures) float64 {{
	indicator := func(condition bool) float64 {{
		if condition {{
			return 1
		}}
		return 0
	}}
	z := {coefficients[0]:.12g}
{chr(10).join(lines)}
	return 1 / (1 + math.Exp(-z))
}}
'''
    output.write_text(source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "game-data")
    parser.add_argument("--output", type=Path, default=ROOT / "strategy" / "risk_model.go")
    parser.add_argument("--before", type=datetime.fromisoformat)
    parser.add_argument("--holdout", type=int, default=3)
    args = parser.parse_args()
    if args.before and args.before.tzinfo is None:
        parser.error("--before must include a time zone")
    rounds, deaths = load(args.archive, args.before.timestamp() if args.before else math.inf)
    if not 0 < args.holdout < len(rounds):
        parser.error("Need at least one training and one test round")
    groups = list(rounds.values())
    x, y, names = dataset(groups[:-args.holdout], deaths)
    test, labels, _ = dataset(groups[-args.holdout:], deaths)
    print(f"Train: {len(rounds) - args.holdout} rounds, {len(y)} examples, {y.sum():g} positives")
    print(f"Test: {list(rounds)[-args.holdout:]}, {len(labels)} examples, {labels.sum():g} positives")
    coefficients = fit_risk(x, y, names)
    predictions = sigmoid(test @ coefficients)
    evaluate("Training prevalence", labels, np.full_like(labels, y.mean()))
    evaluate("HP only", labels, sigmoid(test[:, :4] @ fit(x[:, :4], y)))
    evaluate("Full model", labels, predictions)
    edges = [0, 0.02, 0.05, 0.1, 0.2, 1]
    for lo, hi in zip(edges, edges[1:]):
        selected = (lo <= predictions) & (predictions < hi)
        if selected.any():
            print(f"n={selected.sum()}, forecast={predictions[selected].mean():.2%}, "
                  f"observed={labels[selected].mean():.2%}")
    export(coefficients, names, args.output)


if __name__ == "__main__":
    main()
