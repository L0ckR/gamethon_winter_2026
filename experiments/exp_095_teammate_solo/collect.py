"""Finish this two-round server trial and save the scorer's post-round revisions."""
import csv
import json
from pathlib import Path
import time

from experiments.exp_083_wall_evidence.live import summarize
from experiments.exp_095_teammate_solo.carriers import report
from experiments.exp_100_ball_phase.scorecard import OUT as PHASE_OUT, report as phase_scorecard
from experiments.stats_scraper import ROOT, atomic_write

OUT = Path(__file__).resolve().parent
rounds = {f"dats-escape-test-{n}": n for n in (56, 57)}
history = ROOT / "experiments/standings_history.jsonl"
counts = dict.fromkeys(rounds, 0)
last = {}
with history.open() as stream:
    while min(counts.values()) < 2:
        offset = stream.tell()
        line = stream.readline()
        if not line.endswith("\n"):
            stream.seek(offset)
            time.sleep(5)
            continue
        row = json.loads(line)
        name = row.get("realm")
        if name not in rounds or not row.get("final") or not row.get("our_result") or last.get(name) == row["fetched_at"]:
            continue
        counts[name] += 1
        last[name] = row["fetched_at"]
        if counts[name] <= 2 or name == "dats-escape-test-57":
            n = rounds[name]
            atomic_write(OUT / f"official_test{n}.json", row)
            atomic_write(OUT / f"versions_test{n}.json", summarize(n))
            atomic_write(OUT / f"carriers_test{n}.json", report(n))
            if n == 57:
                scorecard = phase_scorecard(n, OUT.name)
                if scorecard:
                    atomic_write(PHASE_OUT / "scorecard_test57.json", scorecard)

cfg = ROOT / "current_active_version/config.json"
previous = json.loads((OUT / "previous_config.json").read_text())
active = json.loads(cfg.read_text())
if active["exp_id"] == OUT.name:
    atomic_write(cfg, previous)
if json.loads(cfg.read_text())["exp_id"] == previous["exp_id"]:
    registry = ROOT / "experiments.csv"
    with registry.open(newline="") as stream:
        entries = list(csv.DictReader(stream))
    for entry in entries:
        if entry["exp_id"] == OUT.name:
            entry["status"] = "tested"
        elif entry["exp_id"] == previous["exp_id"]:
            entry["status"] = "active"
    atomic_write(registry, entries)
