"""Keep the newest BC checkpoint active on every organizer test round."""
from __future__ import annotations

import json
import pathlib
import subprocess
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
STATE = ROOT / "vis/state"
CONFIG = ROOT / "current_active_version/config.json"
RESULTS = ROOT / "experiments/live_results.csv"
REGISTRY = ROOT / "experiments.csv"


def latest_bc():
    import csv
    pinned = ROOT / "experiments/exp_042_arena_return/current.pt"
    fight_model = ROOT / "experiments/exp_044_fight_value/model.json"
    if pinned.is_file() and fight_model.is_file():
        return "exp_045_beam_budget", "cuda_squad_beam", {
            "ckpt": str(pinned), "cuda_search_width": 1024, "cuda_search_depth": 6, "beam_roots": 12,
            "beam_guard": 2, "stall_recall": True, "cover_attack": True,
            "avoid_loops": True, "attack_audit": True, "fight_model": str(fight_model),
        }
    candidates = []
    with (ROOT / "experiments.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if "bc" not in (row.get("algo_type") or "").lower():
                continue
            try:
                params = json.loads(row.get("params_json") or "{}")
            except json.JSONDecodeError:
                continue
            ckpt = pathlib.Path(params.get("ckpt", ""))
            if not ckpt.is_absolute():
                ckpt = ROOT / ckpt
            if ckpt.is_file():
                candidates.append((ckpt.stat().st_mtime, row["exp_id"], row["algo_type"], params))
    v40 = ROOT / "experiments/exp_040_joint_cmpo/best.pt"
    if v40.is_file():
        candidates.append((v40.stat().st_mtime, "exp_040_joint_cmpo", "joint_cmpo_bc", {"ckpt": str(v40)}))
    v41 = ROOT / "experiments/exp_041_online_cmpo/current.pt"
    if v41.is_file():
        candidates.append((v41.stat().st_mtime, "exp_041_online_cmpo", "joint_cmpo_bc", {"ckpt": str(v41), "cover_attack": True}))
    v42 = ROOT / "experiments/exp_042_arena_return/tactics.pt"
    if v42.is_file():
        candidates.append((v42.stat().st_mtime, "exp_042_arena_return", "joint_cmpo_bc", {"ckpt": str(v42), "cover_attack": True, "avoid_loops": True}))
    v43 = ROOT / "experiments/exp_042_arena_return/current.pt"
    if v43.is_file():
        candidates.append((v43.stat().st_mtime, "exp_043_cuda_beam", "joint_cmpo_bc", {"ckpt": str(v43), "cover_attack": True, "avoid_loops": True, "attack_audit": True, "cuda_search_width": 32, "beam_roots": 12, "beam_guard": 2, "stall_recall": True}))
    if not candidates:
        return None
    _, exp_id, archetype, params = max(candidates)
    return exp_id, archetype, params


def record_results():
    """Merge newly scraped live results into experiments.csv."""
    import csv
    if not RESULTS.exists() or not REGISTRY.exists():
        return
    with RESULTS.open(encoding="utf-8", newline="") as stream:
        live_rows = list(csv.DictReader(stream))
    with REGISTRY.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_id = {row.get("exp_id"): row for row in rows}
    changed = False
    for live in live_rows:
        exp_id = live.get("experiment")
        row = by_id.get(exp_id)
        if not exp_id or row is None:
            continue
        values = {
            "live_round": live.get("round", ""),
            "live_score": live.get("round_points", ""),
            "live_rank": live.get("round_rank", ""),
            "live_kills": live.get("round_kills", ""),
        }
        for key, value in values.items():
            if value and row.get(key) != value:
                row[key] = value
                changed = True
    if changed:
        with REGISTRY.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


def main():
    print("[GUARD] disabled; manual orchestration only", flush=True)


if __name__ == "__main__":
    main()
