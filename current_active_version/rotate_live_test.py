"""Rotate the deployed model of the active test-server round using local state."""
import argparse
import csv
import fcntl
import json
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "current_active_version/config.json"
STATE = ROOT / "vis/state"
FRAME = STATE / "server_live.json"
HISTORY = STATE / "live_rotation.jsonl"
SERVICE = "gt-test-runner.service"
POOL = ("exp_045_beam_budget", "exp_044_fight_value", "exp_043_cuda_beam", "exp_042_arena_return", "exp_041_online_cmpo", "exp_040_joint_cmpo", "exp_035_bc_combat", "exp_034_bc_live_loot", "exp_033_ppo_delivery_control", "exp_030_solo_ring")


def current_frame():
    if not FRAME.exists():
        return {}
    try:
        return json.loads(FRAME.read_text())
    except json.JSONDecodeError:
        return {}


def write_config(data):
    tmp = CONFIG.with_suffix(".rotation.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(CONFIG)


def recent_history():
    if not HISTORY.exists():
        return []
    return [json.loads(line) for line in HISTORY.read_text().splitlines() if line]


def candidates():
    with (ROOT / "experiments.csv").open(newline="") as stream:
        result = {row["exp_id"]: row for row in csv.DictReader(stream) if row["exp_id"] in POOL}
    result.setdefault("exp_040_joint_cmpo", {
        "exp_id": "exp_040_joint_cmpo",
        "algo_type": "joint_cmpo_bc",
        "params_json": json.dumps({"ckpt": str(ROOT / "experiments/exp_040_joint_cmpo/best.pt")}),
    })
    result.setdefault("exp_041_online_cmpo", {
        "exp_id": "exp_041_online_cmpo",
        "algo_type": "joint_cmpo_bc",
        "params_json": json.dumps({"ckpt": str(ROOT / "experiments/exp_041_online_cmpo/current.pt"), "cover_attack": True}),
    })
    result.setdefault("exp_042_arena_return", {
        "exp_id": "exp_042_arena_return",
        "algo_type": "joint_cmpo_bc",
        "params_json": json.dumps({"ckpt": str(ROOT / "experiments/exp_042_arena_return/tactics.pt"), "cover_attack": True, "avoid_loops": True}),
    })
    result.setdefault("exp_043_cuda_beam", {
        "exp_id": "exp_043_cuda_beam",
        "algo_type": "joint_cmpo_bc",
        "params_json": json.dumps({"ckpt": str(ROOT / "experiments/exp_042_arena_return/current.pt"), "cover_attack": True, "avoid_loops": True, "attack_audit": True, "cuda_search_width": 32, "beam_roots": 12, "beam_guard": 2, "stall_recall": True}),
    })
    result.setdefault("exp_044_fight_value", {
        "exp_id": "exp_044_fight_value",
        "algo_type": "cuda_squad_beam",
        "params_json": json.dumps({"ckpt": str(ROOT / "experiments/exp_042_arena_return/current.pt"), "cuda_search_width": 32, "beam_roots": 12, "beam_guard": 2, "stall_recall": True, "cover_attack": True, "avoid_loops": True, "attack_audit": True, "fight_model": str(ROOT / "experiments/exp_044_fight_value/model.json")}),
    })
    result.setdefault("exp_045_beam_budget", {
        "exp_id": "exp_045_beam_budget", "algo_type": "cuda_squad_beam",
        "params_json": json.dumps({"ckpt": str(ROOT / "experiments/exp_042_arena_return/current.pt"), "cuda_search_width": 1024, "cuda_search_depth": 6, "beam_roots": 12, "beam_guard": 2, "stall_recall": True, "cover_attack": True, "avoid_loops": True, "attack_audit": True, "fight_model": str(ROOT / "experiments/exp_044_fight_value/model.json")}),
    })
    return result


def record(result):
    with HISTORY.open("a") as stream:
        stream.write(json.dumps(result) + "\n")
    return result


def accepted_command(round_name, exp_id, round_id, turn_no):
    log_dir = ROOT / "experiments/live_logs"
    logs = sorted(log_dir.glob(f"{round_name}_{exp_id}_*.jsonl"), reverse=True)
    if not logs:
        return False
    with logs[0].open("rb") as stream:
        stream.seek(max(0, logs[0].stat().st_size - 256_000))
        lines = stream.read().splitlines()
    for line in reversed(lines):
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        obs = row.get("obs") or {}
        if row.get("_type") == "turn" and obs.get("roundId") == round_id and obs.get("turnNo") == turn_no:
            response = row.get("move_resp") or {}
            return (row.get("move_http") == 200 and response.get("code") == 0
                    and not response.get("errors"))
    return False


def rotate(force=False, experiment=None):
    before = current_frame()
    now = time.time()
    round_name, round_id = before.get("round_name", ""), before.get("round_id", "")
    if (not before.get("active") or not round_name.startswith("dats-escape-test-") or
            not round_id or now - before.get("ts", 0) > 30):
        return {"result": "skip", "reason": "no fresh active test-server round"}
    current = before.get("exp_id")
    history = [row for row in recent_history() if row.get("round_id") == round_id
               and row.get("result") == "switched"]
    if history and not force and now - history[-1]["ts"] < 540:
        return {"result": "skip", "reason": "model already changed less than nine minutes ago",
                "round": round_name, "exp_id": current, "turn": before["turn"]}
    available = candidates()
    for eid, row in list(available.items()):
        params = json.loads(row.get("params_json") or "{}")
        if params.get("ckpt") and not Path(params["ckpt"]).is_file():
            del available[eid]
    if experiment and (experiment not in available or experiment == current):
        raise ValueError(f"{experiment} is unavailable or already deployed")
    last_used = {row["new_exp"]: row["ts"] for row in history}
    options = [eid for eid in POOL if eid in available and eid != current]
    if not options:
        return {"result": "skip", "reason": "no alternative tested checkpoint"}
    chosen = experiment or min(options, key=lambda eid: last_used.get(eid, 0))
    row = available[chosen]
    previous = json.loads(CONFIG.read_text())
    config = json.loads(CONFIG.read_text())
    config.setdefault("round_overrides", {})[round_name] = {
        "exp_id": chosen, "archetype": row["algo_type"],
        "params": json.loads(row.get("params_json") or "{}"),
    }
    write_config(config)
    result = {"round": round_name, "round_id": round_id, "old_exp": current, "new_exp": chosen,
              "turn_before": before["turn"], "ts": now}
    try:
        subprocess.run(["systemctl", "--user", "restart", SERVICE], check=True, timeout=30)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        write_config(previous)
        subprocess.run(["systemctl", "--user", "start", SERVICE], check=False, timeout=30)
        return record(dict(result, result="failed", reason="runner restart failed, previous config restored"))

    observed_turn = None
    until = time.monotonic() + 42
    while time.monotonic() < until:
        latest = current_frame()
        if latest.get("round_id") not in (round_id, None, ""):
            return record(dict(result, result="round_changed"))
        if (latest.get("round_id") == round_id and latest.get("exp_id") == chosen
                and latest.get("turn", -1) > before["turn"]):
            observed_turn = latest["turn"]
            if latest.get("move_http") == 200 and accepted_command(round_name, chosen, round_id, observed_turn):
                return record(dict(result, result="switched", turn_after=observed_turn, move_http=200))
        time.sleep(1)
    if observed_turn is not None:
        return record(dict(result, result="switched", turn_after=observed_turn,
                           reason="runner loaded model; waiting for accepted move with mice"))
    if current_frame().get("round_id") == round_id:
        write_config(previous)
        subprocess.run(["systemctl", "--user", "restart", SERVICE], check=True, timeout=30)
    return record(dict(result, result="failed", reason="no fresh frame from the requested model"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--experiment", choices=POOL)
    args = parser.parse_args()
    with (STATE / "live_rotation.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            result = {"result": "skip", "reason": "another rotation is in progress"}
        else:
            result = rotate(args.force, args.experiment)
    print(json.dumps(result, indent=2))
    raise SystemExit(result["result"] == "failed")
