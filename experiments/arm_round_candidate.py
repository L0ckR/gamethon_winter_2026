"""Activate a prepared candidate when the live runner exits a specific round."""

import argparse
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UNIT = "gt-live-runner.service"


def main(args):
    proposed = json.loads(args.candidate.read_text())
    for key in ("exp_id", "archetype", "params"):
        if key not in proposed:
            raise ValueError(f"Missing candidate field {key}")
    ckpt = proposed["params"].get("ckpt")
    if ckpt and not (ROOT / ckpt).is_file():
        raise FileNotFoundError(ckpt)
    state_path = ROOT / "vis/state/server_live.json"
    initial = json.loads(state_path.read_text())
    if not initial.get("active") or initial.get("round_name") != args.after:
        raise RuntimeError("The specified round must be active when arming")
    rid = initial["round_id"]
    cfg = ROOT / "current_active_version/config.json"
    since = datetime.now().astimezone().isoformat()
    command = ["journalctl", "--user", "-u", UNIT, "--since", since, "-f", "-o", "cat"]
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    try:
        for line in proc.stdout:
            seam = f"Seamless round switch detected ({rid} ->" in line
            idle = "[LIVE] /api/arena HTTP" in line and "errCode=23:" in line
            if not (seam or idle):
                continue
            live = json.loads(state_path.read_text())
            if live.get("active") and live.get("round_id") != rid:
                raise RuntimeError("Another round is already playing")
            if list((ROOT / "experiments/live_logs").glob(f"{args.target}_*.jsonl")):
                raise RuntimeError("Target round already has a log")
            current = json.loads(cfg.read_text())
            current.update(proposed)
            current["version_id"] = proposed.get("version_id", proposed["exp_id"])
            current["promoted_at"] = datetime.now().astimezone().isoformat()
            tmp = cfg.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(current, ensure_ascii=False, indent=2) + "\n")
            tmp.replace(cfg)
            if args.reload_runner:
                subprocess.run(["systemctl", "--user", "restart", UNIT], check=True)
            print(f"Activated {current['exp_id']} for {args.target}", flush=True)
            return
        raise RuntimeError("Runner journal ended before boundary")
    finally:
        proc.terminate()
        proc.wait()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--after", required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--candidate", required=True, type=Path)
    p.add_argument("--reload-runner", action="store_true")
    main(p.parse_args())
