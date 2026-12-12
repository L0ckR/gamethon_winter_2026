"""Start the candidate only after control round 58 ends and the server advertises test-59."""
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

import requests

from experiments.exp_100_ball_phase.scorecard import report
from experiments.stats_scraper import ROOT, atomic_write

OUT = Path(__file__).resolve().parent
CONTROL = "dats-escape-test-58"
TARGET = "dats-escape-test-59"
CFG = ROOT / "current_active_version/config.json"
SCHEDULE = "https://games-test.datsteam.dev/api/rounds"


def schedule():
    response = requests.get(SCHEDULE, headers={"X-Auth-Token": (ROOT/"docs/api_key").read_text().strip()}, timeout=6)
    response.raise_for_status()
    return response.json()


def run(candidate_dir=OUT, parent="exp_094_blocked_routes"):
    config = json.loads(CFG.read_text())
    if config["exp_id"] not in (parent, candidate_dir.name):
        print("Parent changed", flush=True)
        return
    if config["exp_id"] == candidate_dir.name:
        print("Trial already installed", flush=True)
        return
    control_end = None
    while True:
        try:
            now = schedule()
        except (requests.RequestException, ValueError):
            time.sleep(20)
            continue
        rounds = {r["name"]: r for r in now["rounds"]}
        control = rounds.get(CONTROL)
        if control and control["status"] in ("active", "pending"):
            control_end = datetime.fromisoformat(control["endAt"]).timestamp()
            remaining = control_end - time.time()
            time.sleep(max(1, remaining))
            continue
        target = rounds.get(TARGET)
        if not target or target["status"] != "active":
            if target and target["status"] == "pending":
                time.sleep(max(1,datetime.fromisoformat(target["startAt"]).timestamp()-time.time()))
                continue
            if any(r["status"]=="active" and r["name"]!=TARGET for r in rounds.values()):
                print("Different round active; preserving current configuration",flush=True)
                return
            if control_end is not None and time.time() > control_end + 300:
                print("No target round advertised after control", flush=True)
                return
            time.sleep(20)
            continue
        if time.time()-datetime.fromisoformat(target["startAt"]).timestamp()>20:
            print("Opening already passed; preserving current configuration",flush=True)
            return
        previous=json.loads(CFG.read_text())
        if previous["exp_id"]!=parent:
            print("Control configuration changed; preserving it",flush=True)
            return
        cfg=json.loads((candidate_dir/"candidate.json").read_text())
        atomic_write(candidate_dir/"previous_config.json",previous)
        cfg["server_trial"]={"rounds":[TARGET],"restore_config":str((candidate_dir/"previous_config.json").relative_to(ROOT))}
        atomic_write(CFG,cfg)
        try:
            subprocess.run(["systemctl","--user","restart","gt-live-runner.service"],check=True)
        except subprocess.CalledProcessError:
            if json.loads(CFG.read_text())["exp_id"]==candidate_dir.name:
                atomic_write(CFG,previous)
                subprocess.run(["systemctl","--user","start","gt-live-runner.service"],check=True)
            raise
        atomic_write(candidate_dir/"trial_started.json",dict(round=TARGET,scheduled=target,started_at=time.time()))
        print("Candidate installed for",TARGET,flush=True)
        end = datetime.fromisoformat(target["endAt"]).timestamp()
        time.sleep(max(0,end-time.time()))
        snapshots = set()
        while time.time() < end + 600:
            result = report(59,candidate_dir.name)
            if result:
                atomic_write(candidate_dir/"scorecard_test59.json",result)
                if result["official"]:
                    snapshots.add(result["official"]["fetched_at"])
                    if len(snapshots)>=2:
                        return
            time.sleep(20)
        return


if __name__=="__main__":
    run()
