"""Always-on 2-panel HTML streaming server:
- LEFT: fast local simulation / training replays + live BC/PPO curves & experiments.csv
- RIGHT: strict live server game stream (vis/state/server_live.json) or waiting banner when no round active
"""
from __future__ import annotations
import csv
import json
import os
import pathlib
import subprocess
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = pathlib.Path("/home/ivan/projects/gt")
VIS_DIR = ROOT / "vis"
STATE_DIR = VIS_DIR / "state"
STATE_DIR.mkdir(parents=True, exist_ok=True)


def _read_json_safe(path: pathlib.Path, default):
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return default


def _active_version():
    config = _read_json_safe(ROOT / "current_active_version" / "config.json", {})
    frame = _read_json_safe(STATE_DIR / "server_live.json", {})
    if frame.get("active") and frame.get("exp_id") and time.time() - frame.get("ts", 0) <= 20:
        active = config.get("round_overrides", {}).get(frame.get("round_name"), config)
        if active.get("exp_id") == frame["exp_id"]:
            return active
        return {"exp_id": frame["exp_id"]}
    return config


def _read_experiments_csv():
    p = ROOT / "experiments.csv"
    rows = []
    if not p.exists():
        return rows
    try:
        with p.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for r in reader:
                if r.get("exp_id"):
                    rows.append(r)
    except Exception:
        pass
    return rows


def _bc_live_snapshot():
    """Pick a test with a recent frame and a matching map, then fall back to the league."""
    for path in sorted(STATE_DIR.glob("bc_test_*_live.json"), reverse=True):
        frame = _read_json_safe(path, {})
        prefix = path.name.removesuffix("_live.json")
        if time.time() - frame.get("time", 0) <= 20 and (frame.get("map") or (STATE_DIR / f"{prefix}_map.json").exists()):
            return prefix, frame
    return "bc", _read_json_safe(STATE_DIR / "bc_live.json", {})


def _bc_dashboard():
    candidates = []
    exp_root = ROOT / "experiments"
    for pattern in ("*/bc_metrics.json", "*/fit.json"):
        for path in exp_root.glob(pattern):
            if path.name == "fit.json" and "bc" not in path.parent.name:
                continue
            candidates.append((path.stat().st_mtime, path))
    legacy_path = STATE_DIR / "ml_metrics.json"
    for path in exp_root.glob("*/cmpo_combat/results.json"):
        candidates.append((path.stat().st_mtime, path))
    joint_work = exp_root / "exp_040_joint_cmpo"
    joint_results = joint_work / "results.json"
    joint_log = joint_work / "train.log"
    if joint_results.exists():
        candidates.append((joint_results.stat().st_mtime, joint_results))
    elif joint_log.exists():
        candidates.append((joint_log.stat().st_mtime, joint_log))
    online = exp_root / "exp_041_online_cmpo" / "progress.jsonl"
    if online.exists():
        candidates.append((online.stat().st_mtime, online))
    latest = _read_json_safe(legacy_path, {})
    legacy_updated = legacy_path.stat().st_mtime if latest.get("stage", "").startswith("bc") else 0
    if candidates and max(candidates)[0] >= legacy_updated:
        updated, path = max(candidates)
        if path.name == "bc_metrics.json":
            latest = _read_json_safe(path, latest)
        elif path == online:
            with online.open("rb") as source:
                source.seek(max(0, online.stat().st_size - 32768))
                recent = source.readlines()[-46:]
            iterations = []
            for line in recent:
                try:
                    iterations.append(json.loads(line))
                except ValueError:
                    continue
            latest = {"run": online.parent.name, "stage": "bc_v2_training", "bc_history": [],
                      "logs": [f"CMPO {r['iteration']} · {r['rows']} позиций · loss {r['loss']:.3f} · "
                               f"контакт в игре {r['contact_rate']:.0%}, в обучении {r['sampled_rate']:.0%}"
                               for r in iterations]}
        elif path.parent.name == "exp_040_joint_cmpo":
            lines = joint_log.read_text(encoding="utf-8").splitlines() if joint_log.exists() else []
            clean = [line for line in lines if line.startswith(("Training device", "seed=", "epoch="))]
            result = _read_json_safe(joint_results, {})
            latest = {
                "run": path.parent.name,
                "stage": "bc_v2_ready" if result else "bc_v2_training" if any(x.startswith("epoch=") for x in clean) else "bc_v2_collecting",
                "bc_history": [], "logs": clean,
            }
        elif path.name == "results.json":
            result = _read_json_safe(path, {})
            setup = result.get("setup", {})
            latest = {
                "run": "CMPO · командные ветки", "stage": "bc_v2_ready",
                "bc_history": [],
                "logs": [
                    f"CMPO · {setup.get('train_groups', 0)} групп · "
                    f"{setup.get('copies', 0)} выборок · горизонт {setup.get('horizon', 0)}",
                    *[f"{label} · лучший ход {result[key]['top_action_optimal']:.1%} · "
                      f"недобор полезности {result[key]['mean_regret']:.2f}"
                      for key, label in (("parent", "Исходная"), ("ce", "CE"), ("soft", "CMPO"))
                      if key in result],
                ],
            }
        else:
            fit = _read_json_safe(path, {})
            latest = {
                "run": path.parent.name, "stage": "bc_v2_ready",
                "bc_history": [dict(epoch=ep, val_loss=loss, acc=acc)
                               for ep, loss, acc in fit.get("history", [])],
                "logs": [f"Эпоха {ep} · val_loss {loss:.4f} · точность {acc:.1%}"
                         for ep, loss, acc in fit.get("history", [])],
            }
        latest["updated_at"] = updated
    training = []
    run = latest.get("run")
    if run and "/" not in run:
        for path in sorted((exp_root / run).glob("participants_*.json"), reverse=True):
            group = _read_json_safe(path, {})
            if group:
                training.append(group)
        training.sort(key=lambda group: group.get("finished", True))
    prefix, frame = _bc_live_snapshot()
    match = _read_json_safe(STATE_DIR / f"{prefix}_participants.json", {})
    # Training snapshots use a human-readable test label while the live frame
    # uses its compact match id (e.g. v3-83703). Match these by freshness;
    # rejecting on unequal labels made the participants column disappear.
    if time.time() - match.get("time", 0) > 20:
        match = {}
    return latest, training, match


def _last_round_result():
    path = ROOT / "experiments" / "live_results.csv"
    try:
        # The archive has one row per model interval. Pick the most recent
        # named round in our logs and return its team result only once.
        import re
        with path.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        def round_key(row):
            parts = re.split(r"(\d+)", row["round"])
            return [int(part) if part.isdigit() else part for part in parts]
        return max(rows, key=round_key, default={})
    except (OSError, KeyError, csv.Error):
        return {}


def _list_sim_replays():
    replays = []
    sim_p = STATE_DIR / "sim_replay.json"
    if sim_p.exists():
        replays.append({
            "id": "sim_replay",
            "label": "SIM / Active Training Champion",
            "path": str(sim_p.relative_to(ROOT)),
            "mtime": sim_p.stat().st_mtime,
        })
    exp_dir = ROOT / "experiments"
    if exp_dir.exists():
        for p in sorted(exp_dir.rglob("replay*.json"), key=lambda x: x.stat().st_mtime, reverse=True)[:30]:
            rel = str(p.relative_to(ROOT))
            replays.append({
                "id": rel,
                "label": f"{p.parent.name} / {p.name}",
                "path": rel,
                "mtime": p.stat().st_mtime,
            })
    return replays


def _gpu_stats():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=1.5,
        ).strip()
        parts = [x.strip() for x in out.split(",")]
        return {
            "util": int(parts[0]),
            "mem_used": int(parts[1]),
            "mem_total": int(parts[2]),
            "temp": int(parts[3]),
        }
    except Exception:
        return {"util": 0, "mem_used": 0, "mem_total": 16376, "temp": 0}


class VisHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def _send_json(self, obj, code=200):
        raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path == "/" or path == "/index.html":
            html = (VIS_DIR / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(html)
            return

        if path == "/api/status":
            bc_metrics, training, match = _bc_dashboard()
            data = {
                "ts": time.time(),
                "experiments": _read_experiments_csv(),
                "active_version": _active_version(),
                "ml_metrics": bc_metrics,
                "bc_training_matches": training,
                "bc_test_participants": match,
                "runner_status": _read_json_safe(STATE_DIR / "runner_status.json", {
                    "state": "watching_schedule",
                    "next_round": "checking /api/rounds...",
                }),
                "round_result": _last_round_result(),
                "stats_status": _read_json_safe(STATE_DIR / "stats_status.json", {}),
                "leaderboard": _read_json_safe(STATE_DIR / "latest_leaderboard.json", {}),
                "replays": _list_sim_replays(),
                "gpu": _gpu_stats(),
            }
            self._send_json(data)
            return

        if path == "/api/server_live":
            srv_p = STATE_DIR / "server_live.json"
            if not srv_p.exists():
                self._send_json({"active": False})
                return
            data = _read_json_safe(srv_p, {"active": False})
            age = time.time() - float(data.get("ts", 0))
            if age > 20.0:
                data["active"] = False
                data["stale_sec"] = round(age, 1)
            self._send_json(data)
            return

        if path == "/api/bc_live":
            prefix, frame = _bc_live_snapshot()
            self._send_json({
                **frame,
                "source": "league" if prefix == "bc" else "test",
                "map_file": f"vis/state/{prefix}_map.json",
            })
            return

        if path == "/api/replay":
            rel = (qs.get("file") or ["vis/state/sim_replay.json"])[0]
            if rel in ("vis/state/bc_live.json", "vis/state/bc_map.json"):
                prefix, frame = _bc_live_snapshot()
                if rel.endswith("_live.json"):
                    self._send_json(frame)
                    return
                if frame.get("map"):
                    self._send_json({"match": frame["match"], "map": frame["map"]})
                    return
                rel = f"vis/state/{prefix}_map.json"
            target = (ROOT / rel).resolve()
            if not str(target).startswith(str(ROOT.resolve())) or not target.exists():
                self._send_json({"error": "replay not found"}, code=404)
                return
            try:
                raw = target.read_bytes()
            except FileNotFoundError:
                self._send_json({"error": "test finished"}, code=404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)
            return

        self._send_json({"error": "not found"}, code=404)


def main():
    port = int(os.environ.get("VIS_PORT", "8765"))
    srv = ThreadingHTTPServer(("0.0.0.0", port), VisHandler)
    print(f"[VIS] DatsEscape 2-panel streaming dashboard running at http://127.0.0.1:{port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
