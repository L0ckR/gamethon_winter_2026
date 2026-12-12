"""Production-safe live API runner & round scheduler for DatsEscape.

Features:
- Rolling request budget (3 starts per 1.25 s at the default 2.4 req/s)
- Persistent HTTP keep-alive (~15ms RTT)
- Watches /api/rounds automatically, sleeps cleanly until startAt, runs current_active_version/
- Records FULL raw .jsonl logs (arena + commands + /api/logs) for sim calibration & BC fine-tuning
- Streams live game & runner status to vis/ dashboard
"""
from __future__ import annotations
import argparse
from collections import deque
import datetime
import json
import pathlib
import sys
import time
import requests

ROOT = pathlib.Path("/home/ivan/projects/gt")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.archetypes import create_agent

STATE_DIR = ROOT / "vis" / "state"
STATE_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR = ROOT / "experiments" / "live_logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)


class StrictRateLimiter:
    """Keep enough budget for a move immediately after reading the arena."""

    def __init__(self, max_rps: float = 2.4) -> None:
        self.window = max(1.05, 3 / max_rps)
        self.starts = deque()
        self.spread_until = 0.0

    def rejected(self):
        self.spread_until = time.monotonic() + 60.0

    def wait(self, slots_needed: int = 1) -> None:
        while True:
            now = time.monotonic()
            while self.starts and self.starts[0] + self.window <= now:
                self.starts.popleft()
            if self.starts and now < self.spread_until and now - self.starts[-1] < 0.4:
                time.sleep(self.starts[-1] + 0.4 - now)
                continue
            if len(self.starts) + slots_needed <= 3:
                self.starts.append(now)
                return
            time.sleep(self.starts[len(self.starts) + slots_needed - 4] + self.window - now)


def write_runner_status(status: dict) -> None:
    p = STATE_DIR / "runner_status.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(status, indent=2), encoding="utf-8")
    tmp.replace(p)


def load_active_agent(round_name=None):
    cfg_p = ROOT / "current_active_version" / "config.json"
    if cfg_p.exists():
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        trial = cfg.get("server_trial")
        if trial and round_name and round_name not in trial["rounds"]:
            previous = json.loads((ROOT / trial["restore_config"]).read_text())
            from experiments.stats_scraper import atomic_write
            atomic_write(cfg_p, previous)
            print(f"[LIVE] Finished scheduled trial, restoring {previous['exp_id']} for {round_name}", flush=True)
            cfg = previous
        # Manual orchestration only: ignore historical per-round overrides.
        arch = cfg.get("archetype", "wave_sync_beam")
        params = cfg.get("params") or {}
        exp_id = cfg.get("exp_id", "active")
        return exp_id, create_agent(arch, params)
    return "default_beam", create_agent("wave_sync_beam")


def restore_round_memory(agent, round_name, round_id, latest_turn, current_log):
    """Recover observed terrain and the last submitted turn after a mid-round swap."""
    last = -1
    paths = sorted(LOGS_DIR.glob(f"{round_name}_*.jsonl"), key=lambda p: p.name[-21:])
    for path in paths:
        if path == current_log:
            continue
        with path.open() as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                old = row.get("obs") or {}
                turn = old.get("turnNo", -1)
                if row.get("_type") != "turn" or old.get("roundId") != round_id or not last < turn <= latest_turn:
                    continue
                if turn != last + 1:
                    agent.mem.last_cmd_paths = {}
                agent.mem.update(old)
                groups = getattr(agent, "_groups", None)
                if groups is not None:
                    agent._ensure_world_grid(old)
                    if old.get("mice"):
                        agent._update_balls(old, turn)
                        cx, cy, radius = agent._get_center_radius()
                        agent._groups.update(agent, old, old["mice"], (cx, cy), radius, turn,
                                             agent.cfg["group_explore_turns"])
                    else:
                        agent._groups = type(groups)()
                response = row.get("move_resp") or {}
                accepted = (row.get("move_http") == 200 and isinstance(response, dict)
                            and response.get("code") == 0 and not response.get("errors"))
                agent.mem.last_cmd_paths = {
                    m["id"]: m["path"] for m in row["cmd"].get("mice", []) if m.get("path")
                } if accepted else {}
                last = turn
    return last


def parse_iso_utc(s: str) -> datetime.datetime:
    return datetime.datetime.fromisoformat(s.replace("Z", "+00:00"))


def run_live(server_url: str = "http://games-test.datsteam.dev", poll_interval: int = 30, dry_check: bool = False) -> None:
    token = (ROOT / "docs" / "api_key").read_text(encoding="utf-8").strip()
    sess = requests.Session()
    sess.headers.update({"X-Auth-Token": token})
    limiter = StrictRateLimiter(max_rps=2.4)

    def api_get(path: str, timeout=8):
        limiter.wait(slots_needed=2 if path == "/api/arena" else 1)
        r = sess.get(f"{server_url}{path}", timeout=timeout)
        if r.status_code == 429:
            limiter.rejected()
        return r.status_code, r.json() if r.text else {}

    def api_post(path: str, payload: dict):
        limiter.wait()
        r = sess.post(f"{server_url}{path}", json=payload, timeout=8)
        if r.status_code == 429:
            limiter.rejected()
        return r.status_code, r.json() if r.text else {}

    def report_unavailable(reason):
        write_runner_status({"state": "server_unreachable", "server": server_url,
                             "next_round": reason,
                             "updated_at": datetime.datetime.now().astimezone().isoformat()})

    while True:
        first_obs = None
        try:
            code, rdata = api_get("/api/rounds")
            if code != 200 or not isinstance(rdata, dict) or not isinstance(rdata.get("rounds"), list):
                raise ValueError(f"HTTP {code}, invalid schedule")
            rounds = rdata["rounds"]
        except (requests.RequestException, ValueError) as exc:
            schedule_error = f"/api/rounds: {type(exc).__name__}"
            # Arena observations are authoritative even if the schedule is down.
            try:
                code, arena = api_get("/api/arena")
                arena_idle = isinstance(arena, dict) and arena.get("errCode") == 23
                if not arena_idle and (code != 200 or not isinstance(arena, dict) or not arena.get("roundId") or "turnNo" not in arena):
                    raise ValueError(f"HTTP {code}, no arena observation")
            except (requests.RequestException, ValueError) as arena_exc:
                report_unavailable(f"{schedule_error} · /api/arena: {arena_exc.__class__.__name__}")
                if dry_check:
                    raise
                time.sleep(poll_interval)
                continue
            rdata = {}
            rounds = []
            if not arena_idle:
                rid = str(arena["roundId"])
                previous_path = STATE_DIR / "server_live.json"
                previous = json.loads(previous_path.read_text()) if previous_path.exists() else {}
                known_name = previous.get("round_name") if previous.get("round_id") == rid else None
                first_obs = arena
                rounds = [{"status": "active", "name": known_name or rid}]

        active = [r for r in rounds if r.get("status") == "active"]
        pending = [r for r in rounds if r.get("status") == "pending"]
        pending.sort(key=lambda r: r.get("startAt", ""))

        next_str = "Расписание недоступно" if not rdata else "Нет запланированных раундов"
        if active:
            next_str = f"ACTIVE: {active[0]['name']}"
        elif pending:
            next_str = f"{pending[0]['name']} @ {pending[0]['startAt']}"

        write_runner_status({
            "state": "playing" if active else "watching_schedule",
            "server": server_url,
            "next_round": next_str,
            "server_now": rdata.get("now", ""),
            "updated_at": datetime.datetime.now().astimezone().isoformat(),
        })

        if dry_check:
            print(f"[LIVE-CHECK] status={code} next={next_str}", flush=True)
            return

        if not active:
            # Mark server_live inactive so RIGHT panel shows waiting banner
            srv_p = STATE_DIR / "server_live.json"
            srv_p.write_text(json.dumps({"active": False, "ts": time.time(), "next_round": next_str}), encoding="utf-8")
            # Sleep cleanly until close to startAt (never spam /api/rounds)
            sleep_s = poll_interval
            if pending and rdata.get("now"):
                try:
                    now_dt = parse_iso_utc(rdata["now"])
                    start_dt = parse_iso_utc(pending[0]["startAt"])
                    delta = (start_dt - now_dt).total_seconds()
                    if 0 < delta < poll_interval:
                        sleep_s = max(1.0, delta - 1.5)
                except Exception:
                    pass
            time.sleep(sleep_s)
            continue

        # Active round found! Load latest champion from current_active_version/
        rname = active[0].get("name", "live")
        exp_id, agent = load_active_agent(rname)
        ts_tag = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = LOGS_DIR / f"{rname}_{exp_id}_{ts_tag}.jsonl"
        print(f"[LIVE] Joining {rname} with {exp_id} ({agent.name}) -> logging to {log_path}", flush=True)

        last_turn = -1
        cur_round_id = None
        vis_frames = []
        sample_saved = False
        last_player_logs = -100
        seen_messages = set()
        with log_path.open("a", encoding="utf-8") as lf:
            while True:
                if first_obs is not None:
                    code, obs = 200, first_obs
                    first_obs = None
                    arena_ms = None
                else:
                    try:
                        arena_start = time.perf_counter()
                        code, obs = api_get("/api/arena")
                        arena_ms = round(1000 * (time.perf_counter() - arena_start), 2)
                    except requests.RequestException as exc:
                        report_unavailable(f"/api/arena: {type(exc).__name__}")
                        time.sleep(1)
                        continue
                if code != 200:
                    err_code = obs.get("errCode") if isinstance(obs, dict) else None
                    if err_code != 23:
                        report_unavailable(f"/api/arena: HTTP {code}")
                    print(f"[LIVE] /api/arena HTTP {code} errCode={err_code}: {obs}", flush=True)
                    if err_code == 23:
                        # Round ended! Fetch final /api/logs & scrape official leaderboard into experiments.csv!
                        lc, ldata = api_get("/api/logs")
                        lf.write(json.dumps({"_type": "final_logs", "code": lc, "logs": ldata}) + "\n")
                        (STATE_DIR / "server_live.json").write_text(
                            json.dumps({"active": False, "ts": time.time(), "finished_round": rname}),
                            encoding="utf-8",
                        )
                        try:
                            from experiments.stats_scraper import scrape_and_record
                            from experiments.post_game_analyzer import analyze_live_logs
                            time.sleep(3.0)
                            sc_res = scrape_and_record(
                                round_name=rname,
                                exp_id=exp_id,
                                prod=("games.datsteam.dev" in server_url and "games-test" not in server_url),
                            )
                            pg_res = analyze_live_logs(rname)
                            print(f"[LIVE-SCRAPE] {rname} -> {sc_res.get('our_result')}", flush=True)
                            print(f"[POST-GAME] Growth points: {pg_res.get('growth_points')}", flush=True)
                        except Exception as exc:
                            print(f"[LIVE-SCRAPE-ERR] {exc}", flush=True)
                        write_runner_status({
                            "state": "round_finished",
                            "server": server_url,
                            "next_round": f"Finished {rname}",
                            "est_score": agent.mem.est_score,
                            "updated_at": datetime.datetime.now().astimezone().isoformat(),
                        })
                        break
                    time.sleep(0.5)
                    continue

                obs_rid = str(obs.get("roundId", ""))
                if cur_round_id is None:
                    cur_round_id = obs_rid
                    last_turn = restore_round_memory(agent, rname, obs_rid, int(obs["turnNo"]), log_path)
                    if last_turn >= 0:
                        print(f"[LIVE] Restored local arena history through T={last_turn}", flush=True)
                elif obs_rid and obs_rid != cur_round_id:
                    # Seamless back-to-back round transition without errCode 23!
                    print(f"[LIVE] Seamless round switch detected ({cur_round_id} -> {obs_rid})! Scraping {rname} & reloading champion...", flush=True)
                    try:
                        from experiments.stats_scraper import scrape_and_record
                        from experiments.post_game_analyzer import analyze_live_logs
                        scrape_and_record(
                            round_name=rname,
                            exp_id=exp_id,
                            prod=("games.datsteam.dev" in server_url and "games-test" not in server_url),
                        )
                        analyze_live_logs(rname)
                    except Exception as exc:
                        print(f"[LIVE-SCRAPE-ERR] {exc}", flush=True)
                    break

                if not sample_saved:
                    sample_saved = True
                    (ROOT / "docs" / "live_sample_turn0.json").write_text(
                        json.dumps(obs, indent=2), encoding="utf-8"
                    )

                tno = int(obs.get("turnNo", -1))
                next_in = float(obs.get("nextTurnIn", 1.5))
                if tno <= last_turn:
                    # The server gives the time until a different turn can be played.
                    time.sleep(min(2.0, max(0.05, next_in + 0.025)))
                    continue

                if tno != last_turn + 1:
                    agent.mem.last_cmd_paths = {}
                last_turn = tno
                t0 = time.perf_counter()
                force_recall = ROOT / "current_active_version" / "FORCE_RECALL"
                if force_recall.exists():
                    force_recall.unlink()
                    cmd = {"roundId": obs.get("roundId", ""), "turnNo": tno, "recall": True, "mice": []}
                    print(f"[LIVE] FORCE_RECALL at T={tno}", flush=True)
                else:
                    try:
                        cmd = agent.act(obs)
                    except Exception as exc:
                        import traceback
                        err_txt = traceback.format_exc()
                        print(f"[LIVE-ERR] T={tno} act failed: {exc}\n{err_txt}", flush=True)
                        lf.write(json.dumps({"_type": "error", "turn": tno, "err": err_txt, "obs": obs}) + "\n")
                        lf.flush()
                        cmd = {"roundId": obs.get("roundId", ""), "turnNo": tno, "mice": []}
                think_ms = (time.perf_counter() - t0) * 1000.0
                move_ms = None
                # Skip POST /api/move when no mice & no recall (avoids empty-command error & saves API quota)
                if (cmd.get("mice") or cmd.get("recall")):
                    move_start = time.perf_counter()
                    try:
                        pcode, presp = api_post("/api/move", cmd)
                    except requests.RequestException as exc:
                        # The server may already have applied this command.
                        pcode, presp = None, {"errors": [type(exc).__name__]}
                    move_ms = round(1000 * (time.perf_counter() - move_start), 2)
                else:
                    pcode, presp = 200, {"skipped": "empty_respawn_wait"}
                if pcode == 429:
                    last_player_logs = tno
                if hasattr(agent, "record_move_result"):
                    agent.record_move_result(cmd, pcode, presp)
                if (pcode != 200 or not isinstance(presp, dict) or presp.get("code") != 0
                        or presp.get("errors") or not cmd.get("mice")):
                    agent.mem.last_cmd_paths = {}

                if tno % 10 == 0 or tno <= 5:
                    print(
                        f"[LIVE] {rname} T={tno:4d} mice={len(obs.get('mice') or [])} "
                        f"enemies={len(obs.get('enemy') or [])} coins_mem={len(agent.mem.coins)} "
                        f"explored={agent.mem.explored_count()} think={think_ms:.1f}ms move={pcode} "
                        f"errs={presp.get('errors') if isinstance(presp, dict) else presp}",
                        flush=True,
                    )

                lf.write(json.dumps({
                    "_type": "turn",
                    "ts": time.time(),
                    "think_ms": round(think_ms, 2),
                    "arena_ms": arena_ms,
                    "move_ms": move_ms,
                    "obs": obs,
                    "cmd": cmd,
                    "move_http": pcode,
                    "move_resp": presp,
                    **({"ball_clock_updates": agent.ball_clock_updates} if getattr(agent, "ball_clock_updates", None)
                       and agent.ball_clock_updates[0]["turn"] == tno else {}),
                    **({"recall_deferrals": agent.recall_deferrals} if getattr(agent, "recall_deferrals", None)
                       and agent.recall_deferrals[0]["turn"] == tno else {}),
                    **({"recovery_choices": agent.recovery_choices} if getattr(agent, "recovery_choices", None)
                       and agent.recovery_choices[0]["turn"] == tno else {}),
                    **({"verified_detours": agent.verified_detours} if getattr(agent, "verified_detours", None)
                       and agent.verified_detours[0]["turn"] == tno else {}),
                    **({"navigation_choices": agent.navigation_choices}
                       if getattr(agent, "navigation_choices", None)
                       and next(iter(agent.navigation_choices.values()))["turn"] == tno else {}),
                    **({"bag_guard_events": agent.bag_guard_events} if getattr(agent, "bag_guard_events", None)
                       and agent.bag_guard_events[0]["turn"] == tno else {}),
                    **({"ring_choices": agent.ring_choices} if getattr(agent, "ring_choices", None)
                       and agent.ring_choices[0]["turn"] == tno else {}),
                    **({"hit_path_guards": agent.hit_path_guards} if getattr(agent, "hit_path_guards", None)
                       and not cmd.get("recall") else {}),
                    **({"portal_plans": agent.portal_plans} if getattr(agent, "portal_plans", None)
                       and agent.portal_plans[0]["turn"] == tno else {}),
                }, separators=(",", ":")) + "\n")
                lf.flush()

                # Stream strict live server state (1:1 from GET /api/arena) to RIGHT panel (server_live.json)!
                try:
                    smap, frame = agent.mem.to_vis_frame(team_name=f"LIVE_{exp_id}")
                    # Attach current FOV cells and commanded paths in crop coordinates for rich 1:1 visual
                    off_x = smap.get("off_x", agent.mem.ox)
                    off_y = smap.get("off_y", agent.mem.oy)
                    sw, sh = smap["width"], smap["height"]
                    fov_pts = []
                    for c in (obs.get("cells") or []):
                        lx, ly = int(c[0]) - off_x, int(c[1]) - off_y
                        if 0 <= lx < sw and 0 <= ly < sh:
                            fov_pts.append([lx, ly])
                    frame["fov_cells"] = fov_pts
                    cmd_paths = []
                    mice_pos = {m["id"]: m["position"] for m in (obs.get("mice") or [])}
                    for mc in (cmd.get("mice") or []):
                        if mc.get("path") and mc["id"] in mice_pos:
                            st = mice_pos[mc["id"]]
                            pts = [[int(st[0]) - off_x, int(st[1]) - off_y]]
                            for pt in mc["path"]:
                                pts.append([int(pt[0]) - off_x, int(pt[1]) - off_y])
                            cmd_paths.append(pts)
                    frame["cmd_paths"] = cmd_paths

                    srv_p = STATE_DIR / "server_live.json"
                    tmp = srv_p.with_suffix(".tmp")
                    tmp.write_text(json.dumps({
                        "active": True,
                        "ts": time.time(),
                        "round_name": rname,
                        "round_id": obs.get("roundId", ""),
                        "exp_id": exp_id,
                        "turn": tno,
                        "next_turn_in": next_in,
                        "think_ms": round(think_ms, 2),
                        "move_http": pcode,
                        "move_errors": presp.get("errors") if isinstance(presp, dict) else presp,
                        "est_score": agent.mem.est_score,
                        "explored": agent.mem.explored_count(),
                        "center_est": list(agent.mem.center_est) if agent.mem.center_est else None,
                        "exits_known": len(agent.mem.exit_cells),
                        "y_up_sign": agent.mem.y_up_sign,
                        "vis_cells_count": len(obs.get("cells") or []),
                        "vis_walls_count": len(obs.get("walls") or []),
                        "coins_mem": len(agent.mem.coins),
                        "bags_mem": len(agent.mem.bags),
                        "forbidden_count": len(agent.mem.forbidden_cells),
                        "enemies_count": len(obs.get("enemy") or []),
                        "trap_events": obs.get("trapEvents") or [],
                        "own_mice": obs.get("mice") or [],
                        "moves": obs.get("moves") or [],
                        "map": smap,
                        "frame": frame,
                    }, separators=(",", ":")), encoding="utf-8")
                    tmp.replace(srv_p)
                    write_runner_status({
                        "state": f"LIVE {rname} T={tno}",
                        "server": server_url,
                        "next_round": f"ACTIVE {rname} | think={think_ms:.1f}ms | estScore={agent.mem.est_score}",
                        "updated_at": datetime.datetime.now().astimezone().isoformat(),
                    })
                except Exception:
                    pass

                # Sample the team's message history only after sending the move, using
                # the same limiter and the slack remaining before the next arena read.
                slack = next_in - (time.perf_counter() - t0)
                if tno - last_player_logs >= 90 and slack > 1.05:
                    last_player_logs = tno
                    try:
                        lc, messages = api_get("/api/logs", timeout=(0.2, 0.25))
                        if lc == 200 and isinstance(messages, list):
                            fresh = []
                            for message in messages:
                                key = (message.get("time"), message.get("message"))
                                if key not in seen_messages:
                                    seen_messages.add(key)
                                    fresh.append(message)
                            if fresh:
                                lf.write(json.dumps({"_type": "player_logs", "roundId": obs_rid,
                                                     "turn": tno, "logs": fresh}, ensure_ascii=False) + "\n")
                                lf.flush()
                    except (requests.RequestException, ValueError):
                        pass
                rem = next_in - (time.perf_counter() - t0) + 0.025
                time.sleep(min(2.0, max(0.05, rem)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://games-test.datsteam.dev")
    ap.add_argument("--poll", type=int, default=30)
    ap.add_argument("--dry-check", action="store_true")
    args = ap.parse_args()
    run_live(server_url=args.server, poll_interval=args.poll, dry_check=args.dry_check)
