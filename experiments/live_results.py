"""Poll the official standings and retain per-round candidate intervals across outages."""
import csv
from datetime import datetime, timezone
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.stats_scraper import ROOT, STATE, TEAM_NAME_FILE, atomic_write, fetch_ratrace_realms, publish, summarize, utcnow

POLL_SECONDS = 60
ARCHIVE = ROOT / "experiments/live_results.csv"
STATUS = STATE / "stats_status.json"


def logged_activity():
    # Older runners could keep the same file open across a round transition.
    # The first observation ties the filename's realm to its arena roundId.
    realms = {}
    groups = []
    issued_dashes = set()
    observed_dashes = set()
    rejected_turns = set()
    for path in sorted((ROOT / "experiments/live_logs").glob("*.jsonl")):
        match = re.fullmatch(r"(.+?)_(exp_.+)_\d{8}_\d{6}\.jsonl", path.name)
        if not match:
            continue
        realm, experiment = match.groups()
        previous_id = None
        with path.open() as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("_type") != "turn":
                    continue
                obs = row["obs"]
                rid, turn = obs.get("roundId") or realm, obs["turnNo"]
                issued_dashes.update((rid, turn, c["id"]) for c in (row.get("cmd") or {}).get("mice") or []
                                     if c.get("target") and c.get("id"))
                # The next observation can be in a new file after a runner swap.
                observed_dashes.update((rid, turn-1, mv["mouseId"]) for mv in obs.get("moves") or []
                                       if mv.get("action") == "dash" and mv.get("mouseId"))
                response = row.get("move_resp") or {}
                rejected = (row.get("move_http") == 429 or
                            isinstance(response, dict) and bool(response.get("errors")))
                if rejected:
                    rejected_turns.add((rid, turn))
                if previous_id is None:
                    realms[rid] = realm
                if previous_id != rid:
                    groups.append([rid, experiment, turn, turn])
                else:
                    groups[-1][3] = turn
                previous_id = rid
    by_realm = {}
    for rid, experiment, first, last in groups:
        if rid in realms:
            by_realm.setdefault(realms[rid], []).append((experiment, first, last))
    conflicts = {}
    for rid, turn, _ in observed_dashes - issued_dashes:
        if rid in realms and (rid, turn) in rejected_turns:
            conflicts.setdefault(realms[rid], set()).add(turn)
    return {realm: sorted(parts, key=lambda x: x[1]) for realm, parts in by_realm.items()}, conflicts


def logged_intervals():
    return logged_activity()[0]


def intervals(round_name):
    return logged_intervals().get(round_name, [])


def refresh():
    prior = json.loads(STATUS.read_text()) if STATUS.exists() else {}
    status = dict(status="unavailable", attempted_at=utcnow(), last_success_at=prior.get("last_success_at"),
                  realm=prior.get("realm"), final=prior.get("final"), poll_seconds=POLL_SECONDS, reason=None)
    try:
        if ARCHIVE.exists():
            with ARCHIVE.open(newline="") as stream:
                old_rows = list(csv.DictReader(stream))
        else:
            old_rows = []
        if old_rows and not status["last_success_at"]:
            # The legacy collector did not store observation times, only its file timestamp.
            status.update(realm=old_rows[0]["round"], cached_file_at=datetime.fromtimestamp(
                ARCHIVE.stat().st_mtime, timezone.utc).isoformat())
            if prior.get("cached_file_at"):
                status["cached_file_at"] = prior["cached_file_at"]
            status["final"] = old_rows[0]["final"].lower() == "true"
        team = TEAM_NAME_FILE.read_text().strip()
        realms = fetch_ratrace_realms()
        fetched = utcnow()
        rows = {(r["round"], r["experiment"], int(r["first_turn"])): dict(r, fetched_at=r.get("fetched_at", ""), website_rank=r.get("website_rank", ""),
                                                                           unattributed_turns=r.get("unattributed_turns", ""))
                for r in old_rows}
        latest = None
        snapshots = []
        segments_by_realm, conflicts = logged_activity()
        for realm in realms:
            report = summarize(realm, team, fetched)
            report["unattributed_turns"] = len(conflicts.get(realm["realm"], ()))
            if latest is None:
                latest = report
            player = report["our_result"]
            if not player:
                continue
            snapshots.append(report)
            segments = segments_by_realm.get(realm["realm"], [])
            mixed = len({segment[0] for segment in segments}) > 1
            for eid, start, end in segments:
                row = dict(round=realm["realm"], experiment=eid, first_turn=start, last_turn=end,
                           round_rank=player["rank"], round_points=player["score"], round_kills=player["kills"],
                           official_tournament_points=player["tourney_score"], mixed=mixed, final=report["final"],
                           fetched_at=fetched, website_rank=player["website_rank"], unattributed_turns=report["unattributed_turns"])
                rows[(row["round"], eid, start)] = row
        if latest is None:
            raise ValueError("No ratrace rounds in response")
        ordered = sorted(rows.values(), key=lambda r: (r["round"], -int(r["first_turn"])), reverse=True)
        if ordered:
            atomic_write(ARCHIVE, ordered)
        history_path = ROOT / "experiments/standings_history.jsonl"
        with history_path.open("a", encoding="utf-8") as history:
            for report in snapshots:
                history.write(json.dumps(report, ensure_ascii=False) + "\n")
        publish(latest)
        status.update(status="ok", last_success_at=fetched, realm=latest["realm"], final=latest["final"])
        return ordered
    except Exception as exc:
        status["reason"] = str(exc)
        raise
    finally:
        atomic_write(STATUS, status)


if __name__ == "__main__":
    while True:
        try:
            refresh()
        except Exception as exc:
            print("Official standings refresh failed:", exc, flush=True)
        time.sleep(POLL_SECONDS)
