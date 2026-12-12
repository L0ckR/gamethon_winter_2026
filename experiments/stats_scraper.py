"""Read official round standings and publish compatible dashboard snapshots."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import sys
import tempfile

import requests

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "experiments.csv"
TEAM_NAME_FILE = ROOT / "docs/team_name"
STATE = ROOT / "vis/state"


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8", newline="") as stream:
        temp = Path(stream.name)
        try:
            if isinstance(data, list):
                writer = csv.DictWriter(stream, fieldnames=data[0].keys())
                writer.writeheader()
                writer.writerows(data)
            else:
                json.dump(data, stream, ensure_ascii=False, indent=2)
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    temp.replace(path)


def fetch_ratrace_realms(prod=False):
    base = "https://games.datsteam.dev" if prod else "https://games-test.datsteam.dev"
    response = requests.get(f"{base}/stats/73f9990d-51b7-0293-c3e0-6878350166bf", headers={"Accept": "application/json"}, timeout=(5, 12))
    response.raise_for_status()
    realms = response.json()["realms"].values()
    return sorted((r for r in realms if isinstance(r, dict) and r.get("game") == "ratrace"),
                  key=lambda r: r.get("startedAt", ""), reverse=True)


def ranking_key(player):
    # DatsEscape.pdf, «Место в раунде». Top-level score is tournament points.
    c = player.get("counters") or {}
    return (-int(c.get("points", 0)), -int(c.get("kills", 0)),
            int(c.get("deaths", 0)), int(c.get("distanceTraveled", 0)))


def website_key(player):
    # The official frontend sorts the flattened payload's top-level score.
    counters = player.get("counters") or {}
    values = (player.get("score"), counters.get("kills"), counters.get("deaths"), counters.get("distanceTraveled"))
    return tuple((v is None, 0 if v is None else sign * v) for v, sign in zip(values, (-1, -1, 1, 1)))


def summarize(realm, team, fetched_at):
    raw = realm.get("players") or []
    site_ranks = {id(p): i for i, p in enumerate(sorted(raw, key=website_key), 1)}
    players = sorted(raw, key=ranking_key)
    summary = dict(ok=True, realm=realm["realm"], startedAt=realm.get("startedAt"),
                   num_players=len(players), top5=[], our_result=None, fetched_at=fetched_at, final=False)
    previous = None
    for i, p in enumerate(players, 1):
        key = ranking_key(p)
        if previous != key:
            rank = i
        previous = key
        counters = p.get("counters") or {}
        points, kills, deaths, _ = key
        entry = dict(rank=rank, website_rank=site_ranks[id(p)], player=p.get("player"), points=-points,
                     tourney_score=p.get("score"), counters=counters)
        if i <= 5:
            summary["top5"].append(entry)
        if team and str(entry["player"]).casefold() == team.casefold():
            summary["our_result"] = dict(**entry, score=-points, kills=-kills, losses=deaths,
                                         mice_evacuated=counters.get("miceEvacuated", 0),
                                         coins_evacuated=counters.get("coinsEvacuated", 0))
            ended = p.get("endedAt") or realm.get("endedAt")
            summary["final"] = bool(ended and datetime.fromisoformat(ended.replace("Z", "+00:00"))
                                    <= datetime.fromisoformat(fetched_at))
    return summary


def publish(summary):
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / ".leaderboard.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = STATE / "latest_leaderboard.json"
        old = json.loads(path.read_text()) if path.exists() else {}
        if old.get("realm") == summary["realm"]:
            # The API can revise startedAt after a round has already begun.
            newer = summary["fetched_at"] >= old.get("fetched_at", "")
        else:
            newer = (summary.get("startedAt") or "", summary["fetched_at"]) >= (
                old.get("startedAt") or "", old.get("fetched_at", ""))
        if newer:
            atomic_write(path, summary)


def update_csv_live_result(exp_id, round_name, score, rank, losses=0, kills=0):
    if not CSV_PATH.exists():
        return False
    with CSV_PATH.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        if row["exp_id"] == exp_id:
            row.update(live_round=round_name, live_score=score, live_rank=rank, live_losses=losses, live_kills=kills)
            atomic_write(CSV_PATH, rows)
            return True
    return False


def scrape_and_record(round_name=None, exp_id=None, team_name=None, prod=False):
    team_name = team_name or (TEAM_NAME_FILE.read_text().strip() if TEAM_NAME_FILE.exists() else None)
    realms = fetch_ratrace_realms(prod)
    realm = next((r for r in realms if not round_name or r["realm"] == round_name), None)
    if realm is None:
        return dict(ok=False, reason="requested realm absent", realm=round_name)
    summary = summarize(realm, team_name, utcnow())
    result = summary["our_result"]
    if exp_id and result:
        # A team total belongs to the whole round. Mixed rounds live in live_results.csv.
        from experiments.live_results import logged_activity
        segments, conflicts = logged_activity()
        participants = {s[0] for s in segments.get(realm["realm"], ())}
        summary["unattributed_turns"] = len(conflicts.get(realm["realm"], ()))
        summary["csv_updated"] = participants == {exp_id} and not summary["unattributed_turns"] and update_csv_live_result(
            exp_id, realm["realm"], result["score"], result["rank"], result["losses"], result["kills"])
    publish(summary)
    return summary


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    print(json.dumps(scrape_and_record(*sys.argv[1:4]), ensure_ascii=False, indent=2))
