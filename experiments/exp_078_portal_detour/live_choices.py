"""Join intentional portal plans to the submitted command and next server move."""

import argparse
import json
from pathlib import Path

OUT = Path(__file__).parent


def audit(round_number):
    rows = {}
    paths = (OUT.parent / "live_logs").glob(f"dats-escape-test-{round_number}_*.jsonl")
    for path in sorted(paths, key=lambda p: p.name[-21:]):
        with path.open() as stream:
            for line in stream:
                if not line.endswith("}\n"):
                    continue
                row = json.loads(line)
                if row.get("_type") == "turn":
                    rows[row["obs"]["turnNo"]] = row
    events = []
    for turn, row in sorted(rows.items()):
        for plan in row.get("portal_plans", []):
            mid = plan["mouse_id"]
            mouse = next(m for m in row["obs"]["mice"] if m["id"] == mid)
            cmd = next((m for m in row["cmd"].get("mice", []) if m["id"] == mid), {})
            response = row.get("move_resp") or {}
            accepted = (
                row.get("move_http") == 200
                and response.get("code") == 0
                and not response.get("errors")
            )
            path = cmd.get("path", [])
            move = next(
                (
                    m
                    for m in rows.get(turn + 1, {}).get("obs", {}).get("moves", [])
                    if m["mouseId"] == mid
                ),
                None,
            )
            used = None
            if accepted and move:
                count = move.get("steps", 0)
                used = bool(
                    move.get("reason") == "teleport"
                    and 0 < count <= len(path)
                    and path[count - 1] == plan["entrance"]
                )
            events.append(
                {
                    "turn": turn,
                    "start": mouse["position"],
                    "cargo": mouse["pocket"]["coins"],
                    "estimate": plan,
                    "command": cmd,
                    "move_http": row.get("move_http"),
                    "response": response,
                    "accepted": accepted,
                    "arena_ms": row["arena_ms"],
                    "think_ms": row["think_ms"],
                    "move_ms": row["move_ms"],
                    "next_move": move,
                    "confirmed_use_of_planned_portal": used,
                }
            )
    return {
        "round": round_number,
        "last_observed": max(rows, default=None),
        "plans": events,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("round", type=int)
    args = parser.parse_args()
    audit_result = audit(args.round)
    (OUT / f"live_choices_test{args.round}.json").write_text(
        json.dumps(audit_result, ensure_ascii=False, indent=2)
    )
    print(
        audit_result["last_observed"],
        [
            (p["turn"], p["accepted"], p["confirmed_use_of_planned_portal"])
            for p in audit_result["plans"]
        ],
    )
