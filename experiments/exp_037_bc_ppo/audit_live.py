"""Audit contiguous live snapshots by deployed policy. No calls to the game API."""
from collections import Counter
import json
from pathlib import Path
import sys


def audit(path):
    counts, examples = Counter(), []
    previous = None
    for line in path.open():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("_type") != "turn":
            continue
        obs = row["obs"]
        prior, previous = previous, row
        if not prior:
            continue
        old = prior["obs"]
        if old["roundId"] != obs["roundId"] or old["turnNo"] + 1 != obs["turnNo"]:
            continue
        counts["adjacent_turns"] += 1
        mice = {m["id"]: m for m in old.get("mice", [])}
        remaining = {m["id"]: m for m in obs.get("mice", [])}
        moves = {m["mouseId"]: m for m in obs.get("moves", [])}
        commands = {c["id"]: c for c in prior["cmd"].get("mice", [])}
        trapped = {e["mouseId"] for e in obs.get("trapEvents", []) if "mouseId" in e}
        lost = mice.keys() - remaining.keys()
        counts["mouse_turns"] += len(mice)
        counts["engaged_mouse_turns"] += sum(
            any(mid in e.get("seenBy", []) and sum(abs(a - b) for a, b in zip(m["position"], e["position"])) <= 13
                for e in old.get("enemy", []))
            for mid, m in mice.items()
        )
        if lost and not remaining:
            counts["squad_empty_after_turn"] += 1
        if len(lost) >= 2:
            counts["turns_with_multiple_disappearances"] += 1
        counts["dash_ordered"] += sum(bool(c.get("target")) for c in commands.values())
        counts["dash_completed"] += sum(
            bool(commands.get(mid, {}).get("target") and result.get("completed"))
            for mid, result in moves.items()
        )
        turn_losses = []
        recall_accepted = (prior["cmd"].get("recall") and prior.get("move_http") == 200 and
                           (prior.get("move_resp") or {}).get("code") == 0)
        for mid in sorted(lost):
            m = mice[mid]
            move = moves.get(mid, {})
            reason = move.get("reason", "")
            if reason == "recalled" or (recall_accepted and not remaining):
                outcome = "recall"
            elif reason == "teleport":
                outcome = "teleport"
            elif reason == "trap" or mid in trapped:
                outcome = "trap"
            elif reason == "dead" or move.get("alive") is False:
                outcome = "reported_dead"
            else:
                outcome = "unknown"
            loss = dict(turn=old["turnNo"], mouse=mid, hp=m["hp"], action=move.get("action"),
                        reason=reason, outcome=outcome, dash_ordered=bool(commands.get(mid, {}).get("target")),
                        had_cargo=bool(m.get("pocket", {}).get("coins")),
                        nearby_enemies=sum(sum(abs(a-b) for a,b in zip(m["position"], e["position"])) <= 13
                                           for e in old.get("enemy", [])))
            turn_losses.append(loss)
            counts["disappeared_with_visible_enemy_in_range"] += bool(loss["nearby_enemies"])
            counts["disappeared_with_cargo"] += loss["had_cargo"]
            counts[outcome] += 1
            counts["disappeared"] += 1
            counts["disappeared_after_dash_order"] += loss["dash_ordered"]
        if len(lost) >= 2 or (lost and not remaining):
            examples.append(dict(turn=old["turnNo"], before=len(mice), after=len(remaining), losses=turn_losses))
    return dict(counts=counts, squad_loss_turns=examples)


if __name__ == "__main__":
    print(json.dumps({Path(p).name: audit(Path(p)) for p in sys.argv[1:]}, indent=2))
