"""Compare formation decisions with identical equipment priorities on recorded test-49 states."""
from collections import Counter
import json
from pathlib import Path

from agents.archetypes import create_agent
from experiments.exp_059_evac_scout.evaluate import VARIANTS


def audit(last_turn, round_number=49):
    arch, params = VARIANTS["caps_frontier"]
    agents = [create_agent(arch, {**params, "caps_lead": lead}) for lead in (False, True)]
    totals, examples = Counter(), []
    previous, actual_paths = -2, {}
    source = Path(__file__).resolve().parents[1] / "live_logs"
    for file in sorted(source.glob(f"dats-escape-test-{round_number}_*.jsonl"), key=lambda p:p.name[-21:]):
        for line in file.open():
            row = json.loads(line)
            if row.get("_type") != "turn":
                continue
            obs = row["obs"]
            turn = obs["turnNo"]
            if not previous < turn <= last_turn:
                continue
            choices = []
            for a in agents:
                a.mem.last_cmd_paths = actual_paths if turn == previous + 1 else {}
                choices.append({m["id"]:m.get("path", []) for m in a.act(obs)["mice"]})
            scouts = [m for m in obs.get("mice") or [] if m["equipment"]["cap"]]
            accepted = row["move_http"] == 200 and not row["move_resp"].get("errors")
            sent = {m["id"]: m.get("path", []) for m in row["cmd"].get("mice", [])}
            for m in obs.get("mice") or []:
                if m["equipment"]["cap"] or not any(
                    sum(abs(x-y) for x,y in zip(m["position"], s["position"])) <= 14 for s in scouts):
                    continue
                totals["nearby_follower_decisions"] += 1
                old, new = (cmd.get(m["id"], []) for cmd in choices)
                if old == new:
                    continue
                totals["changed_routes"] += 1
                if accepted and new == sent.get(m["id"], []):
                    totals["changed_decisions_matching_accepted_live_command"] += 1
                safe = agents[1].mem.proven_safe
                for tag, path in (("control", old), ("cap_leads", new)):
                    totals[tag+"_untested_steps"] += sum(tuple(p) not in safe for p in path)
                if len(examples) < 8:
                    examples.append({"turn":turn,"mouse":m["id"],"old":old,"new":new})
            previous = turn
            actual_paths = {m["id"]:m["path"] for m in row["cmd"].get("mice",[]) if m.get("path")
                            } if row["move_http"] == 200 and not row["move_resp"].get("errors") else {}
    return {"round":round_number,"last_turn":previous,"counts":dict(totals),"examples":examples}


if __name__ == "__main__":
    print(json.dumps(audit(740), indent=2))
