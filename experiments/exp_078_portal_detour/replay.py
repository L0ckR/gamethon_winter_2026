"""Audit confirmed jumps and intentional shortcut decisions on the original public states."""

import json
import math
import sys
from pathlib import Path

import agents.red_city as controller
from agents.archetypes import create_agent
from agents.portal_detour import frontier_distances, portal_detour
from experiments.exp_059_evac_scout.evaluate import VARIANTS

OUT = Path(__file__).parent


def replay(n):
    events = []
    decisions = []
    prior = None
    last = -1
    agents = [create_agent(*VARIANTS[k]) for k in ("patient_retry", "portal_only")]

    def measured(a, m, target, reserved, occupied, follower):
        path = portal_detour(a, m, target, reserved, occupied, follower)
        if path:
            pos = m["position"]
            field, x0, y0 = frontier_distances(a._world_grid, a._world_pen, pos, target)
            d = int(field[pos[1] - y0, pos[0] - x0])
            decisions.append(
                {
                    "turn": a.mem.turn_no,
                    "mid": m["id"],
                    "start": pos,
                    "known_walk_steps": d if d >= 0 else None,
                    "path": path,
                    "cargo": m["pocket"]["coins"],
                    "follower": follower,
                    "estimate": a.portal_plans[-1],
                }
            )
        return path

    original = controller.portal_detour
    controller.portal_detour = measured
    try:
        for f in sorted(
            (OUT.parent / "live_logs").glob(f"dats-escape-test-{n}_*.jsonl"),
            key=lambda f: f.name[-21:],
        ):
            for line in f.open():
                if not line.endswith("}\n"):
                    continue
                r = json.loads(line)
                o = r.get("obs") or {}
                t = o.get("turnNo", -1)
                if r.get("_type") != "turn" or t <= last:
                    continue
                if (
                    prior
                    and t == last + 1
                    and prior["move_http"] == 200
                    and not prior["move_resp"].get("errors")
                ):
                    by = {c["id"]: c.get("path", []) for c in prior["cmd"]["mice"]}
                    for mv in o.get("moves") or []:
                        i = mv.get("steps", 0)
                        p = by.get(mv["mouseId"], [])
                        if mv.get("reason") == "teleport" and 0 < i <= len(p):
                            start, end = p[i - 1], mv["position"]
                            d = math.dist(start, end)
                            events.append(
                                {
                                    "turn": last,
                                    "entrance": start,
                                    "landing": end,
                                    "distance": round(d, 2),
                                }
                            )
                if t != last + 1:
                    for a in agents:
                        a.mem.last_cmd_paths = {}
                before = len(decisions)
                cmds = [a.act(o) for a in agents]
                for event in decisions[before:]:
                    event["control"] = next(
                        (
                            m.get("path", [])
                            for m in cmds[0]["mice"]
                            if m["id"] == event["mid"]
                        ),
                        [],
                    )
                for a in agents:
                    a.mem.last_cmd_paths = (
                        {c["id"]: c["path"] for c in r["cmd"]["mice"] if c.get("path")}
                        if r["move_http"] == 200 and not r["move_resp"].get("errors")
                        else {}
                    )
                prior = r
                last = t
    finally:
        controller.portal_detour = original
    return {
        "round": n,
        "control_variant": "patient_retry",
        "candidate_variant": "portal_only",
        "through": last,
        "confirmed_jumps": events,
        "choices": decisions,
        "confirmed_ball_floor": len(agents[1]._confirmed_ball_floor),
    }


if __name__ == "__main__":
    for n in map(int, sys.argv[1:]):
        d = replay(n)
        (OUT / f"test{n}.json").write_text(json.dumps(d, indent=2))
        print(n, len(d["choices"]), len(d["confirmed_jumps"]), flush=True)
