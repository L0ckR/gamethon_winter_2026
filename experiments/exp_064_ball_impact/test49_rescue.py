"""Reproduce the two seven-coin carriers' final commands on the public test-49 replay."""
import json
from pathlib import Path

from agents.archetypes import create_agent
from experiments.exp_059_evac_scout.evaluate import VARIANTS


def replay():
    policies = {v: create_agent(*VARIANTS[v]) for v in ("boots", "rescue")}
    cases = {311: ("99bbbb", [327, 522]), 318: ("013588", [311, 523])}
    out = {}
    previous, paths = -2, {}
    source = Path(__file__).resolve().parents[1] / "live_logs"
    for file in sorted(source.glob("dats-escape-test-49_*.jsonl"), key=lambda p: p.name[-21:]):
        for line in file.open():
            row = json.loads(line)
            if row.get("_type") != "turn":
                continue
            obs = row["obs"]
            turn = obs["turnNo"]
            if turn <= previous:
                continue
            for name, agent in policies.items():
                agent.mem.last_cmd_paths = paths if turn == previous + 1 else {}
                cmd = agent.act(obs)
                if turn in cases:
                    prefix, hazard = cases[turn]
                    mouse = next(m for m in obs["mice"] if m["id"].startswith(prefix))
                    move = next((m for m in cmd["mice"] if m["id"] == mouse["id"]), {})
                    path = move.get("path", [])
                    supply = agent._wounded_supply_path(tuple(mouse["position"]), set())
                    out.setdefault(turn, {"fatal_cell": hazard})[name] = {
                        "path": path, "reenters_recorded_hatch": hazard in path,
                        "untested_steps": sum(tuple(p) not in agent.mem.proven_safe for p in path),
                        "cheese_target_if_available": supply[-1] if supply else None,
                    }
            if turn == 318:
                return out
            previous = turn
            paths = {m["id"]: m["path"] for m in row["cmd"].get("mice", []) if m.get("path")
                     } if row["move_http"] == 200 and not row["move_resp"].get("errors") else {}
    raise RuntimeError("Missing test-49 replay")


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
