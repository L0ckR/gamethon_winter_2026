"""Replay the surviving seven-coin carrier using only arena information available that turn."""
import json
from pathlib import Path

from agents.archetypes import create_agent

ROOT = Path(__file__).resolve().parents[2]
SITE = [459, 451]


def replay():
    agents = {name: create_agent("waypoint_scout", {"boots_first": True, "avoid_ball_impact_turns": duration})
              for name, duration in (("boots", 0), ("impact", 45))}
    result = {}
    previous_turn = -1
    previous_paths = {}
    for path in sorted((ROOT / "experiments/live_logs").glob("dats-escape-test-48_*.jsonl"),
                       key=lambda p: p.name[-21:]):
        for line in path.open():
            row = json.loads(line)
            if row.get("_type") != "turn":
                continue
            obs = row["obs"]
            turn = obs["turnNo"]
            if turn <= previous_turn:
                continue
            for name, agent in agents.items():
                agent.mem.last_cmd_paths = previous_paths if turn == previous_turn + 1 else {}
                cmd = agent.act(obs)
                if turn in (797, 814):
                    result.setdefault(turn, {})[name] = {
                        "move": cmd["mice"], "impact_observed": agent.mem.ball_impacts.get(tuple(SITE)),
                        "hp": obs["mice"][0]["hp"], "coins": obs["mice"][0]["pocket"]["coins"],
                    }
            if turn == 814:
                result[turn]["recorded"] = row["cmd"]["mice"]
                assert result[797]["impact"]["impact_observed"] == 797
                assert SITE in result[turn]["recorded"][0]["path"]
                assert SITE in result[turn]["boots"]["move"][0]["path"]
                new_path = result[turn]["impact"]["move"][0]["path"]
                assert new_path and SITE not in new_path
                return result
            previous_turn = turn
            previous_paths = {m["id"]: m["path"] for m in row["cmd"].get("mice", []) if m.get("path")
                              } if row["move_http"] == 200 and not row["move_resp"].get("errors") else {}
    raise RuntimeError("Missing server frame 814")


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
