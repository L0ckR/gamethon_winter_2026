"""Public arena settings for BC demonstrations and PPO rollouts."""
import json
from pathlib import Path

from agents.peek_convoy import PeekConvoyAgent
from sim.maze_gen import random_maze_config

ROOT = Path(__file__).resolve().parents[2]
ROUND_TURNS = 900
LOCAL_TEAMS = 25


def decoder(params=None):
    if params is None:
        params = json.loads((ROOT / "current_active_version/config.json").read_text())["params"]
    helper = PeekConvoyAgent()
    helper.adaptive_tactics = bool(params.get("adaptive_tactics", False))
    helper.policy_focus_fire = bool(params.get("policy_focus_fire", False))
    helper.policy_duel = bool(params.get("policy_duel", False))
    helper.quiet_explore = bool(params.get("quiet_explore", True))
    return helper


def arena(rng, turns):
    cfg = random_maze_config(rng, scale="server_calibrated_full")
    cfg.max_turns = turns
    cfg.squad_size = 7
    # Prefer the size published by the server, including when a new round starts.
    logs = (ROOT / "experiments/live_logs").glob("*.jsonl")
    latest = max(logs, key=lambda p: p.stat().st_mtime_ns, default=None)
    if latest:
        with latest.open() as f:
            for _, line in zip(range(16), f):
                try:
                    size = json.loads(line).get("obs", {}).get("size")
                except json.JSONDecodeError:
                    break
                if size and size[0] == size[1] and size[0] % 2 and size[0] > 7:
                    cfg.radius = (size[0] - 7) // 2
                    break
    return cfg
