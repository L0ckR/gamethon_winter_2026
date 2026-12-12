"""Generate verified groups where pickup creates delayed delivery."""
from copy import deepcopy
import json
from pathlib import Path
import random

import numpy as np

from agents.beam_agent import WaveSyncBeamAgent
from experiments.exp_036_bc_synthetic.generate import make_engine, neighbors
from experiments.exp_038_group_rollouts.train import candidate_commands, public
from ml.features import NUM_ACTIONS
from ml.train_ppo_cuda import _fast_extract_team
from sim.constants import DIR_VEC


def group(seed):
    engine = make_engine(seed)
    hero = engine.teams["hero"].mice[0]
    options = [
        (start, coin, exit_pos, direction)
        for exit_pos in engine._exit_set
        for direction, (dx, dy) in enumerate(DIR_VEC)
        for coin in ((exit_pos[0] - dx, exit_pos[1] - dy),)
        for start in ((coin[0] - dx, coin[1] - dy),)
        if coin not in engine._exit_set and start not in engine._exit_set
        and coin in set(neighbors(engine, start)) and start in set(neighbors(engine, coin))
    ]
    random.Random(seed).shuffle(options)
    for start, coin, exit_pos, direction in options:
        hero.x, hero.y, hero.in_spawn, hero.facing = *start, False, direction
        engine.coins = {coin: 1 + seed % 4}
        engine._recompute_observations()
        obs = public(engine, "hero")
        helper = WaveSyncBeamAgent()
        mice, features, candidates, enemies, _ = _fast_extract_team(helper, obs, solo_inputs=True)
        choices = candidates[0]
        action = next((idx for idx, c in enumerate(choices)
                       if c.kind == "coin" and (c.x, c.y) == coin), None)
        if action is None or not features[0]["action_mask"][action]:
            continue
        commands = candidate_commands(helper, obs, mice[0], choices, enemies, [action, NUM_ACTIONS - 1])
        if len(commands) != 2 or not commands[action].get("path") or tuple(commands[action]["path"][-1]) != coin:
            continue
        results = []
        for idx, first in commands.items():
            sim = deepcopy(engine)
            mouse = sim.teams["hero"].mice[0]
            sim.step({"hero": {"mice": [first] if first else []}})
            picked = mouse.coins
            onward = [exit_pos] if idx == action else [coin, exit_pos]
            sim.step({"hero": {"mice": [{"id": hero.id, "path": onward}]}})
            delivered = sim.teams["hero"].step_evac_coins
            results.append(dict(action=idx, cmd=first, coins_after_first=picked,
                                delivered_on_second=delivered, final_score=sim.teams["hero"].score))
        assert results[0]["coins_after_first"] == engine.coins[coin]
        assert results[0]["delivered_on_second"] == engine.coins[coin] and not results[1]["delivered_on_second"]
        return {"seed": seed, "scenario": "visible_coin_to_delayed_exit", "options": results}, features[0]


def save(rows, path):
    with path.with_suffix(".jsonl").open("w") as stream:
        for record, _ in rows:
            stream.write(json.dumps(record) + "\n")
    features = {key: np.stack([f[key] for _, f in rows]) for key in rows[0][1]}
    actions = np.asarray([[opt["action"] for opt in row["options"]] for row, _ in rows])
    returns = np.asarray([[opt["final_score"] for opt in row["options"]] for row, _ in rows], dtype=np.float32)
    np.savez_compressed(path, **features, branch_actions=actions, branch_returns=returns,
                        branch_mask=np.ones_like(actions, dtype=bool),
                        seed=np.asarray([r["seed"] for r, _ in rows]),
                        scenario=np.asarray([r["scenario"] for r, _ in rows]))


if __name__ == "__main__":
    out = Path(__file__).resolve().parent
    for name, first, n in (("train", 96000, 256), ("val", 97000, 64), ("test", 98000, 64)):
        rows = [r for seed in range(first, first + n) if (r := group(seed)) is not None]
        if not rows:
            raise RuntimeError(f"No valid delayed delivery fixtures in {name}")
        save(rows, out / f"delivery_{name}.npz")
        print(name, len(rows), flush=True)
