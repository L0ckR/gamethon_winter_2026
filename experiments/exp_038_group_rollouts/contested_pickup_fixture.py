"""Generate contested gear forks with common opponent commands."""
from copy import deepcopy
import json
from pathlib import Path
import random

import numpy as np

from agents.beam_agent import WaveSyncBeamAgent
from experiments.exp_036_bc_synthetic.generate import make_engine, floor_cells, neighbors
from experiments.exp_038_group_rollouts.train import candidate_commands, public
from ml.train_ppo_cuda import _fast_extract_team


def group(seed):
    engine = make_engine(seed, ("hero", "foe"))
    hero = engine.teams["hero"].mice[0]
    foe = engine.teams["foe"].mice[0]
    rng = random.Random(seed)
    cells = [p for p in floor_cells(engine) if p not in engine._exit_set]
    rng.shuffle(cells)
    for start in cells[:220]:
        adjacent = [p for p in neighbors(engine, start) if p not in engine._exit_set]
        for boots in adjacent:
            rival_starts = [p for p in neighbors(engine, boots) if p != start and p not in engine._exit_set]
            for rival in rival_starts:
                for armor in adjacent:
                    if armor in (boots, rival):
                        continue
                    for direction in rng.sample(range(4), 4):
                        hero.x, hero.y, hero.facing, hero.in_spawn = *start, direction, False
                        foe.x, foe.y, foe.in_spawn = *rival, False
                        engine.boots, engine.armors = {boots}, {armor}
                        engine._recompute_observations()
                        obs = public(engine, "hero")
                        if not obs["boots"] or not obs["armors"]:
                            continue
                        helper = WaveSyncBeamAgent()
                        mice, feats, by_mouse, enemies, _ = _fast_extract_team(helper, obs, solo_inputs=True)
                        wanted = {"boots": boots, "armor": armor}
                        acts = {c.kind: i for i,c in enumerate(by_mouse[0])
                                if wanted.get(c.kind) == (c.x, c.y) and feats[0]["action_mask"][i]}
                        if len(acts) != 2:
                            continue
                        commands = candidate_commands(helper, obs, mice[0], by_mouse[0], enemies, list(acts.values()))
                        if len(commands) != 2:
                            continue
                        sample = outcomes(engine, hero, foe, boots, commands, acts)
                        if sample is not None:
                            return sample, feats[0]


def outcomes(engine, hero, foe, boots, commands, acts):
    rows = []
    for response, other in (("wait", []), ("contest", [{"id": foe.id, "path": [boots]}])):
        for kind, idx in acts.items():
            sim = deepcopy(engine)
            sim.step({"hero": {"mice": [commands[idx]]}, "foe": {"mice": other}})
            mine, rival = sim.teams["hero"], sim.teams["foe"]
            gear = mine.step_equip_picked
            utility = 3 * gear.get("boots", 0) + 2 * gear.get("armor", 0)
            rows.append(dict(response=response, action=idx, gear=kind, utility=utility,
                             hero_pickups=gear, foe_pickups=rival.step_equip_picked))
    by_choice = {(r["response"], r["gear"]): r for r in rows}
    if not (by_choice["wait", "boots"]["hero_pickups"].get("boots")
            and by_choice["contest", "armor"]["hero_pickups"].get("armor")
            and by_choice["contest", "armor"]["foe_pickups"].get("boots")
            and not by_choice["contest", "boots"]["hero_pickups"].get("boots")):
        return None
    return rows


if __name__ == "__main__":
    out = Path(__file__).resolve().parent
    for name, first, n in (("train", 100000, 128), ("val", 101000, 32), ("test", 102000, 32)):
        rows = [(seed, *sample) for seed in range(first, first + n) if (sample := group(seed)) is not None]
        if not rows:
            raise RuntimeError(f"No valid contested gear branches for {name}")
        print(name, len(rows), flush=True)
        features = {key: np.stack([r[2][key] for r in rows]) for key in rows[0][2]}
        actions = np.asarray([[b["action"] for b in r[1]] for r in rows]).reshape(-1, 2, 2)
        returns = np.asarray([[b["utility"] for b in r[1]] for r in rows], dtype=np.float32).reshape(-1, 2, 2)
        np.savez_compressed(out / f"contest_{name}.npz", **features, branch_actions=actions,
                            branch_returns=returns, branch_mask=np.ones_like(actions, dtype=bool),
                            seed=np.asarray([r[0] for r in rows]), scenario=np.full(len(rows), "two_agents_same_boots"))
        (out / f"contest_{name}.jsonl").write_text("\n".join(
            json.dumps(dict(seed=seed, options=options)) for seed, options, _ in rows) + "\n")
