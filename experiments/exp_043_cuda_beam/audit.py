"""Measure one-step public-model error against GameEngine with stationary opponents."""

import json
from collections import Counter
from copy import deepcopy
from time import perf_counter

import numpy as np

from experiments.exp_042_arena_return.tactics import HERO, prepare_turn, scene_root
from experiments.exp_043_cuda_beam.evaluate import OUT
from experiments.exp_043_cuda_beam.selector import Position


def main(mode=0):
    differences = Counter()
    examples = []
    n_units = n_states = 0
    durations = []
    for seed in range(471000, 471048):
        root = scene_root(seed)
        if not root:
            continue
        kind, eng, actors, obs = root
        mem = actors[HERO].mem
        _, plans = prepare_turn(actors[HERO], obs, cover_attack=True, avoid_loops=True)
        # Diagnostic ceiling: same commands, but reveal terrain, occupants and loot
        # only to the reference-parity test. The playing agent only receives public data.
        measured = {m["id"] for m in [*obs["mice"], *obs["enemy"]]}
        if mode == 3:
            from types import SimpleNamespace

            mem = SimpleNamespace(grid=eng.maze.grid, W=eng.maze.width, ox=0, oy=0)
            obs = dict(obs, enemy=list(obs["enemy"]))
            for tid, team in eng.teams.items():
                if tid != HERO:
                    obs["enemy"].extend(
                        m.to_dto()
                        for m in team.mice
                        if m.alive and m.id not in measured
                    )
            for key in ("coins", "cheese"):
                obs[key] = [[x, y, n] for (x, y), n in getattr(eng, key).items()]
            for key in ("boots", "armors", "belts"):
                obs[key] = list(getattr(eng, key))
            obs["bags"] = [bag.to_dto() for bag in eng.bags.values()]
        for plan in plans:
            pos = Position(obs, mem, [plan], [0.0], counterdash=min(mode, 2))
            if not pos.supported:
                continue
            t = perf_counter()
            units, _loot = pos.debug()
            gpu_ms = 1000 * (perf_counter() - t)
            t = perf_counter()
            ref = deepcopy(eng)
            ref.step({HERO: plan})
            durations.append([gpu_ms, 1000 * (perf_counter() - t)])
            n_states += 1
            for mid, row in zip(pos.ids, units):
                if mid not in measured:
                    continue
                m = ref._mouse_by_id[mid]
                hp = -1 if m.evacuated else m.hp
                expected = [
                    (m.y - mem.oy) * mem.W + m.x - mem.ox,
                    hp,
                    m.facing,
                    m.dash_cooldown,
                    m.immunity_turns,
                    m.coins,
                    m.cheese,
                    m.armor,
                    m.belt,
                    m.boots,
                ]
                n_units += 1
                for field, v, w in zip(
                    (
                        "cell",
                        "hp",
                        "face",
                        "cd",
                        "immunity",
                        "coins",
                        "cheese",
                        "armor",
                        "belt",
                        "boots",
                    ),
                    row,
                    expected,
                ):
                    if v != w:
                        differences[field] += 1
                        if len(examples) < 20:
                            examples.append(
                                {
                                    "seed": seed,
                                    "kind": kind,
                                    "mid": mid,
                                    "field": field,
                                    "gpu": int(v),
                                    "reference": w,
                                    "plan": plan,
                                }
                            )
    (
        OUT / {0: "audit.json", 2: "audit_fog.json", 3: "audit_oracle.json"}[mode]
    ).write_text(
        json.dumps(
            {
                "states": n_states,
                "units": n_units,
                "discrepancies": differences,
                "mean_ms": np.mean(durations, axis=0).tolist(),
                "examples": examples,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    import sys

    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
