"""Pack only public observations and remembered terrain for the Rust/CUDA search."""

import ctypes as C
import itertools
from functools import lru_cache
from pathlib import Path

import numpy as np

from sim.constants import BOOTS_BONUS, DASH_BASE_RANGE, DASH_BOOST_BONUS, NAME_TO_DIR, mouse_dash_range

MAX_PATH = DASH_BASE_RANGE + BOOTS_BONUS + DASH_BOOST_BONUS + 1


class Input(C.Structure):
    _fields_ = (
        [(name, C.c_void_p) for name in ("grid", "unit", "loot", "actions", "prior")]
        + [
            (name, C.c_int32)
            for name in ("w", "h", "n", "allies", "items", "roots", "counterdash")
        ]
        + [("base_dash", C.c_int32), ("use_leaf", C.c_int32), ("leaf", C.c_float * 8)]
    )


@lru_cache(maxsize=1)
def library():
    lib = C.CDLL(str(Path(__file__).parent / "build/libsearch.so"))
    lib.search.argtypes = [
        C.POINTER(Input),
        C.c_int,
        C.c_int,
        C.c_void_p,
        C.POINTER(C.c_int),
    ]
    lib.search_weighted.argtypes = [*lib.search.argtypes, C.c_void_p]
    lib.debug_step.argtypes = [
        C.POINTER(Input),
        C.c_int,
        C.c_int,
        C.c_void_p,
        C.c_void_p,
        C.POINTER(C.c_int),
    ]
    return lib


class Position:
    def __init__(self, obs, mem, plans, prior, counterdash=False, leaf=None):
        allies = obs["mice"]
        mice = [*allies, *obs.get("enemy", [])]
        self.ids = [m["id"] for m in mice]
        id_map = {mid: i for i, mid in enumerate(self.ids)}
        self.grid = np.ascontiguousarray(mem.grid, dtype=np.uint8)
        h, w = self.grid.shape

        def cell(p):
            x, y = int(p[0]) - mem.ox, int(p[1]) - mem.oy
            return y * w + x if 0 <= x < w and 0 <= y < h else -1

        self.unit = np.asarray(
            [
                (
                    cell(m["position"]),
                    m["hp"],
                    NAME_TO_DIR[m["facing"]],
                    m.get("dashCooldown", 0),
                    m.get("immunityTurns", 0),
                    *(m.get("pocket", {}).get(k, 0) for k in ("coins", "cheese")),
                    *(
                        m.get("equipment", {}).get(k, 0)
                        for k in ("armor", "belt", "boots")
                    ),
                )
                for m in mice
            ],
            np.int32,
        )
        loot = {}
        for slot, key in enumerate(("coins", "cheese")):
            for x, y, *amount in obs.get(key, []):
                loot.setdefault(cell((x, y)), [0] * 5)[slot] += (
                    amount[0] if amount else 1
                )
        for bag in obs.get("bags", []):
            amounts = loot.setdefault(cell(bag["position"]), [0] * 5)
            amounts[0] += bag.get("coins", 0)
            amounts[1] += bag.get("cheese", 0)
        if counterdash == 2:
            for slot, key in enumerate(("armors", "belts", "boots"), start=2):
                for tile in obs.get(key, []):
                    loot.setdefault(cell(tile), [0] * 5)[slot] += 1
            for bag in obs.get("bags", []):
                for slot, key in enumerate(("armor", "belt", "boots"), start=2):
                    loot[cell(bag["position"])][slot] += bag.get(key, 0)
        self.loot = np.array([[p, *amt] for p, amt in loot.items()], np.int32).reshape(
            -1, 6
        )
        base_dash = (mouse_dash_range(allies[0]) - BOOTS_BONUS * bool(allies[0].get("equipment", {}).get("boots"))
                     if allies else DASH_BASE_RANGE)
        self.actions = np.zeros((len(plans), len(allies), 5 + MAX_PATH), np.int32)
        self.actions[:, :, 0] = -1
        self.actions[:, :, 2] = -1
        for i, plan in enumerate(plans):
            for m in plan["mice"]:
                a = self.actions[i, id_map[m["id"]]]
                path = m.get("path", [])
                if len(path) > MAX_PATH:
                    raise ValueError("Unsupported path length")
                a[:5] = (
                    id_map.get(m.get("target"), -1),
                    m.get("heal", 0),
                    NAME_TO_DIR.get(m.get("facing"), -1),
                    bool(m.get("boost")),
                    len(path),
                )
                a[5 : 5 + len(path)] = [cell(p) for p in path]
                # Targets absent from this observation are invalid dashes, never ordinary moves.
                if m.get("target"):
                    unit = self.unit[id_map[m["id"]]]
                    target = mice[a[0]] if a[0] >= 0 else None
                    route = [int(unit[0]), *a[5 : 5 + len(path)]]
                    legal = (
                        target is not None
                        and m["id"] in target.get("seenBy", [])
                        and len(path) > 0
                        and unit[3] == 0
                        and unit[6] >= a[3]
                        and len(path) - 1 <= base_dash + BOOTS_BONUS * (unit[9] > 0) + DASH_BOOST_BONUS * a[3]
                        and route[-1] == cell(target["position"])
                        and route[-1] - route[-2] == (-w, 1, w, -1)[unit[2]]
                        and all(
                            q >= 0 and abs(q % w - p % w) + abs(q // w - p // w) == 1
                            for p, q in itertools.pairwise(route)
                        )
                    )
                    if not legal:
                        a[:5] = (-1, 0, -1, 0, 0)
        self.prior = np.ascontiguousarray(prior, dtype=np.float32)
        self.input = Input(
            *(
                arr.ctypes.data
                for arr in (self.grid, self.unit, self.loot, self.actions, self.prior)
            ),
            w,
            h,
            len(mice),
            len(allies),
            len(loot),
            len(plans),
            int(counterdash),
            base_dash,
            int(leaf is not None),
            (C.c_float * 8)(*(leaf if leaf is not None else [0] * 8)),
        )
        self.supported = (
            0 < len(allies) <= len(mice) <= 32
            and len(loot) + len(mice) <= 64
            and (self.unit[:, 0] >= 0).all()
        )

    def scores(self, width, depth=4, weights=None, reserve_plies=0):
        if not self.supported:
            return self.prior
        result = np.empty(self.input.roots, np.float32)
        count = C.c_int()
        args = (C.byref(self.input), width, depth, result.ctypes.data, C.byref(count))
        if weights is not None:
            weights = np.ascontiguousarray(weights,dtype=np.float32)
            if (weights.shape != (self.input.roots, 3) or not np.isfinite(weights).all()
                    or (weights < 0).any() or not np.allclose(weights.sum(axis=1),1)):
                raise ValueError("Invalid enemy response probabilities")
        if reserve_plies:
            reserved = library().search_reserved
            reserved.argtypes = [*library().search_weighted.argtypes, C.c_int]
            status = reserved(*args, None if weights is None else weights.ctypes.data, reserve_plies)
        elif weights is None:
            status = library().search(*args)
        else:
            status = library().search_weighted(*args,weights.ctypes.data)
        self.transitions = count.value
        if status:
            raise RuntimeError(f"CUDA search failed with code {status}")
        return result

    def debug(self, depth=1, scenario=0):
        assert self.supported and self.input.roots == 1
        units = np.empty_like(self.unit)
        loot = np.empty((64, 6), np.int32)
        count = C.c_int()
        status = library().debug_step(
            C.byref(self.input),
            depth,
            scenario,
            units.ctypes.data,
            loot.ctypes.data,
            C.byref(count),
        )
        if status:
            raise RuntimeError(f"CUDA transition failed with code {status}")
        return units, loot[: count.value]


def choose_plan(obs, memory, commands, prior, width, guard, audit=None, leaf=None, fight_model=None, trace=None, *, depth=4, reserve_plies=0):
    baseline = int(prior.argmax())
    weights = None
    if fight_model is not None:
        bonus, weights, probs = fight_model.predict(obs,memory,commands)
        prior = prior + bonus
        if trace is not None:
            trace.update(probabilities=probs.tolist(),responses=weights.tolist())
    position = Position(obs, memory, commands, prior, counterdash=guard, leaf=leaf)
    if not position.supported:
        if audit is not None:
            audit["search_capacity_fallback"] += 1
        return baseline
    scores = position.scores(width, depth=depth, weights=weights, reserve_plies=reserve_plies)
    if trace is not None:
        trace.update(scores=scores.tolist(),plans=commands, transitions=position.transitions)
    choice = int(scores.argmax())
    if guard and choice != baseline:
        options = (commands[choice], commands[baseline])
        combat = any(mouse.get("target") for plan in options for mouse in plan["mice"])
        danger = {
            tile
            for tile, (_, active) in memory.traps.items()
            if active <= obs["turnNo"] + 1
        }
        crosses = any(
            tuple(tile) in danger
            for mouse in commands[choice]["mice"]
            for tile in mouse.get("path", ())
        )
        if not combat or crosses:
            choice = baseline
    if audit is not None:
        audit["search_turns"] += 1
        audit["changed_choice"] += choice != baseline
    return choice


def should_recall(obs, memory):
    """Restart a stranded, empty expedition once the server permits team recall."""
    mice = obs.get("mice", [])
    if not 0 < len(mice) <= 2 or memory.max_turns - obs["turnNo"] <= 6:
        return False
    return all(
        not m.get("pocket", {}).get("coins", 0)
        and memory.mouse_stuck_turns.get(m["id"], 0) >= 24
        for m in mice
    )
