"""Paired counterfactuals from real positions in the fresh local matches."""

import random
from copy import deepcopy

import numpy as np

from experiments.exp_040_joint_cmpo.train import public

from .features import vector


def attack(plan):
    return any(m.get("target") for m in plan["mice"])


def branch(engine, agents, cmds, hero, plan):
    immutable = {
        id(agents[hero].model): agents[hero].model,
        id(agents[hero].fight_model): agents[hero].fight_model,
    }
    sim, policies = deepcopy((engine, agents), immutable)
    policies[hero].trace_fights = False
    policies[hero].mem.last_cmd_paths = {
        m["id"]: m["path"] for m in plan["mice"] if m.get("path")
    }
    team = sim.teams[hero]
    start = team.score
    cohort = [m for m in team.mice if m.alive]
    carriers = [m for m in cohort if m.coins]
    kills = loss = delivered = 0
    events = None
    for step in range(16):
        moves = (
            dict(cmds, **{hero: plan})
            if step == 0
            else {tid: p.act(public(sim, tid)) for tid, p in policies.items()}
        )
        done = sim.step(moves)
        kills += team.step_kills
        loss += team.step_deaths
        delivered += team.step_evac_coins
        if step == 7:
            events = [
                int(kills > 0),
                int(all(m.hp <= 0 for m in cohort)),
                int(any(m.evacuated for m in carriers)),
            ]
        if done:
            break
    return {
        "points": team.score - start,
        "kills": kills,
        "losses": loss,
        "delivered": delivered,
        "events": events,
    }


class Audit:
    def __init__(self):
        self.rows = []
        self.last = -100

    def __call__(self, engine, agents, cmds, hero):
        turn = engine.turn_no
        if turn - self.last < 100 or turn > 884:
            return
        trace = agents[hero].fight_trace or {}
        plans = trace.get("plans", [])
        if not plans:
            return
        chosen = plans.index(cmds[hero])
        is_attack = attack(plans[chosen])
        others = [
            i
            for i, p in enumerate(plans)
            if attack(p) != is_attack and np.isfinite(trace["scores"][i])
        ]
        if not others:
            return
        alt = max(others, key=lambda i: trace["scores"][i])
        state = random.getstate()
        npstate = np.random.get_state()
        outcomes = {}
        obs = public(engine, hero)
        try:
            for i in [chosen, alt]:
                random.setstate(state)
                np.random.set_state(npstate)
                res = branch(engine, agents, cmds, hero, plans[i])
                res.update(
                    prob=trace["probabilities"][i],
                    features=vector(obs, agents[hero].mem, plans[i]),
                )
                outcomes["attack" if attack(plans[i]) else "passive"] = res
        finally:
            random.setstate(state)
            np.random.set_state(npstate)
        self.rows.append(dict(turn=turn, chose_attack=is_attack, **outcomes))
        self.last = turn
