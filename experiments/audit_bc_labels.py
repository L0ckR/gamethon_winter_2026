"""Reproduce the v2 label path and count which commands received WAIT."""
import collections
import random

from agents.archetypes import create_agent
from ml.features import MAX_CANDS, MAX_ENEMIES
from sim.engine import GameEngine
from sim.maze_gen import random_maze_config


def audit(seed):
    rng=random.Random(seed)
    names=["centralized_squad","centralized_squad",*rng.sample(["assassin_pack","center_camper_ganker","wave_sync_beam","tank_survivor","greedy_farmer","ring_sweeper"],4)]
    teams={f"t{i}_{n}":create_agent(n) for i,n in enumerate(names)}
    cfg=random_maze_config(random.Random(seed),"small")
    cfg.max_turns=260
    eng=GameEngine(list(teams),cfg,seed=seed,round_id=f"audit-{seed}")
    counts={t:collections.Counter() for t in teams}
    while not eng.finished:
        cmds={}
        for t,ag in teams.items():
            obs=eng.get_observation(t)
            cmd=ag.act(obs)
            cmds[t]=cmd
            if eng.turn_no%2: continue
            by_id={m["id"]:m for m in cmd["mice"]}
            targets=ag.last_debug.get("targets",{})
            enemies=list(ag.mem.enemies.values())[:MAX_ENEMIES]
            for m in obs.get("mice",[]):
                mid=m["id"]
                c=by_id.get(mid,{})
                counts[t]["decisions"]+=1
                e=next((x for x in enemies if x["id"]==c.get("target")),None)
                if e is not None:
                    mapped=(not m.get("dashCooldown") and not e.get("immunityTurns") and mid in e.get("seenBy",[]) and sum(abs(a-b) for a,b in zip(m["position"],e["position"]))<=13)
                else:
                    mapped=bool(c.get("heal") or c.get("facing") or mid in targets)
                if not mapped:
                    counts[t]["wait"]+=1
                    if c.get("path"):
                        counts[t]["path_as_wait"]+=1
                    if cmd.get("recall"):
                        counts[t]["recall_as_wait"]+=1
        eng.step(cmds)
    result=collections.Counter()
    for r in eng.get_standings()[:2]:
        result.update(counts[r["team_id"]])
    return result

if __name__=="__main__":
    total=collections.Counter()
    for seed in range(5000,5004):
        total.update(audit(seed))
    print(dict(total))
