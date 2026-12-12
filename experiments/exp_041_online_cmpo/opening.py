"""Reproduce the first 100 turns on the paired benchmark maps and count per-mouse loops."""
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import json
import random
import sys
from experiments.exp_041_online_cmpo.train import OUT
from experiments.bc_live_league import LEAGUE_OPPONENTS
from agents.archetypes import create_agent
from sim.engine import GameEngine
from sim.maze_gen import random_maze_config

def run(job):
    seed, scale, guard = job
    rivals = (LEAGUE_OPPONENTS * 2)[:24]
    tid = "cand_joint_cmpo_bc"
    ids = [tid]+[f"opp{i}_{a}" for i,a in enumerate(rivals)]
    cfg = random_maze_config(random.Random(seed),scale)
    cfg.num_spawns = max(cfg.num_spawns,len(ids))
    cfg.max_turns = 900
    eng = GameEngine(ids,cfg,seed=seed,round_id=f"paired041-s{seed}")
    hero = create_agent("joint_cmpo_bc",dict(ckpt=str(OUT/"iteration_003.pt"),cover_attack=True,avoid_loops=guard))
    agents = {tid:hero, **{i:create_agent(a) for i,a in zip(ids[1:],rivals)}}
    history = defaultdict(lambda:deque(maxlen=9))
    stats = Counter()
    repeat_causes = Counter()
    for _ in range(100):
        obs = eng.get_observation(tid)
        for m in obs.get("mice",[]):
            history[m["id"]].append(tuple(m["position"]))
        cmds = {i:a.act({k:v for k,v in eng.get_observation(i).items() if k!="_simMeta"}) for i,a in agents.items()}
        eng.step(cmds)
        for m in eng.get_observation(tid).get("mice",[]):
            prev = history[m["id"]]
            if prev:
                pos = tuple(m["position"])
                stats["mouse_turns"]+=1
                stats["repeat"]+=prev.count(pos)>=2
                stats["stationary"]+=prev[-1]==pos
                if prev.count(pos)>=2:
                    move = next((v for v in eng.teams[tid].last_moves if v["mouseId"]==m["id"]), {})
                    command = next((v for v in cmds[tid]["mice"] if v["id"]==m["id"]), {})
                    key = next((k for k in ("target","path","heal","facing") if command.get(k)), "wait")
                    repeat_causes[key+"/"+(move.get("reason") or "ok")] += 1
        stats["kills"]+=eng.teams[tid].step_kills
        stats["attacks"]+=sum(bool(m.get("target")) for m in cmds[tid]["mice"])
    return dict(seed=seed,scale=scale,repeat_causes=dict(repeat_causes),**stats)

if __name__=="__main__":
    guarded = sys.argv[1]=="guard"
    with ProcessPoolExecutor(4,mp_context=get_context("spawn")) as pool:
        rows=list(pool.map(run,[(s,z,guarded) for s in (20390,20491) for z in ("large","server")]))
    (OUT/("opening_fixed.json" if guarded else "opening_before.json")).write_text(json.dumps(rows,indent=2))
    print(rows)
