"""CMPO post-training on jointly commanded squads in seeded local encounters."""
import json
import pickle
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context

import numpy as np
import torch

from ml.muon import MatrixMuon
from agents.archetypes import create_agent
from experiments.exp_036_bc_synthetic.generate import make_engine, floor_cells, neighbors
from experiments.exp_040_joint_cmpo.train import HERO, WEIGHTS, public, rollout, save, target_distribution
from experiments.exp_041_online_cmpo.loss import cmpo_gradient
from experiments.exp_042_arena_return.train import OUT
from ml.event_reward import EventReward
from ml.joint_squad import load_joint, prepare_turn, tensor_batch
from sim.constants import DIR_VEC

KINDS = ("combat","pickup","contested")

def scene_root(seed):
    rng = random.Random(seed)
    kind = KINDS[seed%3]
    teams = [HERO] if kind=="pickup" else [HERO,"ambush","rival"]
    squad_size = rng.choice((2,3,5))
    eng = make_engine(seed,teams,squad_size)
    for items in (eng.coins,eng.cheese,eng.boots,eng.belts,eng.armors,eng.caps,eng.bags):
        items.clear()
    eng._recompute_observations()
    styles = rng.sample(("assassin_pack","center_camper_ganker","tank_survivor","hydra_pack_breakthrough","adaptive_hybrid"),2)
    actors = {t:create_agent(a) for t,a in zip(teams,("wave_sync_beam", *styles))}
    for t,a in actors.items():
        a.mem.update(public(eng,t))
    eng.turn_no = 12
    floor = [p for p in floor_cells(eng) if p not in eng._exit_set]
    rng.shuffle(floor)
    for start in floor:
        reached = {start}
        shell = {start}
        for _ in range(6):
            shell = {q for p in shell for q in neighbors(eng,p) if q not in reached and q not in eng._exit_set}
            reached.update(shell)
        near = sorted(reached - {start})
        adjacent = [p for p in neighbors(eng,start) if p in reached]
        if len(near)>=max(12,3*squad_size+2) and len(adjacent)>=2:
            break
    else:
        return None
    target = rng.choice(adjacent if seed%2 else near)
    loot = rng.choice([p for p in near if p!=target and abs(p[0]-start[0])+abs(p[1]-start[1])<=4])
    spaces = [p for p in near if p not in (loot,target)]
    rng.shuffle(spaces)
    for t in teams:
        for i,m in enumerate(eng.teams[t].mice):
            pos = start if t==HERO and i==0 else target if t=="ambush" and i==0 else spaces.pop()
            m.x,m.y = pos
            m.in_spawn = False
            m.last_positions = [pos]
            m.hp = rng.choice((20,40,75,100))
            m.cheese = rng.randrange(3)
            m.facing = (max(range(4),key=lambda d: DIR_VEC[d][0]*(target[0]-start[0])+DIR_VEC[d][1]*(target[1]-start[1])) if t==HERO and i==0
                        else rng.randrange(4))
    if kind!="combat":
        eng.coins[loot]=rng.randint(1,4)
        eng.boots.add(spaces.pop())
    eng._recompute_observations()
    obs = public(eng,HERO)
    if kind=="combat" and obs["coins"]:
        raise RuntimeError("Unexpected coin in combat fixture")
    if (kind!="pickup" and not any(e["id"]==eng.teams["ambush"].mice[0].id for e in obs["enemy"])) or (kind!="combat" and not obs["coins"]):
        return None
    return kind, eng, actors, obs

def scene(seed):
    root = scene_root(seed)
    if root is None:
        return None
    kind, eng, actors, obs = root
    row,plans = prepare_turn(actors[HERO],obs,cover_attack=True,avoid_loops=True)
    if len(plans)<2 or (kind!="pickup" and not any(m.get("target") for p in plans for m in p["mice"])):
        return None
    others = {t:a.act(public(eng,t)) for t,a in actors.items() if t!=HERO}
    tracker = EventReward(eng,HERO,replace(WEIGHTS,first_return_cost=.5))
    snapshot = pickle.dumps((eng,actors,tracker),protocol=5)
    scores = np.zeros(len(row["feasible"]),np.float32)
    outcomes=[]
    for i,plan in enumerate(plans):
        events=Counter(attack=int(any(m.get("target") for m in plan["mice"])))
        scores[i],_ = rollout(eng,actors,dict(others,hero=plan),4,tracker,snapshot=snapshot,stats=events)
        outcomes.append(dict(events))
    if np.ptp(scores[:len(plans)])<.1:
        return None
    return dict(row,utility=scores,kind=kind,seed=seed,visible=len(obs["enemy"]),outcomes=outcomes)

def metrics(model,rows):
    totals = {}
    with torch.no_grad():
        for kind in KINDS:
            group = [r for r in rows if r["kind"]==kind]
            data = tensor_batch(group,"cuda")
            chosen = model(*data).argmax(-1).cpu().tolist()
            regret=[r["utility"][r["feasible"]].max()-r["utility"][i] for r,i in zip(group,chosen)]
            events = Counter()
            for r,i in zip(group,chosen):
                events.update(r["outcomes"][i])
            totals[kind] = dict(n=len(group),regret=float(np.mean(regret)),best=int(np.isclose(regret,0).sum()),**events)
    return totals

def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    with ProcessPoolExecutor(4,mp_context=get_context("spawn")) as workers:
        splits=[]
        for start,count in ((430002,150),(440001,36),(450000,48)):
            rows=[r for r in workers.map(scene,range(start,start+count)) if r is not None]
            print(start,dict(Counter(r["kind"] for r in rows)),flush=True)
            if set(r["kind"] for r in rows)!=set(KINDS):
                raise RuntimeError("Missing scenario family")
            splits.append(rows)
    train,val,test=splits
    model,meta=load_joint(OUT/"current.pt","cuda")
    model.eval()
    before=metrics(model,test)
    data=tensor_batch(train,"cuda")
    u=torch.as_tensor(np.stack([r["utility"] for r in train]),device="cuda")
    with torch.no_grad():
        encoded=model.encode(data[0],data[-2])
        targets=target_distribution(model.score_encoded(*encoded,*data[1:]),u,data[-1])
    opt=MatrixMuon((p for p in model.parameters() if p.requires_grad),lr=.0002,fused=True)
    best=float("inf")
    for epoch in range(1,13):
        logits=model.score_encoded(*encoded,*data[1:])
        _, grad=cmpo_gradient(logits.detach(),targets)
        opt.zero_grad(set_to_none=True)
        logits.backward(grad)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        metric=np.mean([v["regret"] for v in metrics(model,val).values()])
        if metric<best:
            best=metric
            save(OUT/"tactics.pt",model,dict(meta,tactics_epoch=epoch,cover_attack=True,avoid_loops=True))
    trained,_=load_joint(OUT/"tactics.pt","cuda")
    result=dict(before=before,after=metrics(trained.eval(),test),validation_regret=float(best),
                splits=[{k:sum(r["kind"]==k for r in rows) for k in KINDS} for rows in splits],
                seeds=[[r["seed"] for r in rows] for rows in splits])
    (OUT/"tactics.json").write_text(json.dumps(result,indent=2))
    print(result["after"],flush=True)

if __name__=="__main__":
    main()
