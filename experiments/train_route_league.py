"""Evolve solo teacher preferences, clone the elite, evaluate on unseen games."""
import csv
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from ml.muon import MatrixMuon
from agents.archetypes import create_agent
from ml.route_bc import RouteAgent, WEIGHTS
from sim.engine import GameEngine
from sim.maze_gen import random_maze_config

OUT = Path(__file__).resolve().parent / "exp_026_route_bc"


def game(job):
    seed, params, collect, turns = job
    rng = random.Random(seed)
    cfg = random_maze_config(rng,"large")
    cfg.max_turns = turns
    cfg.squad_size = 5
    agent = RouteAgent({**params,"collect": collect})
    opponents = dict(hunter=create_agent("assassin_pack"), economy=create_agent("greedy_farmer"),
                     squad=create_agent("centralized_squad"))
    teams = ["candidate",*opponents]
    rng.shuffle(teams)
    eng = GameEngine(team_ids=teams, maze_cfg=cfg, seed=seed, round_id=f"route-{seed}")
    samples = []
    for i in range(turns):
        commands = {"candidate":agent.act(eng.get_observation("candidate"))}
        if collect and i % 2 == 0:
            samples.extend(agent.samples)
        commands.update({tid:a.act(eng.get_observation(tid)) for tid,a in opponents.items()})
        if eng.step(commands):
            break
    row = next(r for r in eng.get_standings() if r["team_id"]=="candidate")
    return {"seed":seed,"radius":cfg.radius,**row},samples


def record(stage, candidate, params, rows):
    with (OUT/"matches.jsonl").open("a") as f:
        for row in rows:
            print(json.dumps({"stage":stage,"candidate":candidate,"params":params,**row}), file=f)
    print(stage,candidate,[(r["rank"],r["score"]) for r in rows],flush=True)


def train(samples, val):
    import torch
    import torch.nn.functional as F
    from ml.route_net import network
    torch.manual_seed(2026)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=network().to(device)
    def pack(rows):
        width=max(len(x) for x,_ in rows)
        buf=np.zeros((len(rows),width,len(WEIGHTS)),np.float32)
        mask=np.zeros((len(rows),width),bool)
        for i,(x,y) in enumerate(rows):
            buf[i,:len(x)]=x
            mask[i,:len(x)]=True
        return [torch.as_tensor(z,device=device) for z in (buf,mask,[y for _,y in rows])]
    tr,va=pack(samples),pack(val)
    opt=MatrixMuon(model.parameters(),lr=.002)
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=3,factor=.5)
    best=float("inf")
    stale=0
    epoch=0
    while stale < 14:
        epoch+=1
        for ids in torch.randperm(len(samples),device=device).split(128):
            x,mask,y=(a[ids] for a in tr)
            loss=F.cross_entropy(model(x).squeeze(-1).masked_fill(~mask,-1e9),y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            x,mask,y=va
            logits=model(x).squeeze(-1).masked_fill(~mask,-1e9)
            loss=F.cross_entropy(logits,y).item()
            acc=(logits.argmax(-1)==y).float().mean().item()
        sched.step(loss)
        if loss < best-.0005:
            best=loss
            torch.save(model.state_dict(),OUT/"best.pt")
            stale=0
        else:
            stale+=1
        if epoch%5==1:
            print("epoch",epoch,"val_loss",loss,"val_acc",acc,flush=True)
    return str(OUT/"best.pt")


def main():
    rng=np.random.default_rng(20261211)
    elite=WEIGHTS.copy()
    with ProcessPoolExecutor(max_workers=4) as pool:
        for gen in range(2):
            genomes=[elite,*(elite*np.exp(rng.normal(0,.4,len(elite))) for _ in range(2))]
            seeds=[7101+gen*10,7102+gen*10]
            jobs=[(s,{"weights":w.tolist()},False,220) for w in genomes for s in seeds]
            rounds=list(pool.map(game,jobs))
            fitness=[]
            for j,w in enumerate(genomes):
                rows=[r for r,_ in rounds[2*j:2*j+2]]
                record("selection",f"g{gen}-{j}",{"weights":w.tolist()},rows)
                fitness.append((sum(r["score"] for r in rows),-sum(r["rank"] for r in rows)))
            elite=genomes[max(range(len(genomes)),key=fitness.__getitem__)]
        params={"weights":elite.tolist()}
        jobs=[(s,params,True,300) for s in range(7200,7212)]
        samples,val=[],[]
        for i,(row,examples) in enumerate(pool.map(game,jobs)):
            record("validation" if i>=10 else "train","elite",params,[row])
            (val if i>=10 else samples).extend(examples)
        ckpt=train(samples,val)
        for name,policy in (("bc",{"ckpt":ckpt}),("elite",params)):
            rows=[r for r,_ in pool.map(game,[(s,policy,False,450) for s in range(7300,7306)])]
            record("held_out",name,policy,rows)
    print("finished",flush=True)


if __name__=="__main__":
    main()
