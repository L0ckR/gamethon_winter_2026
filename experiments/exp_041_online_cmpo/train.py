"""Online CMPO. Each iteration starts new games under the last published policy."""
from dataclasses import replace
import json
import pickle
import random
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from ml.muon import MatrixMuon
from agents.archetypes import create_agent
from experiments.exp_040_joint_cmpo.train import HERO, RIVALS, WEIGHTS, public, rollout, save, target_distribution
from experiments.exp_041_online_cmpo.loss import cmpo_gradient
from ml.event_reward import EventReward
from ml.joint_squad import load_joint, prepare_turn, tensor_batch
from sim.engine import GameEngine
from sim.maze_gen import random_maze_config

OUT = Path(__file__).resolve().parent
BASE = OUT.parent / "exp_040_joint_cmpo" / "best.pt"
CURRENT = OUT / "current.pt"

def collect(job, inspect_position=None):
    path, seed, rate, radius_scale, *cost = job
    rivals = RIVALS * (cost[1] if len(cost)>1 else 1)
    rng = random.Random(seed)
    cfg = random_maze_config(rng, "small")
    cfg.radius = max(37,round(cfg.radius * radius_scale))
    cfg.num_spawns = max(cfg.num_spawns, len(rivals)+1)
    cfg.max_turns = 135
    actors = {HERO:create_agent("wave_sync_beam", {"enable_recall":False}),
              **{f"opp{i}":create_agent(a) for i,a in enumerate(rivals)}}
    eng = GameEngine(list(actors), cfg, seed=seed, round_id=f"online-{seed}")
    policy,_ = load_joint(path, "cuda")
    policy.eval()
    tracker = EventReward(eng,HERO,replace(WEIGHTS,first_return_cost=cost[0]) if cost else WEIGHTS)
    rows = []
    quota = round(8*rate + rng.uniform(-.49,.49))
    remaining = {True:quota, False:8-quota}
    contacts = active = 0
    while not eng.finished and any(remaining.values()):
        obs = public(eng,HERO)
        prepared = prepare_turn(actors[HERO],obs,cover_attack=True,avoid_loops=True)
        cmds = {t:a.act(public(eng,t)) for t,a in actors.items() if t!=HERO}
        cmds[HERO] = {"mice":[],"turnNo":eng.turn_no,"roundId":eng.round_id}
        if prepared:
            row, plans = prepared
            with torch.inference_mode():
                scores = policy(*tensor_batch([row],"cuda"))[0]
                idx = int(scores.argmax())
            cmds[HERO] = plans[idx]
            contact = bool(obs.get("enemy"))
            active += 1
            contacts += contact
            if remaining[contact] and eng.turn_no % 3 == seed % 3 and len(plans)>1:
                attack = [i for i,p in enumerate(plans) if any(m.get("target") for m in p["mice"])]
                indices = list(dict.fromkeys([idx, *rng.sample(attack,min(1,len(attack))), *rng.sample(range(len(plans)),len(plans))]))[:5]
                utility = np.zeros(len(row["feasible"]),dtype=np.float32)
                snapshot = pickle.dumps((eng, actors, tracker), protocol=pickle.HIGHEST_PROTOCOL)
                for i in indices:
                    utility[i],_ = rollout(eng, actors, dict(cmds,hero=plans[i]), 6, tracker, snapshot=snapshot)
                if np.ptp(utility[indices]) > .05:
                    mask = np.zeros_like(row["feasible"])
                    mask[indices] = True
                    attacking = [i for i in indices if i in attack]
                    passive = [i for i in indices if i not in attack]
                    attack_wins = bool(attacking and passive and
                                       max(utility[attacking]) > max(utility[passive]) + .05)
                    rows.append(dict(row, feasible=mask, utility=utility, contact=contact,
                                     attack_wins=attack_wins, missed_attack=attack_wins and idx not in attack))
                    if inspect_position is not None:
                        rows[-1]["inspection"] = inspect_position(
                            obs, actors[HERO].mem, plans, indices, idx, scores, utility, seed)
                    remaining[contact] -= 1
        actors[HERO].mem.last_cmd_paths = {m["id"]:m["path"] for m in cmds[HERO]["mice"] if m.get("path")}
        tracker.before_step(eng,obs)
        eng.step(cmds)
        tracker.after_step(eng,cmds[HERO])
    return rows, contacts, active

def main(out=OUT, base=BASE, first_return_cost=0., seed_base=410000, updates=None, rival_copies=1):
    current = out / "current.pt"
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    print(torch.cuda.get_device_name(),flush=True)
    rate = json.loads((OUT/"contacts.json").read_text())["rate"]
    torch.set_float32_matmul_precision("high")
    progress = out/"progress.jsonl"
    meta_ckpt = torch.load(current,map_location="cpu",weights_only=True) if current.exists() else {}
    iteration = meta_ckpt.get("iteration",0)
    scale = meta_ckpt.get("radius_scale",1.)
    model, meta = load_joint(current if current.exists() else base, "cuda")
    model.eval()
    opt = MatrixMuon((p for p in model.parameters() if p.requires_grad),lr=0.00015,fused=True)
    if "optimizer" in meta_ckpt:
        opt.load_state_dict(meta_ckpt["optimizer"])
    del meta_ckpt
    with ProcessPoolExecutor(4,mp_context=get_context("spawn")) as workers:
        stop = None if updates is None else iteration + updates
        while stop is None or iteration < stop:
            iteration += 1
            parent = current if current.exists() else base
            started = time.monotonic()
            seeds = list(range(seed_base+iteration*4,seed_base+4+iteration*4))
            chunks = list(workers.map(collect,[(parent,s,rate,scale,first_return_cost,rival_copies) for s in seeds]))
            rows = [r for chunk,_,_ in chunks for r in chunk]
            contact = sum(c for _,c,_ in chunks)/sum(a for _,_,a in chunks)
            next_scale = float(np.clip(scale * (1+.20*(contact-rate)),.78,1.8))
            if len(rows)<2:
                raise RuntimeError("Insufficient rollout diversity")
            fit = time.monotonic()
            data = tensor_batch(rows,"cuda")
            utility = torch.as_tensor(np.stack([r["utility"] for r in rows]),device="cuda")
            with torch.no_grad():
                encoded = model.encode(data[0], data[-2])
                target = target_distribution(model.score_encoded(*encoded,*data[1:]),utility,data[-1]).contiguous()
            logits = model.score_encoded(*encoded,*data[1:])
            loss,grad = cmpo_gradient(logits.detach(),target)
            opt.zero_grad(set_to_none=True)
            logits.backward(grad)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            value = loss.item()
            if not np.isfinite(value):
                raise RuntimeError("Nonfinite CMPO loss")
            meta.update(iteration=iteration,radius_scale=next_scale,cover_attack=True,optimizer=opt.state_dict())
            if iteration==1:
                save(out/"iteration_001.pt",model,meta)
            save(current,model,meta)
            report = dict(iteration=iteration,seeds=seeds,rows=len(rows),contact_rate=contact,
                          sampled_rate=sum(r["contact"] for r in rows)/len(rows),radius_scale=scale,
                          rollout_seconds=fit-started,fit_seconds=time.monotonic()-fit,loss=value,
                          rivals=len(RIVALS)*rival_copies, first_return_cost=first_return_cost, optimizer_steps=1, better_attack=sum(r["attack_wins"] for r in rows),
                          missed_better_attack=sum(r["missed_attack"] for r in rows))
            with progress.open("a") as log:
                log.write(json.dumps(report)+"\n")
            print(report,flush=True)
            scale = next_scale

if __name__=="__main__":
    main()
