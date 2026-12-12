"""Warm-start solo BC on completed live rounds, validating on a separate round."""
from collections import Counter, defaultdict
from pathlib import Path
import json

import numpy as np
import torch
from torch.nn import functional as F

from ml.muon import MatrixMuon
from ml.features import MAX_CANDS, MAX_ENEMIES, extract_entity_features
from ml.mobile_agent import HistoryBCAgent
from ml.train_bc_v2 import _write_ml_metrics
from sim.constants import NAME_TO_DIR
from sim.pathfinder import find_path

OUT = Path(__file__).resolve().parent
PARENT = OUT.parent / "exp_029_server25/best.pt"
FIELDS = ("ego","global","allies","ally_mask","enemies","enemy_mask","cands","cand_mask","action_mask")
GEAR = ("boots","belt","armor","cap")


def archived_rounds():
    rounds, names = defaultdict(dict), {}
    # Freeze the dataset before live test-6. Some old files cross a round boundary.
    for path in sorted((OUT.parent / "live_logs").glob("dats-escape-test-[1-5]_*.jsonl")):
        first = True
        for line in path.open():
            row = json.loads(line)
            if row.get("_type") != "turn":
                continue
            obs = row["obs"]
            rid = obs["roundId"]
            if first:
                names[rid] = path.name.split("_")[0]
                first = False
            rounds[rid][obs["turnNo"]] = row
    return {names[rid]: rows for rid, rows in rounds.items() if rid in names}


def label(brain, m, cands, enemies, mask, command, outcome, turn, picked_gear):
    mid, pos = m["id"], tuple(m["position"])
    if picked_gear and outcome and outcome.get("completed") and not outcome.get("reason"):
        end = tuple(outcome["position"])
        for i, c in enumerate(cands):
            if mask[i] and (c.x,c.y) == end and (c.kind == "bag" or c.kind in picked_gear):
                return i, "observed_gear_at_" + c.kind
    if outcome and outcome.get("completed") and not outcome.get("reason"):
        if command.get("target"):
            for i, e in enumerate(enemies):
                if e["id"] == command["target"] and mask[MAX_CANDS+i]:
                    return MAX_CANDS+i, "observed_dash"
        elif command.get("path"):
            end = tuple(command["path"][-1])
            if end == tuple(outcome["position"]):
                for i, c in enumerate(cands):
                    if end == (c.x,c.y) and mask[i]:
                        return i, "observed_" + c.kind
        elif command.get("heal") and m["hp"] < 100 and m["pocket"]["cheese"]:
            idx = MAX_CANDS + MAX_ENEMIES + 4 + min(command["heal"],2) - 1
            if mask[idx]:
                return idx, "observed_heal"
        elif command.get("facing") and command["facing"] != m["facing"] and turn % 4 == 0:
            return MAX_CANDS + MAX_ENEMIES + NAME_TO_DIR[command["facing"]], "observed_turn"

    mem = brain.mem
    if not cands:
        return None
    cargo = m["pocket"]["coins"]
    # Teacher labels use only the current observation and accumulated local memory.
    if cargo >= 5 + 2 * bool(m["equipment"].get("belt")):
        for i, c in enumerate(cands):
            if mask[i] and (c.kind == "exit" or (c.x,c.y) == mem.center_est) and pos != (c.x,c.y):
                return i, "teacher_delivery"
    for i, c in enumerate(cands):
        if not mask[i] or c.kind not in (*GEAR,"bag") or abs(c.x-pos[0])+abs(c.y-pos[1]) > m["speed"]:
            continue
        walk = mem.get_walkable_mask(allow_unknown=False, allow_spawn=pos in mem.spawn_cells)
        start = pos[0]-mem.ox,pos[1]-mem.oy
        target = c.x-mem.ox,c.y-mem.oy
        if not mem.in_bounds(c.x,c.y):
            continue
        path = find_path(walk,mem.get_active_trap_avoid_mask(),start,target,max_steps=m["speed"])
        if path is not None and not any((x+mem.ox,y+mem.oy) in mem.forbidden_cells for x,y in path):
            return i, "teacher_" + c.kind
    if turn % 8:
        return None
    left = max(1, mem.max_turns-turn)
    best = brain._beam_search_mouse(m,cands,brain._compute_wave_horizon([m],left),left,mem.build_enemy_dash_threats())
    i = cands.index(best)
    if mask[i]:
        return i, "teacher_" + best.kind


def collect(agent, rows):
    samples, counts, brains = [], Counter(), {}
    for turn, row in sorted(rows.items()):
        obs, cmd = row["obs"], row["cmd"]
        commands = {c["id"]:c for c in cmd.get("mice",[])}
        accepted = row.get("move_http") == 200 and row.get("move_resp",{}).get("code") == 0 and not row["move_resp"].get("errors")
        later = rows.get(turn+1,{}).get("obs",{})
        moves = {v["mouseId"]:v for v in later.get("moves",[]) if accepted}
        after = {m["id"]:m for m in later.get("mice",[])}
        mice = obs.get("mice") or []
        brains = {m["id"]:brains[m["id"]] for m in mice if m["id"] in brains}
        for m in mice:
            mid = m["id"]
            if mid not in brains:
                brains[mid] = agent.make_brain()
            brain = brains[mid]
            local = dict(obs,mice=[m],moves=[v for v in obs.get("moves",[]) if v["mouseId"]==mid],
                         enemy=[e for e in obs.get("enemy",[]) if mid in e.get("seenBy",[])])
            brain.mem.update(local)
            mc = commands.get(mid,{})
            picked_gear = {slot for slot in GEAR if mid in after and
                           after[mid]["equipment"].get(slot,0) > m["equipment"].get(slot,0)}
            if turn % 2 == 0 or (mid in moves and (mc.get("target") or picked_gear)):
                mem = brain.mem
                cands = brain.policy_candidates(m,mem.get_frontiers(max_count=30))
                enemies = list(mem.enemies.values())[:MAX_ENEMIES]
                dash = [m.get("dashCooldown",0)==0 and not e.get("immunityTurns") and mid in e.get("seenBy",[])
                        and sum(abs(x-y) for x,y in zip(m["position"],e["position"]))<=13 for e in enemies]
                feats = extract_entity_features(mem,m,[m],cands,enemies,dash)
                brain.solo_history.encode(feats,mem,m)
                choice = label(brain,m,cands,enemies,feats["action_mask"],mc,moves.get(mid),turn,picked_gear)
                if choice:
                    idx, source = choice
                    samples.append((feats,idx))
                    counts[source] += 1
            brain.solo_history.advance(local, cmd)
            brain.mem.last_cmd_paths = {mid:mc["path"]} if accepted and mc.get("path") else {}
    return samples, counts


def train():
    torch.manual_seed(3400)
    logs = ["BC · загружаю архив серверных раундов"]
    chart = []
    _write_ml_metrics("bc_v2_collecting", chart, logs, OUT)
    agent = HistoryBCAgent({"ckpt":str(PARENT),"delivery_targets":True})
    model = agent.prototype.model
    device = agent.prototype.device
    groups, stats = {"train":[], "val":[]}, {}
    for name, rows in sorted(archived_rounds().items()):
        split = "val" if name.endswith("-5") else "train"
        samples, counts = collect(agent, rows)
        groups[split].extend(samples)
        stats[name] = dict(split=split, turns=len(rows), labels=counts)
        print(name,len(samples),counts,flush=True)
        logs.append(f"{name} · {len(samples)} примеров · {split}")
        _write_ml_metrics("bc_v2_collecting", chart, logs, OUT)
    (OUT/"labels.json").write_text(json.dumps(stats,indent=2))
    def pack(samples):
        tensors = [torch.as_tensor(np.stack([s[0][k] for s in samples]),device=device) for k in FIELDS]
        return tensors, torch.tensor([s[1] for s in samples],device=device)
    x,y = pack(groups["train"])
    vx,vy = pack(groups["val"])
    # Adapt the pointer/action heads. Retain the representation from 25-team BC.
    for name,p in model.named_parameters():
        p.requires_grad_(name.startswith(("actor_query.","cand_key.","enemy_key.","extra_head.")))
    opt = MatrixMuon((p for p in model.parameters() if p.requires_grad),lr=4e-5)
    def validate():
        model.eval()
        with torch.no_grad():
            logits = torch.cat([model(*(v[i:i+128] for v in vx))[0] for i in range(0,len(vy),128)])
            return float(F.cross_entropy(logits,vy)),float((logits.argmax(-1)==vy).float().mean())
    baseline, acc = validate()
    best, best_ep = baseline, 0
    history = [(0,best,acc)]
    chart.append(dict(epoch=0, val_loss=best, acc=acc))
    _write_ml_metrics("bc_v2_training", chart, logs, OUT)
    source_ckpt = torch.load(PARENT,map_location="cpu",weights_only=True)
    def save():
        torch.save({k:source_ckpt[k] for k in ("d_model","nhead","num_layers")} |
                   {"model":model.state_dict(),"epoch":best_ep,"val_loss":best},OUT/"best.pt")
    save()
    for ep in range(1,17):
        model.train()
        for ids in torch.randperm(len(y),device=device).split(128):
            logits = model(*(v[ids] for v in x))[0]
            loss = F.cross_entropy(logits,y[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        loss,acc=validate()
        history.append((ep,loss,acc))
        chart.append(dict(epoch=ep, val_loss=loss, acc=acc))
        logs.append(f"Эпоха {ep} · val_loss {loss:.4f} · точность {acc:.1%}")
        _write_ml_metrics("bc_v2_training", chart, logs, OUT)
        if loss < best-1e-4:
            best,best_ep=loss,ep
            save()
        elif ep-best_ep >= 4:
            break
    (OUT/"fit.json").write_text(json.dumps(dict(parent=str(PARENT),train=len(y),validation=len(vy),best_epoch=best_ep,history=history),indent=2))
    _write_ml_metrics("bc_v2_ready", chart, logs, OUT)
    print("best epoch",best_ep,"loss",baseline,"->",best,flush=True)


if __name__=="__main__":
    train()
