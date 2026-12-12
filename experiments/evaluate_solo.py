"""Reproducible solo-policy comparison with archived checkpoints and per-game outcomes."""
import argparse
import csv
import datetime
import json
import os
import pathlib
import statistics
from concurrent.futures import ProcessPoolExecutor

from experiments.run_benchmark import ROOT, CSV_FIELDS, run_single_match

OPPONENTS=["greedy_farmer","assassin_pack","centralized_squad","hydra_pack_breakthrough"]


def register(eid, arch, params, description, parent, rows):
    path=ROOT/"experiments.csv"
    with path.open() as f:
        entries=list(csv.DictReader(f))
    previous=next((r for r in entries if r["exp_id"]==eid),None)
    entry=dict(previous or {})
    entry.update(exp_id=eid,timestamp=entry.get("timestamp") or datetime.datetime.now().isoformat(),
                 parent_id=parent,algo_type=arch,description=description,params_json=json.dumps(params),
                 status=entry.get("status") or "tested")
    entry.update(sim_mean_score=round(statistics.mean(r["score"] for r in rows),2),
                 sim_p50_score=statistics.median(r["score"] for r in rows),
                 sim_winrate=round(statistics.mean(r["won"] for r in rows)*100,1))
    for k,out in (("losses","sim_avg_losses"),("kills","sim_avg_kills"),("expeditions","sim_avg_expeditions"),("turn_ms","sim_turn_ms")):
        if all(k in r for r in rows):
            entry[out]=round(statistics.mean(r[k] for r in rows),2)
    if previous:
        previous.update(entry)
    else:
        entries.append(entry)
    tmp=path.with_suffix(".update")
    with tmp.open("w") as f:
        w=csv.DictWriter(f,fieldnames=CSV_FIELDS);w.writeheader();w.writerows(entries)
    os.replace(tmp,path)


def compare(checkpoint):
    variants=[
        ("exp_025_ppo_mobile_solo","ppo_mobile_solo",{"ckpt":str(ROOT/"ml/checkpoints/ppo_cuda_best.pt")},"Mobile PPO baseline","exp_024_bc_solo"),
        ("exp_027_solo_history","solo_history_bc",{"ckpt":str(checkpoint)},"BC on independent beam demonstrations, position and four decisions","exp_024_bc_solo"),
        ("exp_028_genetic_moves","solo_history_bc",{"ckpt":str(checkpoint),"genetic_moves":True},"History BC with evolved escape paths","exp_027_solo_history")]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for eid,arch,params,desc,parent in variants:
            out=ROOT/"experiments"/eid
            out.mkdir(exist_ok=True)
            jobs=[(eid,arch,params,OPPONENTS,s,360,"large",False) for s in (9131,9132,9133,9134)]
            rows=[]
            for row in pool.map(run_single_match,jobs):
                rows.append(row)
                print(eid,row["seed"],row["score"],row["rank"],flush=True)
            (out/"solo_comparison.json").write_text(json.dumps({"jobs":jobs,"rows":rows},indent=2))
            register(eid,arch,params,desc,parent,rows)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("checkpoint",type=pathlib.Path)
    compare(parser.parse_args().checkpoint.resolve())
