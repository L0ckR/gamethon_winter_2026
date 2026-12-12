"""GRPO-style same-snapshot counterfactual groups evaluated by GameEngine."""
from __future__ import annotations
import argparse, json, random
from pathlib import Path
import numpy as np
from copy import deepcopy
from generate import make_engine, floor_cells, path_map, path_to, policy_inputs
from sim.constants import DIR_VEC
from ml.features import MAX_CANDS, MAX_ENEMIES

OUT = Path(__file__).parent

def combat_group(seed):
    eng=make_engine(seed,("hero","foe"),1); pairs=[(p,n) for p in floor_cells(eng) if p not in eng._exit_set for n in __import__('generate').neighbors(eng,p) if n not in eng._exit_set]
    p,tp=random.Random(seed).choice(pairs); a=eng.teams['hero'].mice[0]; t=eng.teams['foe'].mice[0]; a.x,a.y,a.in_spawn=*p,False; t.x,t.y,t.in_spawn=*tp,False; d=DIR_VEC.index((tp[0]-p[0],tp[1]-p[1])); a.facing=d;t.facing=(d+2)%4;t.hp=40;a.hp=35;a.cheese=1; eng._recompute_observations(); feats,_,foes=policy_inputs(eng); ei=next((i for i,e in enumerate(foes) if e['id']==t.id),0); dash={'id':a.id,'target':t.id,'path':[list(tp)]}; heal={'id':a.id,'heal':1}; wait={'id':a.id};
    branches=[MAX_CANDS+ei,MAX_CANDS+MAX_ENEMIES+4,42]; response={'foe':{'mice':[{'id':t.id,'target':a.id,'path':[list(p)]}]}}; cmds=[{'hero':{'mice':[dash]}},{'hero':{'mice':[heal]}}, {'hero':{'mice':[wait]}}]; returns=[]
    for cmd in cmds:
        x=deepcopy(eng); hp=x.teams['hero'].mice[0].hp; score=x.teams['hero'].score; x.step({**cmd,**response}); aa=x.teams['hero'].mice[0]; returns.append(float(2*aa.alive + 3*(not x.teams['foe'].mice[0].alive) + (aa.hp-hp)/100 + (x.teams['hero'].score-score)/100))
    return {'seed':seed,'scenario':'combat_counterfactual','group':'combat','features':feats,'actions':branches,'returns':returns}

def pickup_group(seed, guarded=False):
    eng=make_engine(seed); m=eng.teams['hero'].mice[0]; start=next(p for p in floor_cells(eng) if p not in eng._exit_set); m.x,m.y,m.in_spawn=*start,False; prev=path_map(eng,start); cells=sorted((p for p in prev if p!=start and p not in eng._exit_set),key=lambda q:len(path_to(prev,q))); direct,safe=cells[4],cells[12]; eng.boots.add(direct);eng.belts.add(safe)
    if guarded: from sim.engine import StationaryTrap; eng.stationary_traps[direct]=StationaryTrap(*direct,'hatch',0)
    eng._recompute_observations(); feats,cands,_=policy_inputs(eng); opts=[(i,c) for i,c in enumerate(cands) if c.kind in ('boots','belt')]; opts=opts[:4]; actions=[i for i,_ in opts]; returns=[]
    for i,c in opts:
        x=deepcopy(eng); mm=x.teams['hero'].mice[0]; route=path_to(path_map(x,(mm.x,mm.y)),(c.x,c.y)); hp=mm.hp
        if route:
            x.step({'hero':{'mice':[{'id':mm.id,'path':[list(q) for q in route[:mm.speed]]}]}})
        returns.append(float((getattr(mm,c.kind,0)>0)*2 + (mm.hp-hp)/100))
    return {'seed':seed,'scenario':'guarded_pickup' if guarded else 'safe_pickup','group':'pickup','features':feats,'actions':actions,'returns':returns}

def multi_combat_group(seed):
    eng=make_engine(seed,("hero","foe"),3); hs=eng.teams['hero'].mice; fs=eng.teams['foe'].mice
    cells=[p for p in floor_cells(eng) if p not in eng._exit_set]; center=cells[seed%len(cells)]; neigh=list(__import__('generate').neighbors(eng,center))
    if len(neigh)<2: return combat_group(seed)
    for i,m in enumerate(hs): q=center if i==0 else neigh[i-1]; m.x,m.y,m.in_spawn=q[0],q[1],False
    for i,m in enumerate(fs): q=neigh[(i+2)%len(neigh)]; m.x,m.y,m.in_spawn=q[0],q[1],False; m.hp=50; m.facing=2
    hs[0].hp=70; hs[0].cheese=1; eng._recompute_observations(); feats,_,foes=policy_inputs(eng); visible=foes[:2]
    actions=[]; cmds=[]
    for e in visible:
        ai=MAX_CANDS+next(i for i,f in enumerate(foes) if f['id']==e['id'])
        if feats['action_mask'][ai]: actions.append(ai); cmds.append({'id':hs[0].id,'target':e['id'],'path':[list(e['position'])]})
    actions += [40,42]; cmds += [{'id':hs[0].id,'heal':1},{'id':hs[0].id}]; returns=[]
    response={'foe':{'mice':[{'id':f.id,'target':hs[0].id,'path':[list(hs[0].to_dto()['position'])]} for f in fs[:2]]}}
    for action,mc in zip(actions,cmds):
        x=deepcopy(eng); hp=x.teams['hero'].mice[0].hp
        for _ in range(4): x.step({'hero':{'mice':[mc]},**response}); mc={'id':x.teams['hero'].mice[0].id}
        alive=sum(m.alive for m in x.teams['hero'].mice); kills=sum(not m.alive for m in x.teams['foe'].mice); returns.append(float(2*alive+kills*3+x.teams['hero'].mice[0].hp/100))
    return {'seed':seed,'scenario':'multi_combat_h4','group':'combat_multi','features':feats,'actions':actions,'returns':returns}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--n',type=int,default=200);ap.add_argument('--out',type=Path,default=OUT/'branches.npz');args=ap.parse_args(); groups=[]
    for s in range(70000,70000+args.n): groups.extend([combat_group(s),multi_combat_group(s+200000),pickup_group(s),pickup_group(s+100000,True)])
    G=max(len(g['actions']) for g in groups); keys=groups[0]['features']; batch={k:np.stack([g['features'][k] for g in groups]) for k in keys}; ba=np.full((len(groups),G),-1,np.int64); br=np.zeros((len(groups),G),np.float32); bm=np.zeros((len(groups),G),bool)
    for i,g in enumerate(groups): ba[i,:len(g['actions'])]=g['actions'];br[i,:len(g['returns'])]=g['returns'];bm[i,:len(g['actions'])]=True
    np.savez_compressed(args.out,**batch,branch_actions=ba,branch_returns=br,branch_mask=bm,seed=np.array([g['seed'] for g in groups]),scenario=np.array([g['scenario'] for g in groups]),group=np.array([g['group'] for g in groups]))
    (args.out.with_suffix('.jsonl')).write_text('\n'.join(json.dumps({k:g[k] for k in ('seed','scenario','group','actions','returns')}) for g in groups)+'\n');print({'groups':len(groups),'max_branches':G,'out':str(args.out)})
if __name__=='__main__': main()
