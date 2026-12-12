from __future__ import annotations
import argparse
from copy import deepcopy
from pathlib import Path
import numpy as np
from generate import make_engine,floor_cells,path_map,path_to,policy_inputs

def gear(seed):
 e=make_engine(seed);m=e.teams['hero'].mice[0];start=next(p for p in floor_cells(e) if p not in e._exit_set);m.x,m.y,m.in_spawn=start[0],start[1],False;prev=path_map(e,start); cells=sorted((p for p in prev if p!=start and p not in e._exit_set),key=lambda q:len(path_to(prev,q))); p,q=cells[3],cells[9];e.boots.add(p);e.belts.add(q);e._recompute_observations();f,cs,_=policy_inputs(e);opts=[(i,c) for i,c in enumerate(cs) if c.kind in ('boots','belt') and (c.x,c.y) in (p,q)];acts=[];rets=[]
 for i,c in opts:
  x=deepcopy(e);mm=x.teams['hero'].mice[0];route=path_to(path_map(x,(mm.x,mm.y)),(c.x,c.y));
  while route:
   chunk,route=route[:mm.speed],route[mm.speed:];x.step({'hero':{'mice':[{'id':mm.id,'path':[list(z) for z in chunk]}]}})
  acts.append(i);rets.append(float((mm.boots+mm.belt)*2 - len(path_to(prev,(c.x,c.y)))))
 return f,acts,rets,'gear_choice'

def delivery(seed):
 e=make_engine(seed);m=e.teams['hero'].mice[0];start=next(p for p in floor_cells(e) if p not in e._exit_set);m.x,m.y,m.in_spawn=start[0],start[1],False;prev=path_map(e,start);target=next(q for q in sorted(prev,key=lambda z:len(path_to(prev,z))) if q!=start and q not in e._exit_set);e.coins[target]=4;e._recompute_observations();f,cs,_=policy_inputs(e);ex=min(e._exit_set,key=lambda z:len(path_to(prev,z) or [999]));route=path_to(prev,ex);move=path_to(prev,target)[:m.speed];acts=[];rets=[]
 for path in ([],move):
  x=deepcopy(e);mm=x.teams['hero'].mice[0];x.step({'hero':{'mice':[{'id':mm.id,'path':[list(z) for z in path]}]}});r=float(mm.coins);tail=path_to(path_map(x,(mm.x,mm.y)),ex) or []
  while tail:
   ch,tail=tail[:mm.speed],tail[mm.speed:];x.step({'hero':{'mice':[{'id':mm.id,'path':[list(z) for z in ch]}]}})
  acts.append(42 if not path else next((i for i,c in enumerate(cs) if c.kind=='coin' and (c.x,c.y)==target),-1)); rets.append(float(x.teams['hero'].score+r))
 assert len(acts)==len(rets)==2 and len(set(acts))==2, (acts,rets)
 return f,acts,rets,'pickup_to_evac_branch'

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--n',type=int,default=300);ap.add_argument('--out',type=Path,default=Path(__file__).parent/'v5');a=ap.parse_args();rows=[]
 for s in range(90000,90000+a.n):
  for fn in (gear,delivery):
   try:
    out=fn(s)
    if out[1] and len(out[1])==len(out[2])==2 and len(set(out[1]))==2 and all(out[0]['action_mask'][i] for i in out[1]): rows.append((s,out))
   except (StopIteration,ValueError): pass
 keys=rows[0][1][0];B=len(rows);A=max(len(x[1][1]) for x in rows);batch={k:np.stack([x[1][0][k] for x in rows]) for k in keys};ba=np.full((B,A),-1,np.int64);br=np.zeros((B,A),np.float32);mask=np.zeros((B,A),bool)
 for i,(_,r) in enumerate(rows):ba[i,:len(r[1])]=r[1];br[i,:len(r[2])]=r[2];mask[i,:len(r[1])]=True
 seeds=np.array([x[0] for x in rows]);sc=np.array([x[1][3] for x in rows]);
 for n,sel in [('train',seeds%10<8),('val',seeds%10==8),('test',seeds%10==9)]:np.savez_compressed(a.out.with_name(a.out.name+'_'+n+'.npz'),**{k:v[sel] for k,v in batch.items()},branch_actions=ba[sel],branch_returns=br[sel],branch_mask=mask[sel],seed=seeds[sel],scenario=sc[sel]);print(n,int(sel.sum()))
if __name__=='__main__':main()
