"""Paired-response GRPO groups with immediate and delayed returns."""
from __future__ import annotations
import argparse
from copy import deepcopy
from pathlib import Path
import numpy as np
from generate import make_engine, floor_cells, neighbors, policy_inputs
from ml.features import MAX_CANDS, MAX_ENEMIES
from sim.constants import DIR_VEC

def group(seed):
    e=make_engine(seed,("hero","foe"),1); pairs=[(p,n) for p in floor_cells(e) if p not in e._exit_set for n in neighbors(e,p) if n not in e._exit_set]; p,q=pairs[seed%len(pairs)]; a=e.teams['hero'].mice[0];t=e.teams['foe'].mice[0];a.x,a.y,a.in_spawn=p[0],p[1],False;t.x,t.y,t.in_spawn=q[0],q[1],False;d=DIR_VEC.index((q[0]-p[0],q[1]-p[1]));a.facing=d;t.facing=(d+2)%4; template=seed%4; a.hp=(15,30,60,25)[template]; a.cheese=1; t.hp=(10,30,60,20)[template]; t.cheese=1; t.armor=1 if template==1 else 0; e._recompute_observations();f,_,foes=policy_inputs(e);ei=next(i for i,x in enumerate(foes) if x['id']==t.id);acts=[MAX_CANDS+ei,40,42]; cmds=[{'id':a.id,'target':t.id,'path':[list(q)]},{'id':a.id,'heal':1},{'id':a.id}]; responses=[[{'id':t.id,'target':a.id,'path':[list(p)]}],[],[{'id':t.id,'heal':1}]]; imm=np.zeros((3,3),np.float32); late=np.zeros((3,3),np.float32)
    for r,fo in enumerate(responses):
        for j,c in enumerate(cmds):
            x=deepcopy(e); hp=x.teams['hero'].mice[0].hp; x.step({'hero':{'mice':[c]},'foe':{'mice':fo}}); aa=x.teams['hero'].mice[0]; imm[r,j]=5*aa.alive+3*(not x.teams['foe'].mice[0].alive)+(aa.hp-hp)/100
            total=imm[r,j]; cmd={'hero':{'mice':[{'id':aa.id}]},'foe':{'mice':[]}}
            for k in range(3): x.step(cmd); aa=x.teams['hero'].mice[0]; total += (0.9**(k+1))*(5*aa.alive+3*(not x.teams['foe'].mice[0].alive))
            late[r,j]=total
    if np.ptp(late,axis=1).max() == 0: return None
    return f,acts,imm,late,('low_hp_bait','armored_bait','high_hp_ambiguous','wounded_bait')[template]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--n',type=int,default=300);ap.add_argument('--out',type=Path,default=Path(__file__).parent/'branches_v4');args=ap.parse_args(); rows=[(s,group(s)) for s in range(80000,80000+args.n)];rows=[x for x in rows if x[1] is not None]; R,G=3,3; keys=rows[0][1][0]; batch={k:np.stack([r[1][0][k] for r in rows]) for k in keys}; ba=np.tile(np.array([r[1][1] for r in rows])[:,None,:],(1,R,1)); im=np.stack([r[1][2] for r in rows]); dl=np.stack([r[1][3] for r in rows]); mask=np.ones((len(rows),R,G),bool); seeds=np.array([r[0] for r in rows]);
    for name in ('train','val','test'):
        scenarios=np.array([r[1][4] for r in rows]); template=np.array([('low_hp_bait','armored_bait','high_hp_ambiguous','wounded_bait').index(x) for x in scenarios]); sel=(template==3) if name=='test' else (template==2) if name=='val' else (template<2); np.savez_compressed(args.out.with_name(args.out.name+'_'+name+'.npz'),**{k:v[sel] for k,v in batch.items()},branch_actions=ba[sel],branch_immediate=im[sel],branch_returns=dl[sel],branch_mask=mask[sel],seed=seeds[sel],response=np.array(['counterdash','wait','counterheal']),scenario=scenarios[sel])
    print({'groups':len(rows),'train':int((seeds%10>=2).sum()),'val':int((seeds%10==1).sum()),'test':int((seeds%10==0).sum())})
if __name__=='__main__':main()
