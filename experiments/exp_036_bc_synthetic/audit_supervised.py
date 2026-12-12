"""Audit supervised NPZ splits for legality, feature leakage, and bad IDs."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np

FEATURES=("ego","global","allies","ally_mask","enemies","enemy_mask","cands","cand_mask","action_mask")
def audit(prefix):
 seen=set(); out={}
 for split in ("test","val","train"):
  p=prefix.parent/f"{prefix.name}_{split}.npz"
  z=np.load(p,allow_pickle=False); arrays={k:z[k] for k in z.files}; n=len(arrays['action']); a=arrays['action']; mask=arrays['action_mask']
  assert np.all((a>=0)&(a<mask.shape[1])) and np.all(mask[np.arange(n),a])
  bad=arrays['bad_action']; bad_legal=(bad<0)|((bad>=0)&(bad<mask.shape[1])&mask[np.arange(n),np.maximum(bad,0)]); assert bad_legal.all()
  keys=set()
  for i in range(n):
   h=hashlib.blake2b(digest_size=16)
   for k in FEATURES:h.update(arrays[k][i].tobytes())
   keys.add(h.digest())
  out[split]={"rows":n,"seeds":len(set(map(int,arrays['seed']))),"labels":dict(zip(*np.unique(arrays['scenario'],return_counts=True))),"input_duplicates_with_prior_split":len(keys&seen),"bad_action_negative":int((bad<0).sum())}
  seen|=keys
 return out
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('prefix',type=Path);args=ap.parse_args();print(json.dumps(audit(args.prefix),indent=2,default=lambda x:int(x)))
