import json
import sys
from pathlib import Path
from experiments.run_benchmark import run_single_match
from experiments.exp_053_ppo_muon.evaluate import RIVALS
root = Path(__file__).parent
for seed in map(int,sys.argv[1:]):
    for label, ck in [('u280',root.parent/'test-23/candidate.pt'),('kill_reward',root/'kill_reward.pt')]:
        out = root/f'{label}_{seed}.json'
        if out.exists(): continue
        config = dict(ckpt=str(ck),policy_focus_fire=True,policy_duel=True)
        result = run_single_match(('paired24','giga_v3',config,RIVALS,seed,900,'server_realistic',False),server_observations=True)
        out.write_text(json.dumps(result,indent=2))
