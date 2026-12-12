import json
from pathlib import Path
from experiments.run_benchmark import run_single_match
from experiments.exp_053_ppo_muon.evaluate import RIVALS

out = Path(__file__).parent
for seed in range(54201,54205):
    for name,file in [('control',out.parent/'test-21/v4_best.pt'),('candidate',out/'candidate.pt')]:
        path = out/f'{name}_{seed}.json'
        if path.exists():
            continue
        data = run_single_match(('paired23','giga_v3',{'ckpt':str(file)},RIVALS,seed,900,'server_realistic',False),server_observations=True)
        path.write_text(json.dumps(data,indent=2))
