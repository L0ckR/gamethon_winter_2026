import sys
import json
from pathlib import Path
from experiments.run_benchmark import run_single_match
from experiments.exp_053_ppo_muon.evaluate import RIVALS

root = Path(__file__).resolve().parent
seed = int(sys.argv[1])
for mode in ([2] if "duel" in sys.argv else [0, 1]):
    cfg = {"ckpt": str(root.parent/"round_reviews/test-23/candidate.pt"), "policy_focus_fire": bool(mode), "policy_duel": mode == 2}
    row = run_single_match(("fight055","giga_v3",cfg,RIVALS,seed,900,"server_realistic",False),
                           server_observations=True)
    (root/f"{seed}_{mode}.json").write_text(json.dumps(row,indent=2))
