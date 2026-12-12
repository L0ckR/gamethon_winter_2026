import json
from pathlib import Path
from statistics import mean

out = Path(__file__).parent
report = {}
for mode, label in enumerate(("base", "finish", "finish_and_duel")):
    rows = [json.loads((out/f"{seed}_{mode}.json").read_text()) for seed in range(55101,55105)]
    report[label] = {k:sum(r[k] for r in rows) for k in ("kills","losses","attacks","winning_attacks","collisions","delivered_coins")}
    report[label].update(mean_score=mean(r["score"] for r in rows), mean_rank=mean(r["rank"] for r in rows))
(out/"comparison.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
