import json
from collections import Counter
from pathlib import Path

from ml.v3 import agent
from ml.v3.action_space import M_DASH0, M_FLANK0

rows = {}
for p in sorted(Path("experiments/live_logs").glob("dats-escape-test-21*")):
    for line in p.open():
        row = json.loads(line)
        if row.get("_type") == "turn":
            rows[row["obs"]["turnNo"]] = row
checkpoint = "experiments/round_reviews/test-21/v4_best.pt"
decoder = agent.decode_squad_actions
report = {}
for adaptive in (False, True):
    g = agent.GigaSquadAgent({"ckpt": checkpoint, "adaptive_tactics": adaptive})
    c = Counter()

    def traced(h, o, ctx, macros, rec, c=c):
        cmd = decoder(h, o, ctx, macros, rec)
        if o["turnNo"] >= 228:
            c["contact_turns"] += bool(o.get("enemy"))
            c["legal_dash_turns"] += any(ctx.dash_opts)
            c["selected_dash_turns"] += any(M_DASH0 <= a < M_FLANK0 for a in macros)
            c["sent_dash_turns"] += any(m.get("target") for m in cmd["mice"])
            c["legal_lethal_turns"] += any(
                dmg >= ctx.enemies[k].get("hp", 100)
                and not ctx.enemies[k].get("equipment", {}).get("armor")
                for opts in ctx.dash_opts
                for k, (_, _, dmg) in opts.items()
            )
        return cmd

    agent.decode_squad_actions = traced
    for t, row in sorted(rows.items()):
        g.act(row["obs"])
        g.mem.last_cmd_paths = {
            m["id"]: m["path"] for m in row["cmd"].get("mice", []) if m.get("path")
        }
    report[str(adaptive)] = dict(c)
Path("experiments/round_reviews/test-22/fights.json").write_text(
    json.dumps(report, indent=2)
)
print(report)
