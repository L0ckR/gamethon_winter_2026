"""Replay observed contacts with u280; count legal, chosen and emitted dashes."""
import json
import sys
from pathlib import Path
from collections import Counter
from ml.v3 import agent
from ml.v3.action_space import M_DASH0, M_FLANK0, M_HEAL_EVADE

root=Path(__file__).resolve().parent
original=agent.decode_squad_actions
report=json.loads((root/"audit.json").read_text()) if "duel" in sys.argv else {}
for rnd in (21,23):
    rows={}
    for path in sorted((root.parent/"live_logs").glob(f"dats-escape-test-{rnd}_*.jsonl")):
        for line in path.open():
            if not line.endswith("\n"):
                continue
            row=json.loads(line)
            if row.get("_type")=="turn":
                rows[row["obs"]["turnNo"]]=row
    for mode in ([2] if "duel" in sys.argv else [0,1]):
        counts=Counter()
        def trace(helper,obs,ctx,macros,rec):
            out=original(helper,obs,ctx,macros,rec)
            enemy={e["id"] for e in obs.get("enemy") or []}
            counts["observed_turns"]+=1
            if enemy:
                counts["contact"]+=1
                counts["legal_dash"]+=any(ctx.enemies[k]["id"] in enemy for opts in ctx.dash_opts for k in opts)
                counts["chosen_dash"]+=any(M_DASH0<=a<M_FLANK0 for a in macros)
                counts["chosen_fight"]+=any(M_DASH0<=a<M_HEAL_EVADE for a in macros)
                targets=[m["target"] for m in out["mice"] if m.get("target") in enemy]
                counts["dispatch_turns"]+=bool(targets)
                counts["dispatched_mice"]+=len(targets)
                counts["focus_turns"]+=len(set(targets))<len(targets)
            return out
        agent.decode_squad_actions=trace
        g=agent.GigaSquadAgent({"ckpt":str(root.parent/"round_reviews/test-23/candidate.pt"),"policy_focus_fire":bool(mode),"policy_duel":mode==2})
        for _,r in sorted(rows.items()):
            g.act(r["obs"])
            g.mem.last_cmd_paths={m["id"]:m["path"] for m in r["cmd"]["mice"] if m.get("path")}
        report[f"test{rnd}_{mode}"]=counts
        (root/"audit.json").write_text(json.dumps(report,indent=2))
