"""Run the local Hydra reconstruction on exactly the published contact observations."""
import json
from collections import Counter
from pathlib import Path
from agents.archetypes import create_agent

root=Path(__file__).resolve().parent
result={}
for rnd in (21,23):
    cap={"21":900,"23":832}[str(rnd)]
    rows={}
    for path in sorted((root.parent/"live_logs").glob(f"dats-escape-test-{rnd}_*.jsonl")):
        for line in path.open():
            if line.endswith("\n"):
                r=json.loads(line)
                if r.get("_type")=="turn" and r["obs"]["turnNo"]<=cap:
                    rows[r["obs"]["turnNo"]]=r
    g=create_agent("hydra_pack_pure")
    c=Counter()
    for t,r in sorted(rows.items()):
        obs=r["obs"]
        out=g.act(obs)
        visible={m["id"] for m in obs.get("enemy") or []}
        if visible:
            c["contact_turns"]+=1
            targets=[m["target"] for m in out["mice"] if m.get("target") in visible]
            c["dispatch_turns"]+=bool(targets)
            c["dispatched_mice"]+=len(targets)
            c["focus_turns"]+=len(targets)>len(set(targets))
        g.mem.last_cmd_paths={m["id"]:m["path"] for m in r["cmd"]["mice"] if m.get("path")}
    result[rnd]=c
(root/"hydra_replay.json").write_text(json.dumps(result,indent=2))
