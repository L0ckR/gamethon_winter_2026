"""Audit the live exp_040 attack mask using only logged observations and commands."""
from collections import Counter
import json
from experiments.exp_041_online_cmpo.contacts import OUT
from ml.features import MAX_ENEMIES
from agents.archetypes import create_agent
from current_active_version.live_runner import restore_round_memory
from sim.constants import dash_target_reach

def audit():
    turns = {}
    for path in sorted((OUT.parent/"live_logs").glob("*_exp_040_joint_cmpo_*.jsonl")):
        for line in path.open():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            obs = record.get("obs") or {}
            if record.get("_type") == "turn" and "turnNo" in obs:
                turns[obs["roundId"],obs["turnNo"]] = (obs,record.get("cmd") or {},path)
    counts = Counter()
    policy = create_agent("joint_cmpo_bc", {"ckpt": str(OUT.parent/"exp_040_joint_cmpo"/"best.pt")})
    candidate = create_agent("joint_cmpo_bc", {"ckpt": str(OUT/"iteration_003.pt"), "cover_attack":True})
    candidate.audit = Counter()
    policy.audit = Counter()
    previous_file = None
    for _,(obs,cmd,path) in sorted(turns.items()):
        if path != previous_file:
            for agent in (policy,candidate):
                restore_round_memory(agent,path.name.split("_exp_")[0],obs["roundId"],obs["turnNo"]-1,path)
            previous_file = path
        replay = policy.act(obs)
        candidate.act(obs)
        for agent in (policy,candidate):
            agent.mem.last_cmd_paths = {m["id"]:m["path"] for m in cmd.get("mice",[]) if m.get("path")}
        if not obs.get("mice"):
            continue
        recorded = sorted((m["id"],m["target"]) for m in cmd.get("mice",[]) if m.get("target"))
        predicted = sorted((m["id"],m["target"]) for m in replay["mice"] if m.get("target"))
        counts["matched_attack_decision"] += recorded == predicted
        counts["active"] += 1
        enemies = obs.get("enemy") or []
        if not enemies:
            continue
        counts["contact"] += 1
        pairs = [(m,e) for m in obs["mice"] for e in enemies[:MAX_ENEMIES]
                 if m["id"] in (e.get("seenBy") or []) and not e.get("immunityTurns")]
        counts["seen_vulnerable"] += bool(pairs)
        ready = [(m,e) for m,e in pairs if not m.get("dashCooldown")]
        counts["cooldown_ready"] += bool(ready)
        in_range = any(sum(abs(a-b) for a,b in zip(m["position"],e["position"]))<= dash_target_reach(m) for m,e in ready)
        counts["masked_attack"] += in_range
        counts["submitted"] += any(m.get("target") for m in cmd.get("mice",[]))
    return {**counts, "replayed_funnel":dict(policy.audit), "candidate_003_same_states":dict(candidate.audit)}

if __name__ == "__main__":
    result = audit()
    (OUT/"server_attack_counts.json").write_text(json.dumps(result,indent=2))
    print(result)
