import json
from collections import defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parent

def measure():
    rounds = defaultdict(dict)
    for path in sorted((OUT.parent / "live_logs").glob("*.jsonl")):
        with path.open() as f:
            for line in f:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                obs = record.get("obs") or {}
                if record.get("_type") == "turn" and "turnNo" in obs and obs.get("mice"):
                    rounds[obs["roundId"]][obs["turnNo"]] = bool(obs.get("enemy"))
    rows = {r: dict(active=len(d), contact=sum(d.values())) for r,d in rounds.items()}
    active = sum(r["active"] for r in rows.values())
    contact = sum(r["contact"] for r in rows.values())
    return dict(active=active, contact=contact, rate=contact/active, rounds=rows)

if __name__ == "__main__":
    result = measure()
    (OUT / "contacts.json").write_text(json.dumps(result, indent=2))
    print(result)
