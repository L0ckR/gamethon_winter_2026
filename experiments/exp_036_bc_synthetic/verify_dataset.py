"""Independent structural and outcome checks for generated NPZ/JSONL splits."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np

EXPECTED = {"ego": (11, 21, 21), "global": (10,), "allies": (10, 18),
            "ally_mask": (10,), "enemies": (12, 16), "enemy_mask": (12,),
            "cands": (24, 18), "cand_mask": (24,), "action_mask": (43,)}

def check(prefix: Path):
    all_seeds = set(); result = {}
    for split in ("train", "val", "test"):
        z = np.load(prefix.parent / f"{prefix.name}_{split}.npz")
        n = len(z["action"])
        assert all(z[k].shape[1:] == shape for k, shape in EXPECTED.items())
        assert z["action_mask"][np.arange(n), z["action"]].all()
        bad = z["bad_action"]
        legal_bad = (bad < 0) | z["action_mask"][np.arange(n), np.maximum(bad, 0)]
        assert legal_bad.all()
        seeds = set(map(int, z["seed"]))
        assert not all_seeds.intersection(seeds), f"seed leakage in {split}"
        all_seeds |= seeds
        meta = [json.loads(x) for x in (prefix.parent / f"{prefix.name}_{split}.jsonl").read_text().splitlines()]
        assert len(meta) == n and all(int(m["seed"]) in seeds for m in meta)
        for m in meta:
            if m["kind"] == "combat":
                o = m["outcome"]
                if m["label"] == "safe_attack":
                    assert o["attack_survived"] and o["attack_kill"] and o["expert_survived"]
                elif m["label"] == "bad_attack":
                    assert o["attack_survived"] and not o["attack_kill"]
                elif m["label"] == "dangerous_attack":
                    assert not o["attack_survived"] and o["expert_survived"]
            else:
                if m["label"] == "pickup_to_evac":
                    assert m["outcome"]["delivered"] and m["outcome"]["delivered_coins"] == 4
                elif m["label"].startswith("pickup_"):
                    assert m["outcome"].get("acquired")
                else:
                    if m["label"] == "guarded_loot_detour":
                        assert m["outcome"]["chosen_item"] == "belt"
                    else:
                        item = m["outcome"]["chosen_item"]
                        assert m["outcome"]["equipment_after"].get(item, 0) > 0
        result[split] = {"rows": n, "seeds": len(seeds),
                         "labels": {str(k): int(v) for k, v in zip(*np.unique(z["scenario"], return_counts=True))},
                         "bad_action_legal": int((bad >= 0).sum())}
    return result

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--prefix", type=Path, default=Path(__file__).parent / "full"); args = ap.parse_args()
    print(json.dumps(check(args.prefix), sort_keys=True))
