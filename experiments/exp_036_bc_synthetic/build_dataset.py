"""Build disjoint, auditable train/validation/test synthetic BC splits."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from generate import generate, write_npz


def split_for_seed(seed: int) -> str:
    # Keep all counterfactuals from one maze seed together.
    bucket = seed % 10
    return "test" if bucket == 0 else "val" if bucket == 1 else "train"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--seed-start", type=int, default=50000)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent)
    ap.add_argument("--prefix", default="full")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    samples = generate(args.n, args.seed_start)
    groups = {k: [] for k in ("train", "val", "test")}
    for sample in samples:
        groups[split_for_seed(int(sample[0]["seed"]))].append(sample)
    report = {"requested_seeds": args.n, "seed_start": args.seed_start,
              "splits": {}, "duplicate_row_hashes": 0, "feature_duplicate_removals": {}}
    hashes = Counter()
    # Exact feature duplicates are removed by priority test > val > train.
    seen_features = set()
    for name in ("test", "val", "train"):
        rows = groups[name]
        before = len(rows); kept = []
        for sample in rows:
            feats = sample[1]
            key = b"".join(feats[k].tobytes() for k in sorted(feats))
            if key in seen_features: continue
            seen_features.add(key); kept.append(sample)
        groups[name] = rows = kept
        report["feature_duplicate_removals"][name] = before - len(rows)
    for name, rows in groups.items():
        rows.sort(key=lambda s: (int(s[0]["seed"]), s[0]["label"]))
        if not rows:
            report["splits"][name] = {"rows": 0, "seeds": 0, "labels": {}}
            continue
        write_npz(rows, args.out / f"{args.prefix}_{name}.npz")
        metadata = []
        for row, _, action in rows:
            slim = {"seed": row["seed"], "kind": row["kind"], "label": row["label"],
                    "action": int(action), "expert": row.get("expert", row.get("chosen")),
                    "start": row.get("start"), "target": row.get("target")}
            if row["kind"] == "combat":
                slim["outcome"] = {"attack_survived": row["attack_survived"],
                                    "expert_survived": row["expert_survived"],
                                    "attack_kill": row["attack_kill"]}
            elif row["kind"] == "pickup":
                if "chosen" in row:
                    chosen_item = row["chosen"]["item"] if isinstance(row["chosen"], dict) else row["chosen"]
                    slim["outcome"] = {"chosen_item": chosen_item, "equipment_after": row.get("equipment_after", {})}
                else:
                    slim["outcome"] = {"resource": row["resource"], "acquired": row["acquired"], "pocket": row["pocket"]}
            else:
                slim["outcome"] = {"delivered": row["delivered"], "delivered_coins": row["delivered_coins"], "score": row["score"]}
            encoded = json.dumps(slim, sort_keys=True, separators=(",", ":"))
            hashes[hashlib.sha256(encoded.encode()).hexdigest()] += 1
            metadata.append(slim)
        (args.out / f"{args.prefix}_{name}.jsonl").write_text("\n".join(json.dumps(x, sort_keys=True) for x in metadata) + "\n")
        report["splits"][name] = {"rows": len(rows), "seeds": len({r[0]["seed"] for r in rows}),
                                  "labels": dict(Counter(r[0]["label"] for r in rows)),
                                  "action_min": min((int(r[2]) for r in rows), default=-1),
                                  "action_max": max((int(r[2]) for r in rows), default=-1)}
    report["duplicate_row_hashes"] = sum(v - 1 for v in hashes.values() if v > 1)
    report["unique_seeds"] = len({r[0]["seed"] for r in samples})
    (args.out / "coverage_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
