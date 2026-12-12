# exp_036 synthetic BC data

`generate.py` creates deterministic engine-backed counterfactuals. Each maze
seed emits safe attack, invalid/bad attack, dangerous counter-dash, and a
reachable equipment-pickup episode. Pickup utility uses
`V*P/(D + ceil(D/speed) + pickup_delay + eps)`.

The full build is in `full_train.npz`, `full_val.npz`, and `full_test.npz`.
All counterfactual rows from one seed stay in one split. NPZ tensors retain the
model contract (`ego`, `global`, `allies`, `ally_mask`, `enemies`,
`enemy_mask`, `cands`, `cand_mask`, `action_mask`, `action`) and add `seed`,
`scenario`, `group`, and `bad_action`. JSONL files contain corroborating
outcomes for independent checks.

Rebuild and verify:

```bash
PYTHONPATH=. .venv/bin/python experiments/exp_036_bc_synthetic/build_dataset.py \
  --n 1200 --seed-start 52000 --prefix full
PYTHONPATH=. .venv/bin/python experiments/exp_036_bc_synthetic/verify_dataset.py \
  --prefix experiments/exp_036_bc_synthetic/full
```
