"""Fit masked BC on synthetic demonstrations with a disjoint validation set."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ml.muon import MatrixMuon
from ml.model import DatsTransformerPolicy
from ml.train_ppo_cuda import _load_imitation_examples


def read_model(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    metadata = {k: checkpoint[k] for k in ("d_model", "nhead", "num_layers")}
    model = DatsTransformerPolicy(**metadata).to(device)
    model.load_state_dict(checkpoint["model"])
    return model, metadata


def scenario_groups(path):
    with np.load(path, allow_pickle=False) as data:
        names = data["scenario"]
        return {name: np.flatnonzero(names == name) for name in sorted(set(names))}


@torch.no_grad()
def by_scenario(model, features, actions, groups, negative=None):
    model.eval()
    log_probs = torch.cat([
        F.log_softmax(model(*(f[start:start + 128] for f in features))[0].float(), dim=-1)
        for start in range(0, len(actions), 128)
    ])
    pred = log_probs.argmax(dim=-1)
    results = {}
    for name, ids in groups.items():
        ids = torch.as_tensor(ids, device=actions.device)
        entry = {
            "rows": len(ids),
            "ce": float(-log_probs[ids, actions[ids]].mean()),
            "accuracy": float((pred[ids] == actions[ids]).float().mean()),
        }
        if negative is not None:
            pairs = ids[negative[ids] >= 0]
            if len(pairs):
                entry.update(counterfactual_rows=len(pairs),
                             bad_action_chosen=float((pred[pairs] == negative[pairs]).float().mean()),
                             expert_beats_bad=float((log_probs[pairs, actions[pairs]] >
                                                     log_probs[pairs, negative[pairs]]).float().mean()))
        results[name] = entry
    return results


def assess(checkpoint, data):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = read_model(checkpoint, device)
    x, y = _load_imitation_examples(data, device)
    with np.load(data, allow_pickle=False) as ds:
        bad = torch.as_tensor(ds["bad_action"], device=device) if "bad_action" in ds else None
    return by_scenario(model, x, y, scenario_groups(data), bad)


def fit(parent, train, val, output, epochs=8):
    torch.manual_seed(3700)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, metadata = read_model(parent, device)
    x, y = _load_imitation_examples(train, device)
    vx, vy = _load_imitation_examples(val, device)
    vg = scenario_groups(val)
    optimizer = MatrixMuon(model.parameters(), lr=1e-5)
    groups = list(scenario_groups(train).values())
    weights = np.zeros(len(y))
    for ids in groups:
        weights[ids] = 1 / len(ids)
    weights = torch.as_tensor(weights, device=device)
    best = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.multinomial(weights, len(y), replacement=True)
        for idx in order.split(128):
            logits = model(*(f[idx] for f in x))[0]
            loss = F.cross_entropy(logits.float(), y[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
        results = by_scenario(model, vx, vy, vg)
        mean_loss = sum(row["ce"] for row in results.values()) / len(results)
        print(f"BC epoch={epoch} balanced_val_ce={mean_loss:.4f}", flush=True)
        if mean_loss < best:
            best = mean_loss
            tmp = Path(output).with_suffix(".tmp")
            torch.save(dict(metadata, model=model.state_dict(), epoch=epoch, val_loss=best), tmp)
            tmp.replace(output)
