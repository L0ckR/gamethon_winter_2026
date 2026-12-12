"""Reconstruct the six exp_042 collection batches and record choices on scored alternatives."""

import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from ml.muon import MatrixMuon
from experiments.exp_041_online_cmpo.train import (
    cmpo_gradient,
    collect,
    load_joint,
    save,
    target_distribution,
    tensor_batch,
)
from experiments.exp_043_cuda_beam.evaluate import BASE, OUT
from experiments.exp_043_cuda_beam.selector import Position


def inspect(obs, mem, plans, indices, idx, logits, utility, seed):
    candidates = [plans[i] for i in indices]
    prior = logits[indices].detach().cpu().numpy()
    position = Position(obs, mem, candidates, prior)
    choice = int(position.scores(32).argmax())
    return {
        "seed": seed,
        "turn": obs["turnNo"],
        "indices": indices,
        "baseline": idx,
        "beam": indices[choice],
        "utility": utility[indices].tolist(),
        "attack": [any(m.get("target") for m in plan["mice"]) for plan in candidates],
    }


def inspected(job):
    return collect(job, inspect_position=inspect)


def main(worker=inspected, destination=OUT / "reconstructed.json"):
    rate = json.loads((BASE.parent / "exp_041_online_cmpo/contacts.json").read_text())[
        "rate"
    ]
    log = [
        json.loads(line) for line in (BASE / "progress.jsonl").read_text().splitlines()
    ]
    torch.set_float32_matmul_precision("high")
    with (
        tempfile.TemporaryDirectory() as tmp,
        ProcessPoolExecutor(2, mp_context=get_context("spawn")) as workers,
    ):
        path = BASE / "parent.pt"
        records = []
        for entry in log:
            it = entry["iteration"]
            model, meta = load_joint(path, "cuda")
            model.eval()
            opt = MatrixMuon(
                (p for p in model.parameters() if p.requires_grad),
                lr=0.00015,
                fused=True,
            )
            if it > 1:
                opt.load_state_dict(
                    torch.load(path, weights_only=True, map_location="cpu")["optimizer"]
                )
            jobs = [
                (path, s, rate, entry["radius_scale"], 0.5, 2 if it > 3 else 1)
                for s in entry["seeds"]
            ]
            rows = [r for chunk, _, _ in workers.map(worker, jobs) for r in chunk]
            data = tensor_batch(rows, "cuda")
            u = torch.as_tensor(np.stack([r["utility"] for r in rows]), device="cuda")
            with torch.no_grad():
                encoded = model.encode(data[0], data[-2])
                target = target_distribution(
                    model.score_encoded(*encoded, *data[1:]), u, data[-1]
                ).contiguous()
            logits = model.score_encoded(*encoded, *data[1:])
            loss, grad = cmpo_gradient(logits.detach(), target)
            opt.zero_grad(set_to_none=True)
            logits.backward(grad)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            meta["optimizer"] = opt.state_dict()
            path = Path(tmp) / "iteration.pt"
            save(path, model, meta)
            if it == 1:
                path = BASE / "iteration_001.pt"
            records.append(
                {
                    "iteration": it,
                    "loss": loss.item(),
                    "historical_loss": entry["loss"],
                    "historical_misses": entry["missed_better_attack"],
                    "positions": [r["inspection"] for r in rows],
                }
            )
            destination.write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
