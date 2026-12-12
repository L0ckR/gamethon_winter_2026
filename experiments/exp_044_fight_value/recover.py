"""Recover precisely the historical missed forks; keep only public inputs for scoring."""

import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from experiments.exp_043_cuda_beam.evaluate import BASE
from experiments.exp_043_cuda_beam.replay import collect, main
from ml.joint_squad import load_joint, tensor_batch

OUT = Path(__file__).resolve().parent


def capture(obs, mem, plans, indices, idx, logits, utility, seed):
    attack = [any(m.get("target") for m in plans[i]["mice"]) for i in indices]
    positives = [utility[i] for i, a in zip(indices, attack) if a]
    negatives = [utility[i] for i, a in zip(indices, attack) if not a]
    if (
        positives
        and negatives
        and max(positives) > max(negatives) + 0.05
        and not attack[indices.index(idx)]
    ):
        path = OUT / "forks" / f"{seed}-{obs['turnNo']}.pkl"
        path.write_bytes(
            pickle.dumps(
                (
                    obs,
                    mem,
                    [plans[i] for i in indices],
                    logits[indices].detach().cpu().numpy(),
                    utility[indices],
                    indices,
                    idx,
                ),
                protocol=5,
            )
        )
        return path.name


@lru_cache(maxsize=1)
def released_model():
    policy, _ = load_joint(BASE / "current.pt", "cuda")
    return policy.eval()


def inspected(job):
    batch = collect(job, inspect_position=capture)
    for row in batch[0]:
        if not row.get("inspection"):
            continue
        path = OUT / "forks" / row["inspection"]
        case = pickle.loads(path.read_bytes())
        indices = case[-2]
        with torch.inference_mode():
            logits = (
                released_model()(*tensor_batch([row], "cuda"))[0, indices].cpu().numpy()
            )
        np.save(path.with_suffix(".npy"), logits)
    return batch


if __name__ == "__main__":
    (OUT / "forks").mkdir(exist_ok=True)
    main(inspected, OUT / "recovery.json")
