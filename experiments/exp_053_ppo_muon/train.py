"""Small isolated optimizer comparison from the same complete PPO snapshot."""

import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch

from ml.v3 import train_rl_async as rl

OUT = Path(__file__).resolve().parent
SEEDS = (53101, 53102, 53103, 53104)


def main(arm):
    path = OUT / arm
    path.mkdir(exist_ok=True)
    latest = path / "latest.pt"
    learner = path / "latest_learner.pt"
    if learner.exists():
        raise FileExistsError(f"Existing experiment: {learner}")
    os.link(OUT / "start.pt", learner)
    os.link(OUT / "opponent.pt", path / "best.pt")
    rl.STATE_DIR = path
    torch.manual_seed(5310)
    np.random.seed(5310)
    random.seed(5310)
    rl.run_async_rl(
        bc_ckpt=rl.CKPT_DIR / "giga_bc_v4.pt",
        best_ckpt=path / "best.pt",
        latest_ckpt=latest,
        run_name="exp_052_giga_rl_v4",
        num_workers=1,
        ep_turns=260,
        ring_cap=1024,
        min_ppo_frames=380,
        batch_size=64,
        max_aux_steps=0,
        use_muon=arm == "muon",
        update_limit=5,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=("adamw", "muon"))
    main(p.parse_args().arm)
