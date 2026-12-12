from pathlib import Path
from ml.train_ppo_cuda import CKPT_DIR, train_ppo_cuda

if __name__ == "__main__":
    train_ppo_cuda(policy_ckpt=CKPT_DIR / "ppo_cuda_best.pt",
                   output_ckpt=Path(__file__).with_name("best.pt"),
                   lr=1.5e-5, init_kl_beta=0.25, target_kl=0.015,
                   critic_warmup_updates=0)
