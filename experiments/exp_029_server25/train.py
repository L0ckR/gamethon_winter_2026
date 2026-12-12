from pathlib import Path
from ml.train_bc_v2 import train_bc_v2

if __name__ == "__main__":
    train_bc_v2(solo=True, scale="server", team_count=25, seed_start=9400,
                num_episodes=20, workers=3, batch_size=256, lr=8e-5,
                output_dir=Path(__file__).resolve().parent)
