from pathlib import Path

from ml.train_bc_v2 import train_bc_v2


if __name__ == "__main__":
    output = Path(__file__).resolve().parent
    train_bc_v2(
        solo=True, scale="large", team_count=25, seed_start=35000,
        num_episodes=8, workers=4, batch_size=256, lr=4e-5,
        max_epochs=12, early_stop_patience=4, output_dir=output,
        combat=True, warm_start=output.parent / "exp_034_bc_live_loot/best.pt",
    )
