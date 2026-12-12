"""Three online CUDA updates with public map geometry and a first-return penalty."""
from pathlib import Path
from experiments.exp_041_online_cmpo.train import main

OUT = Path(__file__).resolve().parent
if __name__ == "__main__":
    main(out=OUT, base=OUT/"parent.pt", first_return_cost=0.5, seed_base=420000, updates=3, rival_copies=2)
