from ml.train_bc_v2 import train_bc_v2
if __name__ == "__main__":
    train_bc_v2(solo=True,scale="large",team_count=5,seed_start=8100,num_episodes=20,workers=4,batch_size=256,lr=8e-5)
