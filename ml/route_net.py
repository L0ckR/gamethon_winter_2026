import numpy as np
import torch
from torch import nn


def network():
    return nn.Sequential(nn.Linear(24,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))


def load_policy(path):
    model = network()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    @torch.inference_mode()
    def predict(features):
        return model(torch.from_numpy(features)).squeeze(-1).numpy()
    return predict
