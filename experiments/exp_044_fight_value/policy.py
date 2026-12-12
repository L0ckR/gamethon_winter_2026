import json
from pathlib import Path

import numpy as np
import torch

from .features import context, focus_enemy, vector


class FightModel:
    def __init__(self, path):
        self.model = json.loads(Path(path).read_text())
        self.response = self.model["response"]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.center, self.scale, self.weight, self.bias = [
            torch.tensor(self.model["heads"][name], device=self.device)
            for name in ("center", "scale", "weight", "bias")
        ]

    @torch.inference_mode()
    def predict(self, obs, mem, plans):
        x = torch.tensor(
            [vector(obs, mem, p) for p in plans], dtype=torch.float32, device=self.device
        )
        probs = torch.sigmoid(
            ((x - self.center) / self.scale).clamp(-5, 5) @ self.weight.T + self.bias
        )
        carriers = [
            (m.get("pocket") or {}).get("coins", 0)
            for m in obs["mice"]
            if (m.get("pocket") or {}).get("coins", 0)
        ]
        if not carriers:
            probs[:, 2] = 0
        probs = probs.cpu().numpy()
        payoff = probs @ np.array(
            [7.0, -12.0, 15.0 * sum(carriers) / max(1, len(carriers))], dtype=np.float32
        )
        weights = []
        for plan in plans:
            enemy = focus_enemy(obs, plan)
            key = context(obs, plan, enemy) if enemy else ""
            weights.append(self.response["weights"].get(key, self.response["base"]))
        return payoff - payoff.mean(), np.array(weights, np.float32), probs
