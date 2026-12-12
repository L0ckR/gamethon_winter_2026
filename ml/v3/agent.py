"""GigaSquadAgent: Live/Sim Inference Wrapper for GigaSquadTransformer (CUDA BF16 + Ball-6 Decoder)."""
from __future__ import annotations

import pathlib
from typing import Any, Dict, Optional

import torch

from agents.base import BaseAgent
from ml.v3.server_profile import decoder
from ml.v3.action_space import build_squad_context, decode_squad_actions, recall_logit_offset
from ml.v3.features import MouseHistoryTracker, extract_squad_features
from ml.v3.model import GigaSquadTransformer


class GigaSquadAgent(BaseAgent):
    name = "giga_v3"

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(params)
        cfg = params or {}
        ckpt_path = pathlib.Path(cfg["ckpt"])
        self.deterministic = bool(cfg.get("deterministic", True))
        self.temperature = float(cfg.get("temperature", 1.0))

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type != "cuda":
            raise RuntimeError("CUDA is required for GigaSquadAgent (CPU fallback disabled)")

        # Local experiment checkpoints contain trusted metadata that PyTorch
        # 2.6's restricted weights-only unpickler rejects on CUDA workers.
        ck = torch.load(str(ckpt_path), map_location=self.device, weights_only=False)
        self.model = GigaSquadTransformer(
            d_model=int(ck.get("d_model", 384)),
            nhead=int(ck.get("nhead", 8)),
            local_layers=int(ck.get("local_layers", 4)),
            squad_layers=int(ck.get("squad_layers", 4)),
            dropout=0.0,
        ).to(self.device)
        self.model.load_state_dict(ck["model"])
        self.model.eval()

        self.helper = decoder(cfg)
        self.mem = self.helper.mem
        self.hist = MouseHistoryTracker()
        self._round_id: Optional[str] = None

    def reset(self) -> None:
        self.helper.reset()
        self.hist.reset()
        self._round_id = None

    def act(self, obs: dict) -> dict:
        rid = obs.get("roundId")
        if rid and rid != self._round_id:
            self.hist.reset()
            self._round_id = rid

        self.hist.update(obs)
        ctx = build_squad_context(self.helper, obs, update_helper=True)
        if not ctx.mice:
            return {"roundId": obs.get("roundId", ""), "turnNo": int(obs.get("turnNo", 0)), "mice": []}

        feats = extract_squad_features(self.helper, ctx, self.hist)
        M = len(ctx.mice)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ego_t = torch.from_numpy(feats["ego"]).unsqueeze(0).to(self.device)
            mice_t = torch.from_numpy(feats["mice"]).unsqueeze(0).to(self.device)
            mm_t = torch.from_numpy(feats["mouse_mask"]).unsqueeze(0).to(self.device)
            en_t = torch.from_numpy(feats["enemies"]).unsqueeze(0).to(self.device)
            em_t = torch.from_numpy(feats["enemy_mask"]).unsqueeze(0).to(self.device)
            lt_t = torch.from_numpy(feats["loot"]).unsqueeze(0).to(self.device)
            lm_t = torch.from_numpy(feats["loot_mask"]).unsqueeze(0).to(self.device)
            am_t = torch.from_numpy(feats["action_mask"]).unsqueeze(0).to(self.device)

            logits, rec_logit, _ = self.model(ego_t, mice_t, mm_t, en_t, em_t, lt_t, lm_t, am_t)
            logits_m = logits[0, :M].float()
            if self.deterministic:
                macros = logits_m.argmax(dim=-1).cpu().tolist()
            else:
                dist = torch.distributions.Categorical(logits=logits_m / max(0.1, self.temperature))
                macros = dist.sample().cpu().tolist()
            do_rec = ctx.recall_legal and rec_logit[0].float().item() + recall_logit_offset(ctx) > 0

        return decode_squad_actions(self.helper, obs, ctx, macros, do_rec)
