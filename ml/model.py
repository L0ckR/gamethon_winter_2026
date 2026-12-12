"""Entity-Centric + Ego-Grid Transformer Actor-Critic (BC warm-start -> PPO Self-Play League on RTX 4080)."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.features import (
    ALLY_DIM,
    CAND_DIM,
    ENEMY_DIM,
    GLOBAL_DIM,
    GRID_CHANNELS,
    MAX_ALLIES,
    MAX_CANDS,
    MAX_ENEMIES,
    NUM_ACTIONS,
)


class DatsTransformerPolicy(nn.Module):
    """Inspired by Orbit Wars 1st Place & PTCG BC->PPO:
    - Compact CNN encodes 21x21 local egocentric grid into a spatial token
    - Projected continuous entity tokens (Allies, Enemies, Macro-Candidates, Global Summary)
    - Pre-Norm Transformer Encoder captures full multi-mouse squad coordination & combat
    - Pointer-style cross-attention logits for Candidates & Enemies + discrete defense/heal/recall + Value head
    """

    def __init__(self, d_model: int = 192, nhead: int = 6, num_layers: int = 4, dropout: float = 0.05):
        super().__init__()
        self.d_model = d_model

        # Ego-grid CNN encoder (21x21 -> 5x5 -> global pool -> d_model)
        self.grid_conv = nn.Sequential(
            nn.Conv2d(GRID_CHANNELS, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(96, d_model),
            nn.LayerNorm(d_model),
        )

        # Entity token projections + learned type embeddings
        self.global_proj = nn.Sequential(nn.Linear(GLOBAL_DIM, d_model), nn.LayerNorm(d_model))
        self.ally_proj = nn.Sequential(nn.Linear(ALLY_DIM, d_model), nn.LayerNorm(d_model))
        self.enemy_proj = nn.Sequential(nn.Linear(ENEMY_DIM, d_model), nn.LayerNorm(d_model))
        self.cand_proj = nn.Sequential(nn.Linear(CAND_DIM, d_model), nn.LayerNorm(d_model))

        self.type_emb = nn.Embedding(5, d_model)  # 0=global, 1=ego, 2=ally, 3=enemy, 4=cand

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.final_norm = nn.LayerNorm(d_model)

        # Pointer heads (actor query attends to candidate tokens and enemy tokens)
        self.actor_query = nn.Linear(d_model * 2, d_model)
        self.cand_key = nn.Linear(d_model, d_model)
        self.enemy_key = nn.Linear(d_model, d_model)
        self.extra_head = nn.Linear(d_model * 2, 7)  # 4 turns + 2 heals + 1 wait/evade

        # Squad recall logit & Value head
        self.recall_head = nn.Linear(d_model, 1)
        self.value_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(
        self,
        ego: torch.Tensor,         # [B, 11, 21, 21]
        glob: torch.Tensor,        # [B, 10]
        allies: torch.Tensor,      # [B, 10, 18]
        ally_mask: torch.Tensor,   # [B, 10] bool (True=valid)
        enemies: torch.Tensor,     # [B, 12, 16]
        enemy_mask: torch.Tensor,  # [B, 12] bool
        cands: torch.Tensor,       # [B, 24, 18]
        cand_mask: torch.Tensor,   # [B, 24] bool
        action_mask: torch.Tensor, # [B, 43] bool
        return_context: bool = False,
    ):
        B = ego.shape[0]
        dev = ego.device

        t_glob = self.global_proj(glob).unsqueeze(1) + self.type_emb(torch.zeros(1, dtype=torch.long, device=dev))
        t_ego = self.grid_conv(ego).unsqueeze(1) + self.type_emb(torch.ones(1, dtype=torch.long, device=dev))
        t_ally = self.ally_proj(allies) + self.type_emb(torch.full((1,), 2, dtype=torch.long, device=dev))
        t_enemy = self.enemy_proj(enemies) + self.type_emb(torch.full((1,), 3, dtype=torch.long, device=dev))
        t_cand = self.cand_proj(cands) + self.type_emb(torch.full((1,), 4, dtype=torch.long, device=dev))

        tokens = torch.cat([t_glob, t_ego, t_ally, t_enemy, t_cand], dim=1)  # [B, 48, D]

        # key_padding_mask: True = IGNORE
        ones_b = torch.ones((B, 2), dtype=torch.bool, device=dev)
        valid_mask = torch.cat([ones_b, ally_mask, enemy_mask, cand_mask], dim=1)
        pad_mask = ~valid_mask

        h = self.final_norm(self.transformer(tokens, src_key_padding_mask=pad_mask))

        h_glob = h[:, 0]
        h_ego = h[:, 1]
        h_enemy = h[:, 2 + MAX_ALLIES : 2 + MAX_ALLIES + MAX_ENEMIES]
        h_cand = h[:, 2 + MAX_ALLIES + MAX_ENEMIES :]

        ctx = torch.cat([h_glob, h_ego], dim=-1)  # [B, 2*D]
        q = self.actor_query(ctx).unsqueeze(1)    # [B, 1, D]
        scale = self.d_model ** -0.5

        cand_logits = torch.bmm(q, self.cand_key(h_cand).transpose(1, 2)).squeeze(1) * scale   # [B, 24]
        enemy_logits = torch.bmm(q, self.enemy_key(h_enemy).transpose(1, 2)).squeeze(1) * scale # [B, 12]
        extra_logits = self.extra_head(ctx)                                                     # [B, 7]

        logits = torch.cat([cand_logits, enemy_logits, extra_logits], dim=-1)  # [B, 43]
        logits = logits.masked_fill(~action_mask, -1e9)

        recall_logit = self.recall_head(h_glob).squeeze(-1)
        value = self.value_head(ctx).squeeze(-1)
        if return_context:
            return logits, ctx
        return logits, recall_logit, value
