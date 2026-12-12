"""15M Joint Squad Transformer (ResNet Ego-Grid + Local Entity Transformer + Cross-Mouse Squad Transformer)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.v3.action_space import MAX_ENEMIES, MAX_LOOT, MAX_MICE, NUM_MACROS
from ml.v3.features import EGO_C, ENEMY_DIM, LOOT_DIM, MOUSE_DIM


class _ResBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.GroupNorm(8, out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.GroupNorm(8, out_c)
        self.skip = (
            nn.Sequential(nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False), nn.GroupNorm(8, out_c))
            if (stride != 1 or in_c != out_c)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.gelu(h + self.skip(x))


class GigaSquadTransformer(nn.Module):
    """Hierarchical Joint Squad Actor-Critic (~15M parameters):
    Stage 1 (Local Entity Transformer, 4L, d=384): per-mouse attention over [mouse, ego, 6 enemies, 8 loot].
    Stage 2 (Cross-Mouse Squad Transformer, 4L, d=384): joint coordination across all 1..10 mice + squad summary.
    Heads:
      - Macro actions [B, M, 26] = core(6: push/rays/heal) + loot_ptr(8) + dash_ptr(6) + flank_ptr(6)
      - Squad Recall logit [B]
      - Centralized Squad Value [B]
    """

    def __init__(
        self,
        d_model: int = 384,
        nhead: int = 8,
        local_layers: int = 4,
        squad_layers: int = 4,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_model = d_model

        # Residual CNN for 21x21x14 ego-grid -> d_model
        self.ego_stem = nn.Sequential(
            nn.Conv2d(EGO_C, 64, 3, stride=2, padding=1, bias=False),  # 21 -> 11
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.ego_res1 = _ResBlock(64, 128, stride=2)   # 11 -> 6
        self.ego_res2 = _ResBlock(128, 256, stride=2)  # 6 -> 3
        self.ego_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, d_model),
            nn.LayerNorm(d_model),
        )

        # Entity projections + type embeddings (0=mouse, 1=ego, 2=enemy, 3=loot)
        self.mouse_proj = nn.Sequential(nn.Linear(MOUSE_DIM, d_model), nn.LayerNorm(d_model))
        self.enemy_proj = nn.Sequential(nn.Linear(ENEMY_DIM, d_model), nn.LayerNorm(d_model))
        self.loot_proj = nn.Sequential(nn.Linear(LOOT_DIM, d_model), nn.LayerNorm(d_model))
        self.local_type_emb = nn.Embedding(4, d_model)

        loc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.local_tf = nn.TransformerEncoder(loc_layer, num_layers=local_layers)
        self.local_norm = nn.LayerNorm(d_model)

        # Stage 2: Cross-Mouse Squad Coordination
        self.squad_cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        sq_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.squad_tf = nn.TransformerEncoder(sq_layer, num_layers=squad_layers)
        self.squad_norm = nn.LayerNorm(d_model)

        # Pointer + Core Macro Heads
        self.actor_query = nn.Linear(d_model * 2, d_model)
        self.core_head = nn.Linear(d_model * 2, 6)  # 0..4 (push + 4 rays) + 25 (heal/evade)
        self.loot_key = nn.Linear(d_model, d_model)
        self.dash_key = nn.Linear(d_model, d_model)
        self.flank_key = nn.Linear(d_model, d_model)

        # Squad Recall & Centralized Value Head
        self.recall_head = nn.Linear(d_model, 1)
        self.value_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(
        self,
        ego: torch.Tensor,          # [B, M, 14, 21, 21] uint8 or float
        mice: torch.Tensor,         # [B, M, 40]
        mouse_mask: torch.Tensor,   # [B, M] bool
        enemies: torch.Tensor,      # [B, M, 6, 18]
        enemy_mask: torch.Tensor,   # [B, M, 6] bool
        loot: torch.Tensor,         # [B, M, 8, 16]
        loot_mask: torch.Tensor,    # [B, M, 8] bool
        action_mask: torch.Tensor,  # [B, M, 26] bool
    ):
        B, M = mice.shape[:2]
        dev = mice.device
        BM = B * M

        # Flatten [B, M] -> [BM] for local CNN + Entity Transformer
        ego_f = ego.view(BM, EGO_C, 21, 21)
        if ego_f.dtype == torch.uint8:
            ego_f = ego_f.float() / 255.0
        h_ego = self.ego_proj(self.ego_res2(self.ego_res1(self.ego_stem(ego_f)))).unsqueeze(1)
        h_m = self.mouse_proj(mice.view(BM, MOUSE_DIM)).unsqueeze(1)
        h_e = self.enemy_proj(enemies.view(BM, MAX_ENEMIES, ENEMY_DIM))
        h_l = self.loot_proj(loot.view(BM, MAX_LOOT, LOOT_DIM))

        t0 = h_m + self.local_type_emb(torch.zeros(1, dtype=torch.long, device=dev))
        t1 = h_ego + self.local_type_emb(torch.ones(1, dtype=torch.long, device=dev))
        t2 = h_e + self.local_type_emb(torch.full((1,), 2, dtype=torch.long, device=dev))
        t3 = h_l + self.local_type_emb(torch.full((1,), 3, dtype=torch.long, device=dev))

        loc_tokens = torch.cat([t0, t1, t2, t3], dim=1)  # [BM, 16, D]
        ones_2 = torch.ones((BM, 2), dtype=torch.bool, device=dev)
        loc_valid = torch.cat([ones_2, enemy_mask.view(BM, MAX_ENEMIES), loot_mask.view(BM, MAX_LOOT)], dim=1)
        loc_out = self.local_norm(self.local_tf(loc_tokens, src_key_padding_mask=~loc_valid))

        m_local = loc_out[:, 0].view(B, M, self.d_model)
        e_local = loc_out[:, 2 : 2 + MAX_ENEMIES]       # [BM, 6, D]
        l_local = loc_out[:, 2 + MAX_ENEMIES :]         # [BM, 8, D]

        # Stage 2: Cross-Mouse Joint Squad Coordination
        cls_tok = self.squad_cls.expand(B, 1, self.d_model)
        sq_tokens = torch.cat([cls_tok, m_local], dim=1)  # [B, 1+M, D]
        sq_valid = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=dev), mouse_mask], dim=1)
        sq_out = self.squad_norm(self.squad_tf(sq_tokens, src_key_padding_mask=~sq_valid))

        h_squad = sq_out[:, 0]                            # [B, D]
        h_mice_coord = sq_out[:, 1:]                      # [B, M, D]

        # Mean-pool active mice for critic alongside CLS
        m_w = mouse_mask.float().unsqueeze(-1)
        m_pool = (h_mice_coord * m_w).sum(dim=1) / m_w.sum(dim=1).clamp(min=1.0)
        v_ctx = torch.cat([h_squad, m_pool], dim=-1)

        # Per-mouse action logits [BM, 26]
        act_ctx = torch.cat([
            h_mice_coord.reshape(BM, self.d_model),
            h_squad.unsqueeze(1).expand(B, M, self.d_model).reshape(BM, self.d_model),
        ], dim=-1)
        q = self.actor_query(act_ctx).unsqueeze(1)  # [BM, 1, D]
        scale = self.d_model ** -0.5

        core_logits = self.core_head(act_ctx)       # [BM, 6] -> [0..4, 25]
        loot_logits = torch.bmm(q, self.loot_key(l_local).transpose(1, 2)).squeeze(1) * scale   # [BM, 8]
        dash_logits = torch.bmm(q, self.dash_key(e_local).transpose(1, 2)).squeeze(1) * scale   # [BM, 6]
        flank_logits = torch.bmm(q, self.flank_key(e_local).transpose(1, 2)).squeeze(1) * scale # [BM, 6]

        logits = torch.cat([
            core_logits[:, :5],
            loot_logits,
            dash_logits,
            flank_logits,
            core_logits[:, 5:6],
        ], dim=-1).view(B, M, NUM_MACROS)

        logits = logits.masked_fill(~action_mask, -1e9)
        recall_logit = self.recall_head(h_squad).squeeze(-1)
        value = self.value_head(v_ctx).squeeze(-1)
        return logits, recall_logit, value
