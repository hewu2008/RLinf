# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Alignment projector and cosine alignment loss.

This is a PyTorch port of ``AlignProjector`` from the SLA JAX reference
(``openpi/models/projectors.py``). It deliberately does *not* follow the SLA
PyTorch port, which mixes adapt layers with an embedding + softmax instead of
the per-layer ``Linear`` + ``sigmoid`` gate used here.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from rlinf.models.embodiment.sla.config import SLAConfig


class AlignProjector(nn.Module):
    """Project VLA image-token embeddings and score cosine alignment.

    Args:
        llm_dim: Width of the VLM hidden states (gemma_2b is 2048).
        config: The alignment configuration.
    """

    def __init__(self, llm_dim: int, config: SLAConfig) -> None:
        super().__init__()
        self.llm_dim = llm_dim
        self.vggt_dim = config.vggt_dim
        self.vla_adapt_layers_align = bool(config.vla_adapt_layers_align)
        self.vggt_adapt_layers_align = bool(config.vggt_adapt_layers_align)
        self.iSF_zscore = bool(config.iSF_zscore)
        self.use_vlm_norm = bool(config.use_vlm_norm)

        self.fc1 = nn.Linear(self.llm_dim, 2 * self.vggt_dim)
        self.fc2 = nn.Linear(2 * self.vggt_dim, 2 * self.vggt_dim)
        self.vlm_norm = nn.LayerNorm(self.llm_dim) if self.use_vlm_norm else None
        if self.vla_adapt_layers_align:
            self.vla_gate = nn.Linear(self.llm_dim, 2 * self.vggt_dim)
        if self.vggt_adapt_layers_align:
            self.vggt_gate = nn.Linear(2 * self.vggt_dim, 2 * self.vggt_dim)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        # Xavier uniform matches the SLA PyTorch projector; the JAX default is
        # the same distribution for these two dense layers.
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    @staticmethod
    def spatial_zscore(feat: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """Z-score ``feat`` along the spatial axis (dim 1)."""
        mean = feat.mean(dim=1, keepdim=True)
        std = feat.std(dim=1, keepdim=True, unbiased=False)
        return (feat - mean) / (std + eps)

    def align_dimension(self, llm_embedding: torch.Tensor) -> torch.Tensor:
        """LayerNorm (optional) -> fc1 -> GELU -> fc2."""
        if self.vlm_norm is not None:
            llm_embedding = self.vlm_norm(llm_embedding)
        projected = self.fc1(llm_embedding)
        projected = F.gelu(projected)
        projected = self.fc2(projected)
        return projected

    def forward(
        self,
        llm_embs: torch.Tensor,
        target_emb: torch.Tensor,
        align_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the masked cosine alignment loss.

        Args:
            llm_embs: ``[B, S, D]`` image-token hidden states, or ``[B, L, S, D]``
                when adapt layers are enabled.
            target_emb: ``[B, S, 2 * vggt_dim]`` target features, or
                ``[B, L, S, 2 * vggt_dim]`` when adapt layers are enabled.
            align_mask: ``[B, S]`` boolean mask of valid target tokens.

        Returns:
            Scalar mean alignment loss.
        """
        expected_rank = 4 if self.vla_adapt_layers_align else 3
        if llm_embs.ndim != expected_rank:
            raise ValueError(
                f"Expected llm_embs rank {expected_rank}, got shape "
                f"{tuple(llm_embs.shape)}."
            )

        llm_emb = self.align_dimension(llm_embs)
        if self.vla_adapt_layers_align:
            llm_emb = (llm_emb * torch.sigmoid(self.vla_gate(llm_embs))).sum(dim=1)
        if self.vggt_adapt_layers_align:
            target_emb = (target_emb * torch.sigmoid(self.vggt_gate(target_emb))).sum(
                dim=1
            )
        target_emb = target_emb.to(dtype=llm_emb.dtype)
        if self.iSF_zscore:
            target_emb = self.spatial_zscore(target_emb)

        llm_emb = llm_emb.float()
        target_emb = target_emb.float()
        llm_emb = llm_emb / torch.linalg.vector_norm(
            llm_emb, dim=-1, keepdim=True
        ).clamp_min(1e-6)
        target_emb = target_emb / torch.linalg.vector_norm(
            target_emb, dim=-1, keepdim=True
        ).clamp_min(1e-6)

        per_token_loss = 1.0 - (llm_emb * target_emb).sum(dim=-1)
        mask = align_mask.to(dtype=torch.float32)
        denom = mask.sum(dim=-1).clamp_min(1.0)
        return ((per_token_loss * mask).sum(dim=-1) / denom).mean()
