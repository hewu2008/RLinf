# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Gemma backbone for PyTorch, aligned with JAX models/gemma.py.

Supports:
- Multiple experts sharing self-attention but with independent FFN
- RMSNorm (regular and adaptive/adaRMS)
- GQA (Grouped Query Attention) with RoPE
- KV caching for efficient inference
- LoRA for attention and FFN layers
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
from collections.abc import Sequence
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from torch.nn.attention import SDPBackend, sdpa_kernel

from . import lora
from .lora import FeedForward as LoRAFeedForward
from .utils import (
    _str_to_dtype,
    attention_backend,
    gelu_glu,
    torch_compile_enabled,
)


@dataclasses.dataclass(frozen=True)
class HiddenCaptureSpec:
    """Capture one expert's block output for the SLA alignment loss.

    Mirrors the SLA JAX ``HiddenCaptureSpec``: ``layer_index`` is the post-FFN
    residual output of the 0-indexed block (``None`` stacks every block along
    dim 1), negative values index from the end, and ``token_count`` keeps only
    the first tokens of the sequence.

    Args:
        expert_index: Which expert's hidden state to capture.
        layer_index: Block whose output is captured, or ``None`` for all blocks.
        token_count: Keep only the first ``token_count`` tokens when set.
    """

    expert_index: int
    layer_index: int | None
    token_count: int | None = None


PALIGEMMA_VOCAB_SIZE = 257_152


@dataclasses.dataclass
class Config:
    width: int
    depth: int
    mlp_dim: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    lora_configs: dict[str, lora.LoRAConfig] = dataclasses.field(default_factory=dict)


Variant = Literal["dummy", "gemma_300m", "gemma_300m_lora", "gemma_2b", "gemma_2b_lora"]


def get_config(variant: Variant) -> Config:
    """Returns config for specified gemma variant."""
    if variant == "dummy":
        return Config(
            width=64,
            depth=4,
            mlp_dim=128,
            num_heads=8,
            num_kv_heads=1,
            head_dim=16,
        )
    if variant == "gemma_300m":
        # 311M params
        return Config(
            width=1024,
            depth=18,
            mlp_dim=4096,
            num_heads=8,
            num_kv_heads=1,
            head_dim=256,
        )
    if variant == "gemma_2b":
        return Config(
            width=2048,
            depth=18,
            mlp_dim=16_384,
            num_heads=8,
            num_kv_heads=1,
            head_dim=256,
        )
    if variant == "gemma_2b_lora":
        return Config(
            width=2048,
            depth=18,
            mlp_dim=16_384,
            num_heads=8,
            num_kv_heads=1,
            head_dim=256,
            lora_configs={
                "attn": lora.LoRAConfig(rank=16, alpha=16.0),
                "ffn": lora.LoRAConfig(rank=16, alpha=16.0),
            },
        )
    if variant == "gemma_2b_lora_32":
        return Config(
            width=2048,
            depth=18,
            mlp_dim=16_384,
            num_heads=8,
            num_kv_heads=1,
            head_dim=256,
            lora_configs={
                "attn": lora.LoRAConfig(rank=32, alpha=32.0),
                "ffn": lora.LoRAConfig(rank=32, alpha=32.0),
            },
        )
    if variant == "gemma_300m_lora":
        # 311M params
        return Config(
            width=1024,
            depth=18,
            mlp_dim=4096,
            num_heads=8,
            num_kv_heads=1,
            head_dim=256,
            lora_configs={
                "attn": lora.LoRAConfig(rank=32, alpha=32.0),
                "ffn": lora.LoRAConfig(rank=32, alpha=32.0),
            },
        )
    raise ValueError(f"Unknown variant: {variant}")


class RMSNorm(nn.Module):
    """RMSNorm with optional adaptive mode (adaRMS)."""

    def __init__(
        self,
        dim: int,
        adaptive: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.adaptive = adaptive
        if not self.adaptive:
            self.scale = nn.Parameter(torch.zeros(dim))
        else:
            self.ada_modulation = nn.Linear(dim, dim * 3)
            nn.init.zeros_(self.ada_modulation.weight)
            nn.init.zeros_(self.ada_modulation.bias)

    def forward(
        self, x: torch.Tensor, cond: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Forward pass.

        Args:
            x: input tensor of shape (..., dim)
            cond: optional conditioning for adaptive RMSNorm, shape (..., dim)

        Returns:
            (normalized_output, gate) where gate is None for regular RMSNorm
        """
        dtype = x.dtype
        x_float = x.float()
        var = torch.mean(x_float**2, dim=-1, keepdim=True)
        normed = x_float * torch.rsqrt(var + 1e-6)

        if not self.adaptive:
            scale = 1.0 + self.scale.float()
            normed = normed * scale
            return normed.to(dtype), None

        # adaptive RMSNorm
        target_dtype = self.ada_modulation.weight.dtype
        modulation = self.ada_modulation(cond.to(target_dtype))  # (..., 3*dim)
        scale, shift, gate = torch.chunk(modulation, 3, dim=-1)
        if x.dim() == 3:
            scale = scale.unsqueeze(-2)
            shift = shift.unsqueeze(-2)
            gate = gate.unsqueeze(-2)

        normed = normed * (1.0 + scale.float()) + shift.float()
        return normed.to(dtype), gate.to(dtype)


class Embedder(nn.Module):
    """Embedder module."""

    def __init__(self, vocab_size: int, embed_dim: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        nn.init.normal_(self.embedding.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode(x)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embedding(x)
        x = x * math.sqrt(self.embed_dim)
        return x

    def decode(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.embedding.weight)


class Attention(nn.Module):
    """Multi-expert Grouped Query Attention with RoPE and LoRA."""

    def __init__(
        self,
        configs: Sequence[Config],
    ):
        super().__init__()
        self.expert_configs = configs
        self.num_heads = configs[0].num_heads
        self.num_kv_heads = configs[0].num_kv_heads
        self.head_dim = configs[0].head_dim
        self.num_query_groups = self.num_heads // self.num_kv_heads

        # Q projections per expert
        self.q_proj = nn.ModuleList()
        self.k_proj = nn.ModuleList()
        self.v_proj = nn.ModuleList()
        self.o_proj = nn.ModuleList()

        for config in configs:
            lora_cfg = config.lora_configs.get("attn")
            # TODO: add lora attn support
            if lora_cfg is not None:
                raise NotImplementedError
            if config.num_kv_heads == config.num_heads:
                # Combined QKV projection
                self.q_proj.append(
                    nn.Linear(
                        config.width, 3 * config.num_heads * config.head_dim, bias=False
                    )
                )
                self.k_proj.append(None)  # handled by q_proj
                self.v_proj.append(None)
            else:
                self.q_proj.append(
                    nn.Linear(
                        config.width, config.num_heads * config.head_dim, bias=False
                    )
                )
                self.k_proj.append(
                    nn.Linear(
                        config.width, config.num_kv_heads * config.head_dim, bias=False
                    )
                )
                self.v_proj.append(
                    nn.Linear(
                        config.width, config.num_kv_heads * config.head_dim, bias=False
                    )
                )

            self.o_proj.append(
                nn.Linear(config.num_heads * config.head_dim, config.width, bias=False)
            )

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        for i, config in enumerate(self.expert_configs):
            # Q projection
            nn.init.normal_(self.q_proj[i].weight, std=1.0 / math.sqrt(config.width))
            if self.k_proj[i] is not None:
                nn.init.normal_(
                    self.k_proj[i].weight, std=1.0 / math.sqrt(config.width)
                )
                nn.init.normal_(
                    self.v_proj[i].weight, std=1.0 / math.sqrt(config.width)
                )
            # O projection
            nn.init.normal_(
                self.o_proj[i].weight,
                std=1.0 / math.sqrt(config.num_heads * config.head_dim),
            )

    def forward(
        self,
        xs: list[torch.Tensor | None],
        positions: torch.Tensor,
        attn_mask: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[list[torch.Tensor | None], tuple[torch.Tensor, torch.Tensor]]:
        """Multi-expert attention forward.

        Concatenates all expert inputs along the sequence dimension (like JAX),
        computes unified self-attention, then splits outputs back per expert.

        Args:
            xs: list of inputs, one per expert (or None)
            positions: (B, T) positional indices covering full concatenated sequence
            attn_mask: (B, 1, T, S) attention mask
            kv_cache: optional (k, v) cache tuple

        Returns:
            (outputs, new_kv_cache)
        """
        dtype = next(x.dtype for x in xs if x is not None)

        q_parts, k_parts, v_parts = [], [], []
        for i, x in enumerate(xs):
            if x is None:
                q_parts.append(None)
                k_parts.append(None)
                v_parts.append(None)
                continue

            B, T, _ = x.shape
            if self.k_proj[i] is None:
                qkv = self.q_proj[i](x)
                qkv = qkv.reshape(B, T, 3, self.num_heads, self.head_dim)
                q, k, v = qkv.unbind(dim=2)
            else:
                q = self.q_proj[i](x).reshape(B, T, self.num_heads, self.head_dim)
                k = self.k_proj[i](x).reshape(B, T, self.num_kv_heads, self.head_dim)
                v = self.v_proj[i](x).reshape(B, T, self.num_kv_heads, self.head_dim)

            q_parts.append(q)
            k_parts.append(k)
            v_parts.append(v)

        # Concatenate along sequence dimension (dim=1) — matching JAX jnp.concatenate(axis=1)
        q = torch.cat([q for q in q_parts if q is not None], dim=1)
        k = torch.cat([k for k in k_parts if k is not None], dim=1)
        v = torch.cat([v for v in v_parts if v is not None], dim=1)

        # Apply RoPE
        q = _apply_rope(q, positions=positions)
        k = _apply_rope(k, positions=positions)

        # KV cache: concatenate along sequence dim
        if kv_cache is not None:
            cache_k, cache_v = kv_cache
            k = torch.cat([cache_k, k], dim=1)
            v = torch.cat([cache_v, v], dim=1)

        new_kv_cache = (k, v)

        # Apply mask: shape (B, 1, T, S) -> broadcast to (B, K, G, T, S)
        if attn_mask.dim() == 4:
            attn_mask = attn_mask[:, 0:1, :, :]  # (B, 1, T, S)

        # A KV cache means an incremental step: the query block is small, so the
        # GQA copy the fused kernel needs does not amortise (1.6x slower there).
        # Autograd keeps the eager math as well, because the math backend used
        # off CUDA turns a fully masked row into NaN where the eager path yields
        # a uniform average, and that row's gradient reaches the shared weights.
        use_sdpa = (
            kv_cache is None
            and attention_backend() == "sdpa"
            and not torch.is_grad_enabled()
        )
        if use_sdpa:
            encoded = self._attend_sdpa(q, k, v, attn_mask)
        else:
            encoded = self._attend_eager(q, k, v, attn_mask, dtype)
        # encoded: (B, T_total, num_heads, head_dim)

        # Split back to per-expert outputs
        outputs = []
        start = 0
        for i, x in enumerate(xs):
            if x is not None:
                end = start + x.shape[1]
                expert_out = encoded[:, start:end].reshape(B, x.shape[1], -1)
                expert_out = self.o_proj[i](expert_out)
                outputs.append(expert_out)
                start = end
            else:
                outputs.append(None)

        return outputs, new_kv_cache

    def _attend_eager(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """fp32 logits, fp32 softmax, model-dtype ``P @ V``: the JAX-aligned math.

        q is ``(B, T, num_heads, head_dim)``, k/v are ``(B, S, num_kv_heads,
        head_dim)``, the mask is ``(B, 1, T, S)``. Returns ``(B, T, num_heads,
        head_dim)``.
        """
        B, T = q.shape[0], q.shape[1]
        K = self.num_kv_heads
        G = self.num_heads // K
        # GQA einsum pattern matching JAX: query head h attends to kv head h // G.
        q_r = (q * (self.head_dim**-0.5)).reshape(B, T, K, G, self.head_dim)
        k_r = k.reshape(B, k.shape[1], K, self.head_dim)
        v_r = v.reshape(B, v.shape[1], K, self.head_dim)

        logits = torch.einsum("BTKGH,BSKH->BKGTS", q_r.float(), k_r.float())

        # ``masked_fill`` broadcasts the (B, 1, 1, T, S) mask; expanding it first
        # to (B, K, G, T, S) cost 17% of the layer on a 968-token prefix. The
        # filler is a kernel argument, so ``torch.tensor(..., device=...)`` —
        # which would copy host memory — is not needed.
        big_neg = -2.3819763e38
        masked_logits = logits.masked_fill(~attn_mask[:, :, None, :, :], big_neg)

        probs = F.softmax(masked_logits, dim=-1).to(dtype)
        encoded = torch.einsum("BKGTS,BSKH->BTKGH", probs, v_r.to(dtype))
        return encoded.reshape(B, T, K * G, self.head_dim)

    def _attend_sdpa(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Same attention from the fused kernel, with no fp32 logits in memory.

        ``head_dim=256`` rules out the flash backend, and the mem-efficient one
        needs one KV head per query head, so the group is materialised instead
        of broadcast. That copy is why this serves the full-sequence pass only:
        on a 968-token prefix it is 2.6x faster than :meth:`_attend_eager`, on a
        50-query incremental step 1.6x slower. Attention is a small share of a
        request, so the end-to-end win on Pi0.5 is ~2%; the attention output
        itself moves by ~5e-3 relative.
        """
        group = self.num_heads // self.num_kv_heads
        q_t = q.transpose(1, 2)
        k_t = k.transpose(1, 2).repeat_interleave(group, dim=1)
        v_t = v.transpose(1, 2).repeat_interleave(group, dim=1)
        # Pin the backend on CUDA so a silent fall to the math backend (2x slower
        # than the eager path) cannot hide here; other accelerators have no
        # CUDA-only backend to select, so there torch dispatches on its own.
        ctx = (
            sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION)
            if q.is_cuda
            else contextlib.nullcontext()
        )
        with ctx:
            out = F.scaled_dot_product_attention(
                q_t, k_t, v_t, attn_mask=attn_mask, scale=self.head_dim**-0.5
            )
        return out.transpose(1, 2)


class FeedForward(nn.Module):
    """Feed forward module."""

    def __init__(self, features: int, hidden_dim: int):
        super().__init__()
        self.features = features
        self.hidden_dim = hidden_dim
        self.w_gating = nn.Parameter(torch.empty(2, features, hidden_dim))
        self.w_linear = nn.Parameter(torch.empty(hidden_dim, features))
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.w_gating[0], std=1.0 / math.sqrt(self.features))
        nn.init.normal_(self.w_gating[1], std=1.0 / math.sqrt(self.features))
        nn.init.normal_(self.w_linear, std=1.0 / math.sqrt(self.hidden_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        ff_gate = torch.matmul(x, self.w_gating[0].to(dtype))
        ff1 = torch.matmul(x, self.w_gating[1].to(dtype))
        activations = gelu_glu(ff_gate, ff1)
        outputs = torch.matmul(activations, self.w_linear.to(dtype))
        return outputs


class Block(nn.Module):
    """Transformer block with multi-expert attention and FFN."""

    def __init__(
        self,
        configs: Sequence[Config],
        adarms: Sequence[bool] | bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.configs = configs
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        if isinstance(adarms, bool):
            adarms = [adarms] * len(configs)
        self.adarms = list(adarms)

        self.attn = Attention(configs)
        self.pre_attention_norms = nn.ModuleList(
            [RMSNorm(c.width, adaptive=adarms[i]) for i, c in enumerate(configs)]
        )
        self.pre_ffw_norms = nn.ModuleList(
            [RMSNorm(c.width, adaptive=adarms[i]) for i, c in enumerate(configs)]
        )

        # FFN: use LoRA version if lora config is present, else standard
        self.mlps = nn.ModuleList()
        for config in configs:
            lora_cfg = config.lora_configs.get("ffn")
            if lora_cfg is not None:
                self.mlps.append(
                    LoRAFeedForward(config.width, config.mlp_dim, lora_cfg)
                )
            else:
                self.mlps.append(FeedForward(config.width, config.mlp_dim))

    def forward(
        self,
        xs: list[torch.Tensor | None],
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None,
        positions: torch.Tensor,
        attn_mask: torch.Tensor,
        adarms_cond: list[torch.Tensor | None],
        skip_prefix_ffn: bool = False,
        prefix_requires_grad: bool = True,
    ) -> tuple[list[torch.Tensor | None], tuple[torch.Tensor, torch.Tensor]]:
        """Forward pass.

        Args:
            xs: per-expert inputs
            kv_cache: optional KV cache
            positions: (B, T) position indices
            attn_mask: attention mask
            adarms_cond: per-expert adaptive RMS norm conditioning (None = regular)
            skip_prefix_ffn: Skip expert-0 outputs after attention.
            prefix_requires_grad: Track gradients through the expert-0 FFN.

        Returns:
            (outputs, new_kv_cache)
        """
        # Pre-attention norm
        pre_attn = []
        gates = []
        for i, x in enumerate(xs):
            if x is not None:
                x_norm, gate = self.pre_attention_norms[i](x, adarms_cond[i])
                pre_attn.append(x_norm)
                gates.append(gate)
            else:
                pre_attn.append(None)
                gates.append(None)

        # Attention
        post_attn, kv_cache = self.attn(pre_attn, positions, attn_mask, kv_cache)
        post_attn = [self.dropout(p) if p is not None else None for p in post_attn]

        # Gated residual for attention
        xs = [
            _gated_residual(x, y, gate)
            for x, y, gate in zip(xs, post_attn, gates, strict=True)
        ]

        # Pre-FFN norm
        out = []
        gates = []
        if skip_prefix_ffn:
            xs[0] = None
        elif not prefix_requires_grad and xs[0] is not None:
            xs[0] = xs[0].detach()

        for i, (x, config) in enumerate(zip(xs, self.configs, strict=True)):
            if x is not None:
                with torch.set_grad_enabled(
                    torch.is_grad_enabled() and (i != 0 or prefix_requires_grad)
                ):
                    x_norm, gate = self.pre_ffw_norms[i](x, adarms_cond[i])
                    x_ffn = self.mlps[i](x_norm)
                out.append(x_ffn)
                gates.append(gate)
            else:
                out.append(None)
                gates.append(None)

        # Dropout and gated residual for FFN
        out = [self.dropout(o) if o is not None else None for o in out]
        xs = [
            _gated_residual(x, y, gate)
            for x, y, gate in zip(xs, out, gates, strict=True)
        ]

        return xs, kv_cache


class Module(nn.Module):
    """Gemma transformer with multi-expert support."""

    def __init__(
        self,
        configs: Sequence[Config],
        embed_dtype: str = "bfloat16",
        adarms: Sequence[bool] | bool = False,
        dropout: float = 0.0,
        use_gradient_checkpointing: bool = True,
    ):
        super().__init__()
        self.configs = configs
        self.embed_dtype = _str_to_dtype(embed_dtype)
        if isinstance(adarms, bool):
            adarms = [adarms] * len(configs)
        self.adarms = list(adarms)

        self.embedder = Embedder(
            vocab_size=PALIGEMMA_VOCAB_SIZE,
            embed_dim=configs[0].width,
        )

        self.layers = nn.ModuleList(
            [
                Block(
                    configs,
                    adarms=self.adarms,
                    dropout=dropout,
                )
                for _ in range(configs[0].depth)
            ]
        )

        self.final_norms = nn.ModuleList(
            [RMSNorm(c.width, adaptive=self.adarms[i]) for i, c in enumerate(configs)]
        )

        self.gradient_checkpointing = use_gradient_checkpointing
        # Whether the activation checkpoint uses reentrant autograd. Configurable
        # via Pi0.gradient_checkpointing_enable(gradient_checkpointing_kwargs=...).
        self.gradient_checkpointing_use_reentrant = False

    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        """Embed token indices."""
        return self.embedder(tokens).to(self.embed_dtype)

    def forward(
        self,
        embedded: Sequence[torch.Tensor | None],
        positions: torch.Tensor,
        mask: torch.Tensor,
        adarms_cond: Sequence[torch.Tensor | None] | None = None,
        *,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_prefix: bool = True,
        prefix_requires_grad: bool = True,
        hidden_capture: HiddenCaptureSpec | None = None,
    ) -> tuple[list[torch.Tensor | None], tuple[torch.Tensor, torch.Tensor]]:
        """Full transformer forward pass.

        Args:
            embedded: list of embedded tokens, one per expert (or None)
            positions: (B, T) position indices
            mask: (B, T, S) attention mask (bool)
            adarms_cond: per-expert adaptive conditioning (or None)
            kv_cache: optional KV cache for inference
            return_prefix: Compute expert-0 outputs through the final FFN and norm.
            prefix_requires_grad: Track gradients through the final prefix outputs.
            hidden_capture: When set, also return the captured expert block
                output as a third tuple element. Zero cost when ``None``.

        Returns:
            (outputs, new_kv_cache), or (outputs, new_kv_cache, captured) when
            ``hidden_capture`` is set.
        """
        if adarms_cond is None:
            adarms_cond = [None] * len(self.configs)

        # Expand mask: (B, T, S) -> (B, 1, T, S)
        mask = mask.unsqueeze(1)

        xs = list(embedded)

        # Cast all embedded tokens to embed_dtype, matching JAX:
        #   embedded = jax.tree.map(lambda e: e.astype(self.embed_dtype), embedded)
        xs = [e.to(self.embed_dtype) if e is not None else None for e in xs]

        # KV cache: per-layer cache for inference. During training, no cache is used.
        # In JAX's nn.scan, each layer gets its own element from the cache list.
        # We replicate this with per-layer caches.
        if kv_cache is None:
            layer_kv_caches = [None] * len(self.layers)
        else:
            # A tuple spelling keeps torch.compile from tracing the ``list |
            # tuple`` union type, which dynamo rejects as a sourceless type.
            layer_kv_caches = (
                list(kv_cache)
                if isinstance(kv_cache, (list, tuple))
                else [kv_cache] * len(self.layers)
            )

        new_layer_kv_caches = []
        capture_index = None
        stacked_capture: list[torch.Tensor] = []
        captured: torch.Tensor | None = None
        if hidden_capture is not None:
            if hidden_capture.layer_index is None:
                capture_index = None
            elif hidden_capture.layer_index < 0:
                capture_index = len(self.layers) + hidden_capture.layer_index
            else:
                capture_index = hidden_capture.layer_index
        for i, layer in enumerate(self.layers):
            layer_kv = layer_kv_caches[i] if i < len(layer_kv_caches) else None
            skip_prefix_ffn = not return_prefix and i == len(self.layers) - 1
            layer_prefix_grad = prefix_requires_grad or i != len(self.layers) - 1
            if self.gradient_checkpointing and self.training:
                xs, new_kv = torch.utils.checkpoint.checkpoint(
                    layer,
                    xs,
                    layer_kv,
                    positions,
                    mask,
                    adarms_cond,
                    skip_prefix_ffn,
                    layer_prefix_grad,
                    use_reentrant=self.gradient_checkpointing_use_reentrant,
                )
            else:
                xs, new_kv = layer(
                    xs,
                    layer_kv,
                    positions,
                    mask,
                    adarms_cond,
                    skip_prefix_ffn,
                    layer_prefix_grad,
                )
            new_layer_kv_caches.append(new_kv)

            if hidden_capture is not None and xs[hidden_capture.expert_index] is not None:
                hidden = xs[hidden_capture.expert_index]
                if hidden_capture.token_count is not None:
                    hidden = hidden[:, : hidden_capture.token_count, :]
                if capture_index is None:
                    stacked_capture.append(hidden)
                elif captured is None and i == capture_index:
                    captured = hidden

        # Return the list of per-layer KV caches
        kv_cache = tuple(new_layer_kv_caches)

        # Final norm
        outputs = []
        for i in range(len(self.configs)):
            if xs[i] is not None:
                with torch.set_grad_enabled(
                    torch.is_grad_enabled() and (i != 0 or prefix_requires_grad)
                ):
                    out, _ = self.final_norms[i](xs[i], adarms_cond[i])
                outputs.append(out)
            else:
                outputs.append(None)

        if hidden_capture is None:
            return outputs, kv_cache
        if capture_index is None:
            return outputs, kv_cache, torch.stack(stacked_capture, dim=1)
        if captured is None:
            raise ValueError(
                "hidden_capture.layer_index resolved to a block that never ran: "
                f"{hidden_capture.layer_index}."
            )
        return outputs, kv_cache, captured


def _apply_rope_eager(
    x: torch.Tensor, *, positions: torch.Tensor, max_wavelength: float = 10000.0
) -> torch.Tensor:
    """Apply RoPE to input tensor."""
    head_dim = x.shape[-1]
    freq_exponents = (2.0 / head_dim) * torch.arange(
        head_dim // 2, dtype=torch.float32, device=x.device
    )
    timescale = max_wavelength**freq_exponents
    radians = positions[..., None].float() / timescale[None, None, :]
    radians = radians[..., None, :]  # (B, T, 1, head_dim//2)

    sin, cos = torch.sin(radians), torch.cos(radians)
    x1, x2 = torch.chunk(x, 2, dim=-1)
    res = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return res.to(x.dtype)


_apply_rope_compiled = torch.compile(_apply_rope_eager)


def _apply_rope(
    x: torch.Tensor, *, positions: torch.Tensor, max_wavelength: float = 10000.0
) -> torch.Tensor:
    fn = _apply_rope_compiled if torch_compile_enabled() else _apply_rope_eager
    return fn(x, positions=positions, max_wavelength=max_wavelength)


def _fused_gated_residual_eager(x, y, gate):
    """Fuse the gated residual ``x + y * gate`` into a single kernel."""
    return x + y * gate


_fused_gated_residual_compiled = torch.compile(_fused_gated_residual_eager)


def _fused_gated_residual(x, y, gate):
    fn = (
        _fused_gated_residual_compiled
        if torch_compile_enabled()
        else _fused_gated_residual_eager
    )
    return fn(x, y, gate)


def _gated_residual(x, y, gate):
    if x is None:
        return None
    if gate is None:
        return x + y
    return _fused_gated_residual(x, y, gate)
