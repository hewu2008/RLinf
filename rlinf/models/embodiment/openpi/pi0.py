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

"""Pi0 model for PyTorch, aligned with JAX models/pi0.py.

Flow-matching VLA: assembles Gemma / SigLIP / action expert and exposes the
RLinf SFT ``forward(ForwardType.SFT, data=...)`` entry point. Task
subclasses (eval / RL / DAgger / DSRL) inherit this module.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Sequence

import einops
import torch
import torch.nn as nn
import torch.nn.functional as F

from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.models.embodiment.openpi.modules import gemma, model, pointnet, siglip
from rlinf.models.embodiment.openpi.modules.subtask import (
    SubtaskClassifier,
    subtask_cue_hidden,
)
from rlinf.models.embodiment.openpi.modules.utils import _str_to_dtype
from rlinf.models.embodiment.openpi.pi0_config import Pi0Config
from rlinf.models.embodiment.openpi.rlt_config import OpenPiPytorchRLTConfig
from rlinf.models.embodiment.openpi.sampling.rtc_guidance import (
    stack_cfg_branches,
)


def make_attn_mask(input_mask: torch.Tensor, mask_ar: torch.Tensor) -> torch.Tensor:
    """Create attention mask from input mask and autoregressive mask.

    Tokens can attend to valid input tokens which have a cumulative mask_ar
    smaller or equal to theirs.

    Args:
        input_mask: bool[B, N] - true if token is valid
        mask_ar: bool[B, N] or bool[N] - true where next token starts a new
            autoregressive block; a 1D mask is shared across the batch
    """
    if mask_ar.dim() == 1:
        mask_ar = mask_ar.expand(input_mask.shape[0], -1)
    cumsum = torch.cumsum(mask_ar.int(), dim=1)
    attn_mask = cumsum[:, None, :] <= cumsum[:, :, None]
    valid_mask = input_mask[:, None, :] * input_mask[:, :, None]
    return torch.logical_and(attn_mask, valid_mask)


def posemb_sincos(
    pos: torch.Tensor,
    embedding_dim: int,
    min_period: float = 4e-3,
    max_period: float = 4.0,
) -> torch.Tensor:
    """Sine-cosine positional embedding for scalar positions.

    Args:
        pos: (B,) float positions
        embedding_dim: output dimension (must be even)

    Returns:
        (B, embedding_dim) positional embedding
    """
    if embedding_dim % 2 != 0:
        raise ValueError(f"embedding_dim ({embedding_dim}) must be divisible by 2")

    fraction = torch.linspace(
        0.0, 1.0, embedding_dim // 2, device=pos.device, dtype=torch.float32
    )
    period = min_period * (max_period / min_period) ** fraction
    sinusoid_input = torch.einsum("i,j->ij", pos.float(), 1.0 / period * 2 * torch.pi)
    # Match JAX which keeps posemb in float32. However, PT Linear does not support
    # mixed float32/bf16 matmul, so cast back to the model's embed_dtype.
    # The caller should upcast to float32 if needed for high-precision ops.
    return torch.cat([torch.sin(sinusoid_input), torch.cos(sinusoid_input)], dim=-1).to(
        pos.dtype
    )


def euler_denoise_loop(
    pi0_model,
    observation,
    cond_observation,
    noise: torch.Tensor,
    prefix=None,
    cond_prefix=None,
    *,
    num_steps: int,
    cfg_scale: float,
) -> torch.Tensor:
    """Euler integration of the flow field, one suffix pass per step.

    Split out of :meth:`Pi0.sample_actions` so the loop can be replayed from a
    CUDA graph: the step count and every shape are fixed by the caller, and the
    loop never reads a tensor back to the host. Keep it that way - a host copy,
    a ``.item()`` or a tensor-dependent ``if`` invalidates the capture.

    With a conditioned branch both CFG branches are sampled by one suffix pass
    over a doubled batch (:func:`stack_cfg_branches`); see
    :func:`rtc_denoise_loop` for why that is the cheapest axis here.

    Args:
        pi0_model: the Pi0 model providing the prefix cache and suffix passes.
        observation: prepared observation of the plain branch.
        cond_observation: prepared advantage-conditioned observation, or
            ``None`` to sample the plain branch alone.
        noise: ``(B, action_horizon, action_dim)`` initial sample.
        num_steps: number of Euler steps.
        cfg_scale: guidance weight in ``(1 - cfg_scale) * v + cfg_scale *
            v_cond``.
    """
    dt = -1.0 / num_steps
    B = observation.state.shape[0]
    device = observation.state.device

    _, prefix_mask, kv_cache = (
        pi0_model.build_prefix_cache(observation) if prefix is None else (None, *prefix)
    )
    branches = 1
    if cond_observation is not None:
        if cond_prefix is None:
            _, cond_prefix_mask, cond_kv_cache = pi0_model.build_prefix_cache(
                cond_observation
            )
        else:
            cond_prefix_mask, cond_kv_cache = cond_prefix
        observation, prefix_mask, kv_cache = stack_cfg_branches(
            observation,
            cond_observation,
            prefix_mask,
            cond_prefix_mask,
            kv_cache,
            cond_kv_cache,
        )
        branches = 2

    x_t = noise
    t = 1.0

    while t >= -dt / 2:
        t_tensor = torch.full((B * branches,), t, device=device, dtype=torch.float32)
        v_t = pi0_model.velocity_from_suffix(
            pi0_model.run_suffix(
                observation, x_t.repeat(branches, 1, 1), t_tensor, kv_cache, prefix_mask
            )
        )
        if branches == 2:
            v_t = (1.0 - cfg_scale) * v_t[:B] + cfg_scale * v_t[B:]
        x_t = x_t + dt * v_t
        t = t + dt

    return x_t


class Pi0(model.BaseModel):
    """Pi0 flow-matching model: network assembly plus RLinf SFT forward."""

    def __init__(
        self,
        config: Pi0Config,
        *,
        num_steps: int = 10,
        action_env_dim: int | None = None,
        action_chunk: int | None = None,
        config_name: str = "",
        state_indices: Sequence[int] | None = None,
        rlt_cfg: OpenPiPytorchRLTConfig | None = None,
        subtask_classes: Sequence[str] | None = None,
    ):
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        self.pi05 = config.pi05
        self.pcd = config.pcd
        self.embed_dtype = _str_to_dtype(config.dtype)
        self._config = config
        self.train_subtask_prediction = bool(config.train_subtask_prediction)
        self.sample_subtask_prediction = bool(config.sample_subtask_prediction)
        self.subtask_loss_weight = float(config.subtask_loss_weight)
        self.max_subtask_len = int(config.max_subtask_len)
        self.subtask_temperature = float(config.subtask_temperature)
        self.subtask_decode_graph = bool(config.subtask_decode_graph)
        self.subtask_classification = bool(config.subtask_classification)
        # Class id -> subtask text, loaded from ``meta/subtasks.jsonl``; the
        # classifier only predicts an id, the action branch needs the text.
        self.subtask_classes = (
            None if subtask_classes is None else list(subtask_classes)
        )
        # ``None`` keeps :func:`euler_denoise_loop`; Pi0Eval.enable_sampler_graph
        # swaps in a captured CUDA graph for eval serving.
        self._plain_denoise_fn = None

        paligemma_config = gemma.get_config(config.paligemma_variant)
        action_expert_config = gemma.get_config(config.action_expert_variant)

        # Gemma LLM with dual experts
        # Expert 0 (PaliGemma) uses regular RMSNorm; Expert 1 (Action Expert) may use adaRMS
        adarms = [False, config.pi05]
        self.llm = gemma.Module(
            configs=[paligemma_config, action_expert_config],
            embed_dtype=config.dtype,
            adarms=adarms,
            use_gradient_checkpointing=False,
        )

        # SigLIP vision encoder
        self.img = siglip.SigLIPViT(
            variant="So400m/14",
            pool_type="none",
            num_classes=paligemma_config.width,
            use_gradient_checkpointing=False,
            dtype_mm=config.dtype,
        )

        action_expert_width = action_expert_config.width
        self.action_dim = config.action_dim

        self.action_in_proj = nn.Linear(config.action_dim, action_expert_width)

        if config.pi05:
            self.time_mlp_in = nn.Linear(action_expert_width, action_expert_width)
            self.time_mlp_out = nn.Linear(action_expert_width, action_expert_width)
        else:
            self.state_proj = nn.Linear(config.action_dim, action_expert_width)
            self.action_time_mlp_in = nn.Linear(
                2 * action_expert_width, action_expert_width
            )
            self.action_time_mlp_out = nn.Linear(
                action_expert_width, action_expert_width
            )

        self.action_out_proj = nn.Linear(action_expert_width, config.action_dim)

        # Optional subtask classification head: same shapes as the CFG-RL
        # training model so ``subtask_classifier.*`` weights transfer as-is.
        # Its dtype follows the backbone in ``_apply_openpi_param_dtypes``.
        self.subtask_classifier: SubtaskClassifier | None = None
        if config.subtask_classification:
            self.subtask_classifier = SubtaskClassifier(
                paligemma_config.width,
                int(config.subtask_class_hidden_dim),
                int(config.num_subtask_classes),
            )

        # Optional SLA alignment projector: built only when configured, so the
        # default SFT path keeps the exact parameter set it had before.
        self.sla_config = getattr(config, "sla", None)
        self.align_projector = None
        if self.sla_config is not None and self.sla_config.enabled:
            from rlinf.models.embodiment.sla.align_projector import AlignProjector

            self.align_projector = AlignProjector(paligemma_config.width, self.sla_config)

        # Optional PointNet
        if config.pcd:
            pointnet_config = pointnet.get_config(config.pointnet_variant)
            self.pointnet = pointnet.UncoloredPointNet(
                n_coordinates=pointnet_config.n_coordinates,
                output_dim=pointnet_config.output_dim,
                hidden_dim=pointnet_config.hidden_dim,
                hidden_depth=pointnet_config.hidden_depth,
            )

        self._init_weights()
        self._init_rlinf_runtime(
            num_steps=num_steps,
            action_env_dim=action_env_dim,
            action_chunk=action_chunk,
            config_name=config_name,
            state_indices=state_indices,
            rlt_cfg=rlt_cfg,
        )
        # PI0Pytorch.__init__ sets this globally so fp32 action/value heads
        # use TF32. OpenPI RL keeps this even though it un-compiles sample_actions.
        torch.set_float32_matmul_precision("high")

    def _init_weights(self):
        """Initialize projection weights."""
        nn.init.normal_(self.action_in_proj.weight, std=0.02)
        nn.init.zeros_(self.action_in_proj.bias)
        nn.init.normal_(self.action_out_proj.weight, std=0.02)
        nn.init.zeros_(self.action_out_proj.bias)

        if self.pi05:
            nn.init.normal_(self.time_mlp_in.weight, std=0.02)
            nn.init.zeros_(self.time_mlp_in.bias)
            nn.init.normal_(self.time_mlp_out.weight, std=0.02)
            nn.init.zeros_(self.time_mlp_out.bias)
        else:
            nn.init.normal_(self.state_proj.weight, std=0.02)
            nn.init.zeros_(self.state_proj.bias)
            nn.init.normal_(self.action_time_mlp_in.weight, std=0.02)
            nn.init.zeros_(self.action_time_mlp_in.bias)
            nn.init.normal_(self.action_time_mlp_out.weight, std=0.02)
            nn.init.zeros_(self.action_time_mlp_out.bias)

    def embed_prefix(
        self, obs: model.Observation
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed the prefix (images + language + optional point cloud).

        Returns:
            tokens: (B, S, emb_dim) embedded tokens
            input_mask: (B, S) mask of valid tokens
            ar_mask: (B, S) autoregressive mask (all False for prefix unless a
                token_ar_mask is supplied for subtask prediction)
        """
        tokens = []
        input_mask = []
        ar_mask = []

        # Embed images through SigLIP in IMAGE_KEYS order (not dict iteration
        # order). Official OpenPI preprocess rebuilds cameras this way, then
        # concatenates ``list(observation.images.values())``.
        image_names = [name for name in model.IMAGE_KEYS if name in obs.images]
        image_names.extend(name for name in obs.images if name not in model.IMAGE_KEYS)
        for name in image_names:
            image_tokens, _ = self.img(obs.images[name])  # (B, num_patches, width)
            tokens.append(image_tokens)

            # Image tokens use bidirectional attention
            input_mask.append(
                einops.repeat(
                    obs.image_masks[name], "b -> b s", s=image_tokens.shape[1]
                )
            )
            ar_mask.append(
                torch.zeros(
                    image_tokens.shape[:2],
                    dtype=torch.bool,
                    device=image_tokens.device,
                )
            )

        # Add language tokens
        if obs.tokenized_prompt is not None:
            tokenized_inputs = self.llm.embed(obs.tokenized_prompt)
            tokens.append(tokenized_inputs)
            input_mask.append(obs.tokenized_prompt_mask)
            if obs.token_ar_mask is not None:
                # Subtask tokens attend causally; everything before them stays
                # bidirectional. The mask is per sample because prompt lengths
                # differ inside a batch.
                token_ar_mask = obs.token_ar_mask.to(torch.bool)
                if token_ar_mask.dim() == 1:
                    token_ar_mask = token_ar_mask.unsqueeze(0).expand(
                        tokenized_inputs.shape[0], -1
                    )
                ar_mask.append(token_ar_mask)
            else:
                ar_mask.append(
                    torch.zeros(
                        tokenized_inputs.shape[:2],
                        dtype=torch.bool,
                        device=tokenized_inputs.device,
                    )
                )

        # Add point cloud tokens
        if self.pcd and obs.pcd_xyz is not None:
            # pcd_xyz: (B, 16, 2025, 3)
            # PointNet expects (B, num_points, 3)
            B = obs.pcd_xyz.shape[0]
            pcd_flat = obs.pcd_xyz.reshape(B, -1, 3)  # (B, 16*2025, 3)
            pcd_tokens = self.pointnet(pcd_flat)  # (B, 16, 2048)
            # Reshape to match expected dimensions
            if pcd_tokens.dim() == 2:
                pcd_tokens = pcd_tokens.unsqueeze(1)  # (B, 1, 2048)

            tokens.append(pcd_tokens)
            input_mask.append(
                torch.ones(
                    pcd_tokens.shape[:2], dtype=torch.bool, device=pcd_tokens.device
                )
            )
            ar_mask.append(
                torch.zeros(
                    pcd_tokens.shape[:2], dtype=torch.bool, device=pcd_tokens.device
                )
            )

        tokens = torch.cat(tokens, dim=1)
        input_mask = torch.cat(input_mask, dim=1)
        # Built on the device so the forward pass has no host-to-device copies,
        # which a CUDA graph capture rejects.
        ar_mask = torch.cat(ar_mask, dim=1)
        return tokens, input_mask, ar_mask

    def embed_suffix(
        self,
        obs: model.Observation,
        noisy_actions: torch.Tensor,
        timestep: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Embed the suffix (state + noisy actions + time embedding).

        Args:
            obs: observation
            noisy_actions: (B, action_horizon, action_dim)
            timestep: (B,) float timestep values

        Returns:
            tokens: (B, S, emb_dim)
            input_mask: (B, S)
            ar_mask: (B, S)
            adarms_cond: (B, emb_dim) or None
        """
        input_mask = []
        tokens = []

        B = noisy_actions.shape[0]

        if not self.pi05:
            # Official PI0Pytorch: upcast state only when state_proj is fp32.
            state = obs.state
            if self.state_proj.weight.dtype == torch.float32:
                state = state.to(torch.float32)
            state_token = self.state_proj(state)[:, None, :]
            tokens.append(state_token)
            input_mask.append(
                torch.ones(B, 1, dtype=torch.bool, device=state_token.device)
            )

        # Embed actions
        action_tokens = self.action_in_proj(noisy_actions)

        # Time embedding
        time_emb = posemb_sincos(
            timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0
        )

        if self.pi05:
            # Time MLP for adaRMS conditioning
            time_emb = self.time_mlp_in(time_emb)
            time_emb = F.silu(time_emb)
            time_emb = self.time_mlp_out(time_emb)
            time_emb = F.silu(time_emb)
            action_expert_tokens = action_tokens
            adarms_cond = time_emb
        else:
            # Mix timestep + action through MLP
            time_tokens = einops.repeat(
                time_emb, "b emb -> b s emb", s=self.action_horizon
            )
            action_time_tokens = torch.cat([action_tokens, time_tokens], dim=-1)
            action_time_tokens = self.action_time_mlp_in(action_time_tokens)
            action_time_tokens = F.silu(action_time_tokens)
            action_time_tokens = self.action_time_mlp_out(action_time_tokens)
            action_expert_tokens = action_time_tokens
            adarms_cond = None

        tokens.append(action_expert_tokens)
        input_mask.append(
            torch.ones(
                action_expert_tokens.shape[:2],
                dtype=torch.bool,
                device=action_expert_tokens.device,
            )
        )

        tokens = torch.cat(tokens, dim=1)
        input_mask = torch.cat(input_mask, dim=1)

        # Build the autoregressive mask with a comparison rather than slice
        # assignment: an indexed write to a bool tensor is not permitted while a
        # CUDA graph captures the stream, and the mask is static anyway.
        ar_count = 1 if self.pi05 else 2
        ar_mask = (
            torch.arange(input_mask.shape[1], device=tokens.device) < ar_count
        ).expand(B, -1)

        return tokens, input_mask, ar_mask, adarms_cond

    def _flow_forward(
        self,
        observation: model.Observation,
        actions: torch.Tensor,
        *,
        train: bool = False,
        rng: torch.Generator | None = None,
        noise: torch.Tensor | None = None,
        time: torch.Tensor | None = None,
        return_prefix: bool = False,
        sf_align: bool = False,
        hidden_capture=None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, model.Observation]:
        """Run one flow-matching pass.

        Args:
            sf_align: Disable geometric augmentation, matching SLA JAX
                ``preprocess_observation(sf_align=True)``.
            hidden_capture: Optional ``gemma.HiddenCaptureSpec`` for the SLA
                alignment loss; when set the observation carries a captured
                expert-0 block under ``observation["sla_hidden"]``.

        Returns:
            v_t, u_t: (B, action_horizon, action_dim) velocity predictions and targets.
            prefix_out: paligemma hidden states, or ``None`` when not requested.
            observation: the preprocessed observation used by the pass.
        """
        B = actions.shape[0]
        device = actions.device

        # Preprocess first (requires float32 for image ops), then cast the
        # observation to embed_dtype for Gemma / SigLIP. Keep actions in
        # fp32 like the RL sampler: action / time projections stay fp32.
        observation = model.preprocess_observation(
            observation, train=train, rng=rng, sf_align=sf_align
        )

        observation = model._observation_to_dtype(observation, self.embed_dtype)
        actions = actions.to(dtype=torch.float32)
        dtype = actions.dtype

        # Sample noise and time (or use provided values for reproducibility)
        if noise is None:
            noise = torch.randn(
                actions.shape, device=device, dtype=dtype, generator=rng
            )
        else:
            noise = noise.to(dtype=dtype)
        if time is None:
            time = (
                torch.distributions.Beta(torch.tensor(1.5), torch.tensor(1.0))
                .sample((B,))
                .to(device=device, dtype=dtype)
            )
            time = time * 0.999 + 0.001
        else:
            time = time.to(dtype=dtype)
        time_expanded = time[:, None, None]

        # Flow matching interpolation
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        # One forward pass for prefix + suffix
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
            observation, x_t, time
        )

        input_mask = torch.cat([prefix_mask, suffix_mask], dim=1)
        ar_mask = torch.cat([prefix_ar_mask, suffix_ar_mask], dim=1)
        attn_mask = make_attn_mask(input_mask, ar_mask)
        positions = torch.cumsum(input_mask.int(), dim=1) - 1

        if hidden_capture is None:
            prefix_out, suffix_out = self.llm(
                [prefix_tokens, suffix_tokens],
                positions=positions,
                mask=attn_mask,
                adarms_cond=[None, adarms_cond],
                return_prefix=return_prefix,
            )[0]
            captured_hidden = None
        else:
            prefix_out, suffix_out, captured_hidden = self.llm(
                [prefix_tokens, suffix_tokens],
                positions=positions,
                mask=attn_mask,
                adarms_cond=[None, adarms_cond],
                return_prefix=return_prefix,
                hidden_capture=hidden_capture,
            )

        v_t = self.velocity_from_suffix(suffix_out[:, -self.action_horizon :])
        return v_t, u_t, prefix_out, observation, captured_hidden

    def _sla_flow_terms(
        self,
        observation: model.Observation,
        actions: torch.Tensor,
        *,
        train: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, model.Observation]:
        """Run ``_flow_forward`` with capture and return the alignment loss.

        Returns:
            ``(per_element_flow_loss, prefix_out, captured_hidden, observation)``.
        """
        from rlinf.models.embodiment.openpi.modules.gemma import HiddenCaptureSpec
        from rlinf.models.embodiment.sla.config import image_hw

        sla = self.sla_config
        image_token_count = sum(
            (height // 14) * (width // 14)
            for height, width in (image_hw(img) for img in observation.images.values())
        )
        layer_index = None if sla.vla_adapt_layers_align else sla.vla_layers_align
        if layer_index is not None and layer_index < 0:
            layer_index = len(self.llm.layers) + layer_index
        capture = HiddenCaptureSpec(
            expert_index=0, layer_index=layer_index, token_count=image_token_count
        )
        v_t, u_t, prefix_out, processed, hidden = self._flow_forward(
            observation,
            actions,
            train=train,
            return_prefix=True,
            sf_align=True,
            hidden_capture=capture,
        )
        per_element_loss = torch.square(v_t - u_t)
        if hidden is None:
            raise RuntimeError(
                "SLA alignment loss is enabled but no hidden state was captured; "
                "check that _flow_forward ran with hidden_capture."
            )
        return per_element_loss, prefix_out, hidden, processed

    def compute_loss(
        self,
        observation: model.Observation,
        actions: torch.Tensor,
        *,
        train: bool = False,
        rng: torch.Generator | None = None,
        noise: torch.Tensor | None = None,
        time: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute flow matching loss.

        Returns:
            loss: (B, action_horizon, action_dim) per-element MSE
        """
        v_t, u_t, _, _, _ = self._flow_forward(
            observation, actions, train=train, rng=rng, noise=noise, time=time
        )
        return torch.square(v_t - u_t)

    def compute_loss_terms(
        self,
        observation: model.Observation,
        actions: torch.Tensor,
        *,
        train: bool = False,
        rng: torch.Generator | None = None,
        noise: torch.Tensor | None = None,
        time: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Flow loss plus the subtask token cross-entropy.

        Returns:
            flow: (B, action_horizon, action_dim) per-element MSE.
            subtask_ce: (B,) token cross-entropy, zeros when subtask prediction
                is disabled.
        """
        v_t, u_t, prefix_out, processed, _ = self._flow_forward(
            observation,
            actions,
            train=train,
            rng=rng,
            noise=noise,
            time=time,
            return_prefix=True,
        )
        flow = torch.square(v_t - u_t)
        if not self.train_subtask_prediction:
            return flow, flow.new_zeros(flow.shape[0])
        return flow, self.subtask_lm_loss(prefix_out, processed)

    def subtask_lm_loss(
        self, prefix_out: torch.Tensor, observation: model.Observation
    ) -> torch.Tensor:
        """Cross-entropy of the subtask tokens read out of the VLM prefix.

        Only the positions flagged by ``token_loss_mask`` contribute; frames
        without an annotation carry an all-False mask and return a zero loss.
        """
        if observation.tokenized_prompt is None:
            raise ValueError("Tokenized prompt is required for subtask prediction")
        if observation.token_loss_mask is None:
            raise ValueError("Token loss mask is required for subtask prediction")

        text_len = observation.tokenized_prompt.shape[1]
        # Shift by one so every hidden state predicts its next token: the last
        # prompt token before the first subtask token is included.
        hidden = prefix_out[:, -text_len:-1]
        targets = observation.tokenized_prompt[:, 1:].long()
        mask = observation.token_loss_mask[:, 1:].to(torch.bool)
        selected = torch.nonzero(mask, as_tuple=False)
        if selected.numel() == 0:
            return prefix_out.new_zeros(prefix_out.shape[0])

        sample_idx = selected[:, 0]
        token_idx = selected[:, 1]
        logits = self.llm.embedder.decode(hidden[sample_idx, token_idx])
        ce = F.cross_entropy(
            logits.float(), targets[sample_idx, token_idx], reduction="none"
        )
        per_sample = logits.new_zeros((prefix_out.shape[0],), dtype=ce.dtype)
        per_sample = per_sample.index_add(0, sample_idx, ce)
        counts = mask.sum(dim=-1).to(ce.dtype).clamp(min=1.0)
        return per_sample / counts

    def subtask_class_logits(
        self, prefix_out: torch.Tensor, observation: model.Observation
    ) -> torch.Tensor:
        """``(B, num_classes)`` subtask logits from the prefix cue hidden state.

        ``prefix_out`` is the paligemma-side prefix output of a single prefix
        forward; the cue token is the tail of ``Subtask: `` in both the training
        and the reserved-slot serving layout (see
        :func:`~.modules.subtask.subtask_cue_hidden`).
        """
        if self.subtask_classifier is None:
            raise ValueError(
                "Subtask classification head is disabled in this model config."
            )
        cue = subtask_cue_hidden(prefix_out, observation.token_ar_mask)
        return self.subtask_classifier(cue.float())

    def build_prefix_cache(
        self, observation: model.Observation
    ) -> tuple[torch.Tensor, torch.Tensor, tuple]:
        """Embed prefix tokens and run one LLM pass to build the KV cache.

        The caller is responsible for preprocessing the observation (image
        resize/pad, mask defaults) — this method only consumes the prepared
        observation so it can be shared between the eval Euler sampler and the
        RL train-time forward where the observation has already been built.

        Returns:
            prefix_out:  (B, prefix_len, paligemma_width) paligemma-side hidden states.
            prefix_mask: (B, prefix_len) bool mask of valid prefix positions.
            kv_cache:    per-layer KV cache to feed into subsequent suffix passes.
        """
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = torch.cumsum(prefix_mask.int(), dim=1) - 1
        outputs, kv_cache = self.llm(
            [prefix_tokens, None],
            positions=positions,
            mask=prefix_attn_mask,
        )
        return outputs[0], prefix_mask, kv_cache

    def extend_prefix_cache(
        self,
        token_ids: torch.Tensor,
        past_cache: tuple,
        past_len: int,
        token_mask: torch.Tensor,
        token_ar_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple]:
        """Forward new language tokens on top of an existing prefix cache.

        The subtask stage already paid for the image and task prefix; the action
        branch reuses that KV cache and only encodes the subtask text, the
        advantage segment and the action cue.

        Args:
            token_ids: (B, T) new token ids.
            past_cache: KV cache covering the first ``past_len`` tokens.
            past_len: Number of tokens already cached.
            token_mask: (B, T) valid-token mask of the new tokens.
            token_ar_mask: (B, T) causal mask of the new tokens (1 = new block).

        Returns:
            outputs: (B, T, width) hidden states of the new tokens.
            full_mask: (B, past_len + T) mask of the whole prefix.
            kv_cache: KV cache covering all ``past_len + T`` tokens.
        """
        B, T = token_ids.shape
        device = token_ids.device
        past_mask = torch.ones((B, past_len), dtype=torch.bool, device=device)
        full_mask = torch.cat([past_mask, token_mask.to(torch.bool)], dim=1)
        full_ar = torch.cat(
            [
                torch.zeros((B, past_len), dtype=torch.bool, device=device),
                token_ar_mask.to(torch.bool),
            ],
            dim=1,
        )
        attn_mask = make_attn_mask(full_mask, full_ar)[:, -T:, :]
        positions = past_len + torch.cumsum(token_mask.int(), dim=1) - 1
        outputs, kv_cache = self.llm(
            [self.llm.embed(token_ids), None],
            positions=positions,
            mask=attn_mask,
            kv_cache=past_cache,
        )
        return outputs[0], full_mask, kv_cache

    def run_suffix(
        self,
        observation: model.Observation,
        x_t: torch.Tensor,
        t_tensor: torch.Tensor,
        kv_cache: tuple,
        prefix_mask: torch.Tensor,
    ) -> torch.Tensor:
        """One suffix forward pass (action expert) given the prefix KV cache.

        Returns the action-expert hidden states sliced to the last
        ``action_horizon`` positions: (B, action_horizon, action_expert_width).
        """
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
            observation, x_t, t_tensor
        )
        suffix_len = suffix_tokens.shape[1]
        suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
        prefix_to_suffix_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_len)
        full_attn_mask = torch.cat([prefix_to_suffix_mask, suffix_attn_mask], dim=-1)
        suffix_positions = (
            torch.sum(prefix_mask, dim=-1)[:, None]
            + torch.cumsum(suffix_mask.int(), dim=-1)
            - 1
        )
        outputs, _ = self.llm(
            [None, suffix_tokens],
            positions=suffix_positions,
            mask=full_attn_mask,
            kv_cache=kv_cache,
            adarms_cond=[None, adarms_cond],
        )
        # Official PI0Pytorch casts suffix hidden states to fp32 before
        # ``action_out_proj`` / the value head.
        return outputs[1][:, -self.action_horizon :].to(dtype=torch.float32)

    def velocity_from_suffix(self, suffix_out_act: torch.Tensor) -> torch.Tensor:
        """Project action-expert hidden states to a velocity prediction v_t."""
        return self.action_out_proj(suffix_out_act.to(dtype=torch.float32))

    def to_bfloat16_for_selected_params(self, precision: str = "bfloat16") -> None:
        """OpenPI ``PaliGemmaWithExpertModel.to_bfloat16_for_selected_params``.

        OpenPI calls ``self.to(dtype)`` on ``paligemma_with_expert`` only
        (SigLIP + PaliGemma Gemma + action-expert Gemma), then restores a
        subset of those weights to fp32. Action / value heads live outside
        that module and must not be converted — so this uses ``llm`` +
        ``img``, never ``self.to()``.
        """
        # Same branch order as OpenPI: bf16 converts then falls through to
        # the fp32 restore; float32 converts and returns.
        if precision == "bfloat16":
            self.llm.to(dtype=torch.bfloat16)
            self.img.to(dtype=torch.bfloat16)
        elif precision == "float32":
            self.llm.to(dtype=torch.float32)
            self.img.to(dtype=torch.float32)
            return
        else:
            raise ValueError(f"Invalid precision: {precision}")

        # 1:1 with OpenPI's substring list. Names come from
        # ``openpi_pytorch_to_openpi``:
        #   patch_embedding.weight/bias  -> img.stem.weight/bias
        #   position_embedding.weight    -> img.pos_embedding
        #   input_layernorm              -> pre_attention_norms
        #   post_attention_layernorm     -> pre_ffw_norms
        #   model.norm                   -> final_norms
        #     (language_model.norm + gemma_expert.model.norm)
        params_to_keep_float32 = [
            "img.stem.weight",
            "img.stem.bias",
            "img.pos_embedding",
            "pre_attention_norms",
            "pre_ffw_norms",
            "final_norms",
        ]

        # OpenPI iterates paligemma_with_expert.named_parameters(); llm + img
        # are that module. Do not scan action/value heads.
        for name, param in self.named_parameters():
            if not (name.startswith("llm.") or name.startswith("img.")):
                continue
            if any(selector in name for selector in params_to_keep_float32):
                param.data = param.data.to(dtype=torch.float32)

    def sample_actions(
        self,
        observation: model.Observation,
        *,
        num_steps: int = 10,
        noise: torch.Tensor | None = None,
        rng: torch.Generator | None = None,
        cond_observation: model.Observation | None = None,
        cfg_scale: float = 0.0,
        prefix=None,
        cond_prefix=None,
    ) -> torch.Tensor:
        """Sample actions using Euler ODE solver.

        Args:
            observation: input observation
            num_steps: number of ODE solver steps
            noise: optional initial noise of shape (B, action_horizon, action_dim)
            rng: random generator
            cond_observation: advantage-conditioned twin of ``observation``.
                When given, each step mixes both velocity fields with
                ``cfg_scale`` (classifier-free guidance); ``None`` samples the
                plain path only.
            cfg_scale: guidance weight in ``(1 - cfg_scale) * v + cfg_scale *
                v_cond``; 0 keeps the plain path, 1 uses the conditioned branch.

        Returns:
            actions: (B, action_horizon, action_dim)
        """
        observation = model.preprocess_observation(observation, train=False)
        if cond_observation is not None:
            cond_observation = model.preprocess_observation(
                cond_observation, train=False
            )

        B = observation.state.shape[0]
        device = observation.state.device

        if noise is None:
            noise = torch.randn(
                B, self.action_horizon, self.action_dim, device=device, generator=rng
            )

        denoise = (
            euler_denoise_loop
            if self._plain_denoise_fn is None
            else self._plain_denoise_fn
        )
        return denoise(
            self,
            observation,
            cond_observation,
            noise,
            prefix,
            cond_prefix,
            num_steps=num_steps,
            cfg_scale=cfg_scale,
        )

    def _init_rlinf_runtime(
        self,
        *,
        num_steps: int,
        action_env_dim: int | None,
        action_chunk: int | None,
        config_name: str,
        state_indices: Sequence[int] | None,
        rlt_cfg: OpenPiPytorchRLTConfig | None,
    ) -> None:
        """Attach RLinf SFT knobs (num_steps, optional RLT) without a wrapper."""
        self.num_steps = num_steps
        self.action_env_dim = (
            action_env_dim if action_env_dim is not None else self.action_dim
        )
        self.action_chunk = action_chunk
        self.config_name = config_name
        self.state_indices = list(state_indices) if state_indices else None
        # Workers (NFT, FSDP wrap) read ``model.config.num_steps``.
        self.config = SimpleNamespace(
            num_steps=num_steps,
            action_chunk=action_chunk,
            action_horizon=self.action_horizon,
            action_dim=self.action_dim,
            action_env_dim=self.action_env_dim,
            config_name=config_name,
        )
        self.rlt_cfg = rlt_cfg or OpenPiPytorchRLTConfig()
        if self.rlt_cfg.use_rlt:
            from rlinf.models.embodiment.modules.rlt_token_transformer import (
                RLTTokenTransformer,
            )

            self.rlt_module = RLTTokenTransformer(
                input_dim=self.rlt_cfg.rlt_input_dim,
                embed_dim=self.rlt_cfg.rlt_embed_dim,
                prefix_seq_len=self.rlt_cfg.rlt_prefix_seq_len,
                num_layers=self.rlt_cfg.rlt_num_layers,
                num_heads=self.rlt_cfg.rlt_num_heads,
                mlp_ratio=self.rlt_cfg.rlt_mlp_ratio,
            ).to(dtype=next(self.parameters()).dtype)
        self._mark_fsdp_wrap_names()

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def _no_split_modules(self) -> list[str] | None:
        # FSDP1 FlatParameter requires uniform dtype per wrap unit, even with
        # use_orig_params=True. Dual-expert Block also mixes frozen/trainable
        # params; validate_fsdp_cfg forces use_orig_params=True for this model.
        # Mirror OpenPI: wrap GemmaRMSNorm / vision embeddings separately so
        # fp32 islands are not flattened with bf16.
        #   RMSNorm / Embedder     -- OpenPI GemmaRMSNorm
        #   Block                  -- leftover attn+mlp is bf16 after RMSNorm
        #   Encoder1DBlock         -- SigLIP layer, all bf16
        #   Encoder                -- leftover post_layernorm is bf16
        #   SigLIPViT              -- leftover pos_embedding is fp32 after
        #                            stem / head wrap
        names = [
            "Block",
            "Encoder1DBlock",
            "Encoder",
            "RMSNorm",
            "Embedder",
            "SigLIPViT",
        ]
        if self.rlt_cfg.use_rlt:
            names.append("RLTSelfAttentionLayer")
        return names

    @property
    def _no_split_names(self) -> list[str] | None:
        names = [
            "action_in_proj",
            "action_out_proj",
            "state_proj",
            "action_time_mlp_in",
            "action_time_mlp_out",
            "time_mlp_in",
            "time_mlp_out",
            "stem",  # fp32 patch embedding (OpenPI SiglipVisionEmbeddings)
            "head",  # bf16 multi-modal projector
            "subtask_classifier",  # pi0.5 subtask classification head
        ]
        if getattr(self, "align_projector", None) is not None:
            names.append("align_projector")
        return names

    def _mark_fsdp_wrap_names(self) -> None:
        """Mark modules so RLinf's FSDP lambda policy can find leaf projects."""
        for name, module in self.named_modules():
            path_parts = name.split(".")
            setattr(module, "_fsdp_wrap_name", path_parts[-1] if path_parts else name)

    def _require_rlt(self) -> None:
        if not self.rlt_cfg.use_rlt or not hasattr(self, "rlt_module"):
            raise ValueError("RLT operation requires actor.model.openpi.use_rlt=True.")

    def _select_rlt_prefix_embeddings(
        self,
        prefix_output: torch.Tensor,
        prefix_mask: torch.Tensor,
        lang_tokens: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.rlt_cfg.rlt_image_only and lang_tokens is not None:
            num_image_tokens = prefix_output.shape[1] - lang_tokens.shape[1]
            prefix_output = prefix_output[:, :num_image_tokens]
            prefix_mask = prefix_mask[:, :num_image_tokens]
        return prefix_output, prefix_mask

    def _rlt_forward(
        self,
        prefix_output: torch.Tensor,
        prefix_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        self._require_rlt()
        rlt_param = next(self.rlt_module.parameters())
        prefix_output = prefix_output.to(device=rlt_param.device, dtype=rlt_param.dtype)
        rlt_mask = prefix_mask if self.rlt_cfg.rlt_use_mask else None
        return self.rlt_module(prefix_output, rlt_mask)

    def _encode_rlt_flat(
        self,
        prefix_output: torch.Tensor,
        prefix_mask: torch.Tensor,
    ) -> torch.Tensor:
        self._require_rlt()
        rlt_param = next(self.rlt_module.parameters())
        prefix_output = prefix_output.to(device=rlt_param.device, dtype=rlt_param.dtype)
        rlt_mask = prefix_mask if self.rlt_cfg.rlt_use_mask else None
        return self.rlt_module.encode_flat(prefix_output, rlt_mask)

    @staticmethod
    def _unpack_sft_batch(data: Any) -> tuple[Any, Any]:
        if isinstance(data, (tuple, list)):
            if len(data) != 2:
                raise ValueError(
                    "SFT batch tuple must be (observation, actions); "
                    f"got length {len(data)}."
                )
            observation, actions = data
        elif isinstance(data, dict):
            if "observation" not in data or "actions" not in data:
                raise ValueError(
                    "SFT batch dict must contain 'observation' and 'actions'; "
                    f"got keys {sorted(data)}."
                )
            observation, actions = data["observation"], data["actions"]
        else:
            raise TypeError(f"Unsupported SFT batch type: {type(data)!r}.")
        if observation is None or actions is None:
            raise ValueError("SFT batch is missing observation or actions.")
        return observation, actions

    def _observation_to_device(self, observation: Any) -> model.Observation:
        observation = model.Observation.from_observation_like(observation)
        device = self.device

        def _move(x):
            return x.to(device) if isinstance(x, torch.Tensor) else x

        return model.Observation(
            images={k: _move(v) for k, v in observation.images.items()},
            image_masks={k: _move(v) for k, v in observation.image_masks.items()},
            state=_move(observation.state),
            tokenized_prompt=_move(observation.tokenized_prompt),
            tokenized_prompt_mask=_move(observation.tokenized_prompt_mask),
            token_ar_mask=_move(observation.token_ar_mask),
            token_loss_mask=_move(observation.token_loss_mask),
            pcd_xyz=_move(observation.pcd_xyz),
        )

    def _actions_to_device(self, actions: Any) -> torch.Tensor:
        if not isinstance(actions, torch.Tensor):
            actions = torch.as_tensor(actions)
        if actions.dim() != 3:
            raise ValueError(
                "SFT actions must have shape [B, action_horizon, D]; "
                f"got {tuple(actions.shape)}."
            )
        if actions.shape[-1] == self.action_dim:
            return actions.to(device=self.device, dtype=torch.float32)
        raise ValueError(
            "SFT actions must arrive normalized + padded to the model action "
            f"dim {self.action_dim}; got last dim {actions.shape[-1]}."
        )

    def _reduce_sft_loss(
        self, per_element_loss: torch.Tensor, use_action_chunk_loss: bool
    ) -> torch.Tensor:
        """Mean flow-matching MSE, optionally restricted to the env action chunk.

        ``per_element_loss`` is ``[B, action_horizon, action_dim]``. DAgger
        matches the old OpenPI wrapper by dropping padded action dims and
        unexecuted horizon steps before the mean.
        """
        if use_action_chunk_loss:
            horizon = (
                self.action_chunk
                if self.action_chunk is not None
                else per_element_loss.shape[1]
            )
            env_dim = (
                self.action_env_dim
                if self.action_env_dim is not None
                else per_element_loss.shape[-1]
            )
            per_element_loss = per_element_loss[:, :horizon, :env_dim]
        return per_element_loss.mean()

    def _sft_forward_with_rlt_prefix(
        self,
        observation: model.Observation,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute VLA loss while retaining the prefix hidden states for RLT."""
        batch_size = actions.shape[0]
        device = actions.device

        observation = model.preprocess_observation(observation, train=True)
        observation = model._observation_to_dtype(observation, self.embed_dtype)
        actions = actions.to(dtype=torch.float32)
        dtype = actions.dtype

        noise = torch.randn(actions.shape, device=device, dtype=dtype)
        time = (
            torch.distributions.Beta(torch.tensor(1.5), torch.tensor(1.0))
            .sample((batch_size,))
            .to(device=device, dtype=dtype)
        )
        time = time * 0.999 + 0.001
        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
            observation, x_t, time
        )

        input_mask = torch.cat([prefix_mask, suffix_mask], dim=1)
        ar_mask = torch.cat([prefix_ar_mask, suffix_ar_mask], dim=1)
        attn_mask = make_attn_mask(input_mask, ar_mask)
        positions = torch.cumsum(input_mask.int(), dim=1) - 1

        prefix_out, suffix_out = self.llm(
            [prefix_tokens, suffix_tokens],
            positions=positions,
            mask=attn_mask,
            adarms_cond=[None, adarms_cond],
            prefix_requires_grad=False,
        )[0]
        v_t = self.velocity_from_suffix(suffix_out[:, -self.action_horizon :])
        loss = torch.square(v_t - u_t)
        prefix_out, prefix_mask = self._select_rlt_prefix_embeddings(
            prefix_out.detach(), prefix_mask, observation.tokenized_prompt
        )
        return loss, prefix_out, prefix_mask

    def sft_forward(
        self, data: Any, use_action_chunk_loss: bool = False, **kwargs
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """Flow-matching SFT loss. Shared by SFT, DAgger, and PPO co-train."""
        del kwargs
        observation, actions = self._unpack_sft_batch(data)
        observation = self._observation_to_device(observation)
        actions = self._actions_to_device(actions)
        if self.align_projector is not None:
            align_targets = data.get("align_targets") if isinstance(data, dict) else None
            align_mask = data.get("align_mask") if isinstance(data, dict) else None
            if align_targets is None or align_mask is None:
                raise ValueError(
                    "SLA training requires 'align_targets' and 'align_mask' in the "
                    "SFT batch; the worker did not inject them."
                )
            per_element_loss, _, hidden, _ = self._sla_flow_terms(
                observation, actions, train=True
            )
            align_loss = self.align_projector(
                hidden,
                align_targets.to(hidden.device),
                align_mask.to(hidden.device).bool(),
            )
            vla_loss = self._reduce_sft_loss(per_element_loss, use_action_chunk_loss)
            return {
                "loss": vla_loss + self.sla_config.align_loss_coeff * align_loss,
                "vla_loss": vla_loss,
                "align_loss": align_loss,
            }
        if not self.rlt_cfg.use_rlt:
            if self.train_subtask_prediction:
                per_element_loss, subtask_ce = self.compute_loss_terms(
                    observation, actions, train=True
                )
                vla_loss = self._reduce_sft_loss(
                    per_element_loss, use_action_chunk_loss
                )
                subtask_loss = subtask_ce.mean()
                return {
                    "loss": vla_loss + self.subtask_loss_weight * subtask_loss,
                    "vla_loss": vla_loss,
                    "subtask_loss": subtask_loss,
                }
            per_element_loss = self.compute_loss(observation, actions, train=True)
            return self._reduce_sft_loss(per_element_loss, use_action_chunk_loss)

        per_element_loss, prefix_output, prefix_mask = (
            self._sft_forward_with_rlt_prefix(observation, actions)
        )
        vla_loss = self._reduce_sft_loss(per_element_loss, use_action_chunk_loss)
        rlt_loss, _ = self._rlt_forward(prefix_output, prefix_mask)
        return {
            "loss": rlt_loss + self.rlt_cfg.rlt_alpha * vla_loss,
            "vla_loss": vla_loss,
            "rlt_loss": rlt_loss,
        }

    def freeze_vlm(self, freeze_action_expert: bool = False) -> int:
        """Freeze PaliGemma (vision + LLM expert-0). Optionally freeze expert-1.

        OpenPI also puts the frozen paligemma trunk in ``eval()``.
        """
        self.img.eval()
        frozen = 0
        for p in self.img.parameters():
            if p.requires_grad:
                p.requires_grad = False
                frozen += 1
        llm = self.llm
        for p in llm.embedder.parameters():
            if p.requires_grad:
                p.requires_grad = False
                frozen += 1
        expert_ids = (0, 1) if freeze_action_expert else (0,)
        for block in llm.layers:
            for expert_id in expert_ids:
                for sub in (
                    block.pre_attention_norms[expert_id],
                    block.pre_ffw_norms[expert_id],
                    block.mlps[expert_id],
                ):
                    for p in sub.parameters():
                        if p.requires_grad:
                            p.requires_grad = False
                            frozen += 1
                attn = block.attn
                for proj_list in (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj):
                    proj = proj_list[expert_id]
                    if proj is None:
                        continue
                    for p in proj.parameters():
                        if p.requires_grad:
                            p.requires_grad = False
                            frozen += 1
        for expert_id in expert_ids:
            if llm.final_norms[expert_id] is not None:
                for p in llm.final_norms[expert_id].parameters():
                    if p.requires_grad:
                        p.requires_grad = False
                        frozen += 1
        if freeze_action_expert:
            for name in (
                "action_in_proj",
                "action_out_proj",
                "state_proj",
                "action_time_mlp_in",
                "action_time_mlp_out",
                "time_mlp_in",
                "time_mlp_out",
            ):
                module = getattr(self, name, None)
                if module is None:
                    continue
                for p in module.parameters():
                    if p.requires_grad:
                        p.requires_grad = False
                        frozen += 1
        return frozen

    def forward(self, forward_type: ForwardType = ForwardType.SFT, **kwargs):
        if forward_type != ForwardType.SFT:
            raise NotImplementedError(
                f"{type(self).__name__} only supports ForwardType.SFT; "
                f"got forward_type={forward_type!r}."
            )
        return self.sft_forward(**kwargs)

    def gradient_checkpointing_enable(
        self, gradient_checkpointing_kwargs: dict | None = None, **kwargs
    ):
        """Enable gradient checkpointing for memory efficiency.

        Args:
            gradient_checkpointing_kwargs: Optional kwargs forwarded to the activation
                checkpoint. Currently honors ``use_reentrant`` (default ``False``), so
                the FSDP ``gradient_checkpointing_use_reentrant`` setting is respected.
        """
        kwargs = gradient_checkpointing_kwargs or {}
        use_reentrant = kwargs.get("use_reentrant", False)
        self.llm.gradient_checkpointing = True
        self.llm.gradient_checkpointing_use_reentrant = use_reentrant
        self.img.encoder.gradient_checkpointing = True
        self.img.encoder.gradient_checkpointing_use_reentrant = use_reentrant

    def gradient_checkpointing_disable(self, **kwargs):
        """Disable gradient checkpointing (used by the eval / no-recompute path)."""
        self.llm.gradient_checkpointing = False
        self.img.encoder.gradient_checkpointing = False
