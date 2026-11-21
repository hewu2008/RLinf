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

"""Fused dual-expert forward with an optional expert-0 hidden-state capture.

``rlinf-openpi``'s ``PaliGemmaWithExpertModel.forward`` runs both experts in one
hand-written layer loop and has no ``output_hidden_states`` hook, and that loop
bypasses ``GemmaDecoderLayer.forward`` so a module forward hook never fires.
This module reproduces the wheel's fused loop verbatim (same attribute paths,
same attention scaling and reshape) and adds one capture point so the SLA
alignment loss can read a single expert-0 block's residual output.

Only submodule references (``paligemma`` / ``gemma_expert``) are used; no weights
are copied. The math is byte-identical to the wheel when ``hidden_capture`` is
``None``.
"""

from __future__ import annotations

import dataclasses

import torch
from transformers.models.gemma import modeling_gemma


@dataclasses.dataclass(frozen=True)
class HiddenCaptureSpec:
    """Which expert-0 block output to keep.

    Args:
        layer_index: 0-indexed block whose post-FFN residual output is captured,
            or ``None`` to capture every block (stacked along dim 1).
        token_count: Keep only the first ``token_count`` tokens of the sequence.
    """

    layer_index: int | None
    token_count: int | None = None


def _residual(x: torch.Tensor, y: torch.Tensor, gate):
    return modeling_gemma._gated_residual(x, y, gate)  # noqa: SLF001


def dual_expert_forward(
    model,
    *,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    past_key_values: list[torch.FloatTensor] | None = None,
    inputs_embeds: list[torch.FloatTensor | None] | None = None,
    use_cache: bool | None = None,
    adarms_cond: list[torch.Tensor | None] | None = None,
    hidden_capture: HiddenCaptureSpec | None = None,
):
    """Run both experts and optionally capture expert-0 block outputs.

    Args:
        model: A ``PaliGemmaWithExpertModel`` (the ``rlinf-openpi`` wheel
            instance). Only its ``paligemma`` and ``gemma_expert`` attributes are
            read.
        attention_mask: 4D additive attention mask.
        position_ids: Position ids for the rotary embedding.
        past_key_values: Unused in training; kept for signature parity.
        inputs_embeds: ``[prefix_embeds, suffix_embeds]``; a ``None`` entry
            requests the prefix-only or suffix-only path.
        use_cache: Passed through on the single-expert paths.
        adarms_cond: Per-expert adaptive conditioning, ``[None, cond]`` for pi0.5.
        hidden_capture: When set and both experts run, capture expert-0 outputs.

    Returns:
        ``([prefix_output, suffix_output], past_key_values)``, or with three
        values when ``hidden_capture`` is set and both experts run:
        ``([prefix_output, suffix_output], past_key_values, captured_hidden)``.
    """
    if adarms_cond is None:
        adarms_cond = [None, None]

    if inputs_embeds[1] is None:
        prefix_output = model.paligemma.language_model.forward(
            inputs_embeds=inputs_embeds[0],
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            adarms_cond=adarms_cond[0],
        )
        return (
            [prefix_output.last_hidden_state, None],
            prefix_output.past_key_values,
        )
    if inputs_embeds[0] is None:
        suffix_output = model.gemma_expert.model.forward(
            inputs_embeds=inputs_embeds[1],
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            adarms_cond=adarms_cond[1],
        )
        return [None, suffix_output.last_hidden_state], None

    models = [model.paligemma.language_model, model.gemma_expert.model]
    num_layers = model.paligemma.config.text_config.num_hidden_layers

    use_gradient_checkpointing = (
        hasattr(model.gemma_expert.model, "gradient_checkpointing")
        and model.gemma_expert.model.gradient_checkpointing
        and model.training
    ) or (
        hasattr(model, "gradient_checkpointing")
        and model.gradient_checkpointing
        and model.training
    )

    capture_index = None
    stacked_capture: list[torch.Tensor] = []
    captured: torch.Tensor | None = None
    if hidden_capture is not None:
        if hidden_capture.layer_index is None:
            capture_index = None
        elif hidden_capture.layer_index < 0:
            capture_index = num_layers + hidden_capture.layer_index
        else:
            capture_index = hidden_capture.layer_index

    def compute_layer_complete(
        layer_idx, inputs_embeds, attention_mask, position_ids, adarms_cond
    ):
        query_states = []
        key_states = []
        value_states = []
        gates = []
        for i, hidden_states in enumerate(inputs_embeds):
            layer = models[i].layers[layer_idx]
            hidden_states, gate = layer.input_layernorm(
                hidden_states, cond=adarms_cond[i]
            )
            gates.append(gate)
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, layer.self_attn.head_dim)
            query_states.append(
                layer.self_attn.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            )
            key_states.append(
                layer.self_attn.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            )
            value_states.append(
                layer.self_attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            )

        query_states = torch.cat(query_states, dim=2)
        key_states = torch.cat(key_states, dim=2)
        value_states = torch.cat(value_states, dim=2)

        dummy_tensor = torch.zeros(
            query_states.shape[0],
            query_states.shape[2],
            query_states.shape[-1],
            device=query_states.device,
            dtype=query_states.dtype,
        )
        cos, sin = model.paligemma.model.language_model.rotary_emb(
            dummy_tensor, position_ids
        )
        query_states, key_states = modeling_gemma.apply_rotary_pos_emb(
            query_states, key_states, cos, sin, unsqueeze_dim=1
        )

        batch_size = query_states.shape[0]
        scaling = model.paligemma.language_model.layers[layer_idx].self_attn.scaling
        att_output, _ = modeling_gemma.eager_attention_forward(
            model.paligemma.language_model.layers[layer_idx].self_attn,
            query_states,
            key_states,
            value_states,
            attention_mask,
            scaling,
        )
        head_dim = model.paligemma.language_model.layers[layer_idx].self_attn.head_dim
        # Matches the wheel: the concat width is num_heads * head_dim (8 heads
        # for the VLM expert).
        att_output = att_output.reshape(batch_size, -1, 1 * 8 * head_dim)

        outputs_embeds = []
        start_pos = 0
        for i, hidden_states in enumerate(inputs_embeds):
            layer = models[i].layers[layer_idx]
            end_pos = start_pos + hidden_states.shape[1]
            if att_output.dtype != layer.self_attn.o_proj.weight.dtype:
                att_output = att_output.to(layer.self_attn.o_proj.weight.dtype)
            out_emb = layer.self_attn.o_proj(att_output[:, start_pos:end_pos])
            out_emb = _residual(hidden_states, out_emb, gates[i])
            after_first_residual = out_emb.clone()
            out_emb, gate = layer.post_attention_layernorm(out_emb, cond=adarms_cond[i])
            if layer.mlp.up_proj.weight.dtype == torch.bfloat16:
                out_emb = out_emb.to(dtype=torch.bfloat16)
            out_emb = layer.mlp(out_emb)
            out_emb = _residual(after_first_residual, out_emb, gate)
            outputs_embeds.append(out_emb)
            start_pos = end_pos

        return outputs_embeds

    for layer_idx in range(num_layers):
        if use_gradient_checkpointing:
            inputs_embeds = torch.utils.checkpoint.checkpoint(
                compute_layer_complete,
                layer_idx,
                inputs_embeds,
                attention_mask,
                position_ids,
                adarms_cond,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        else:
            inputs_embeds = compute_layer_complete(
                layer_idx, inputs_embeds, attention_mask, position_ids, adarms_cond
            )

        if hidden_capture is not None:
            hidden = inputs_embeds[0]
            if hidden_capture.token_count is not None:
                hidden = hidden[:, : hidden_capture.token_count, :]
            if capture_index is None:
                stacked_capture.append(hidden)
            elif captured is None and layer_idx == capture_index:
                captured = hidden

    def compute_final_norms(inputs_embeds, adarms_cond):
        outputs_embeds = []
        for i, hidden_states in enumerate(inputs_embeds):
            out_emb, _ = models[i].norm(hidden_states, cond=adarms_cond[i])
            outputs_embeds.append(out_emb)
        return outputs_embeds

    if use_gradient_checkpointing:
        outputs_embeds = torch.utils.checkpoint.checkpoint(
            compute_final_norms,
            inputs_embeds,
            adarms_cond,
            use_reentrant=False,
            preserve_rng_state=False,
        )
    else:
        outputs_embeds = compute_final_norms(inputs_embeds, adarms_cond)

    prefix_output = outputs_embeds[0]
    suffix_output = outputs_embeds[1]

    if hidden_capture is None:
        return [prefix_output, suffix_output], None
    if capture_index is None:
        return [prefix_output, suffix_output], None, torch.stack(stacked_capture, dim=1)
    if captured is None:
        raise ValueError(
            "hidden_capture.layer_index resolved to a layer that never ran: "
            f"{hidden_capture.layer_index}."
        )
    return [prefix_output, suffix_output], None, captured
