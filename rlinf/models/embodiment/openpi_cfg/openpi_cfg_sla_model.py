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

"""CFG pi0.5 model with the SLA spatial alignment loss.

Subclasses ``OpenPi0ForCFGActionPrediction`` and overrides only three hooks: the
observation preprocessing (``sf_align=True``), the hidden-capture spec, and the
extra loss term. Flow matching, CFG guidance, and the subtask paths are inherited
untouched, so ``sla.enabled=false`` keeps the parent's behavior bit-for-bit.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import openpi.models.gemma as _gemma
import torch

from rlinf.models.embodiment.openpi.modules.gemma import HiddenCaptureSpec
from rlinf.models.embodiment.openpi_cfg.openpi_cfg_action_model import (
    OpenPi0Config,
    OpenPi0ForCFGActionPrediction,
)
from rlinf.models.embodiment.sla.align_projector import AlignProjector
from rlinf.models.embodiment.sla.config import image_hw
from rlinf.models.embodiment.sla.preprocess_pytorch import (
    preprocess_observation_pytorch,
)

if TYPE_CHECKING:
    from rlinf.models.embodiment.sla.config import SLAConfig


class OpenPi0ForCFGSLA(OpenPi0ForCFGActionPrediction):
    """``OpenPi0ForCFGActionPrediction`` plus an SLA alignment loss."""

    config: OpenPi0Config

    def __init__(self, config: OpenPi0Config) -> None:
        sla = config.sla
        if sla is None or not sla.enabled:
            raise ValueError(
                "OpenPi0ForCFGSLA requires actor.model.openpi.sla.enabled=true."
            )
        super().__init__(config)
        self.sla_config: SLAConfig = sla
        llm_dim = _gemma.get_config(config.paligemma_variant).width
        self.align_projector = AlignProjector(llm_dim, sla)
        # The projector is kept as one flat wrap unit so its dtype can follow the
        # bf16 backbone (the subtask_classifier precedent).
        for name, module in self.named_modules():
            path_parts = name.split(".")
            setattr(module, "_fsdp_wrap_name", path_parts[-1] if path_parts else name)

    def _preprocess_observation(self, observation, *, train=True):
        """Preprocess with geometric augmentation disabled, matching SLA JAX."""
        part_observation = preprocess_observation_pytorch(
            observation, train=train, sf_align=True
        )
        setattr(
            part_observation,
            "tokenized_positive_guidance_prompt",
            observation.tokenized_positive_guidance_prompt,
        )
        setattr(
            part_observation,
            "tokenized_positive_guidance_prompt_mask",
            observation.tokenized_positive_guidance_prompt_mask,
        )
        setattr(
            part_observation,
            "tokenized_negative_guidance_prompt",
            observation.tokenized_negative_guidance_prompt,
        )
        setattr(
            part_observation,
            "tokenized_negative_guidance_prompt_mask",
            observation.tokenized_negative_guidance_prompt_mask,
        )
        return (
            list(part_observation.images.values()),
            list(part_observation.image_masks.values()),
            part_observation.tokenized_prompt,
            part_observation.tokenized_prompt_mask,
            part_observation.tokenized_positive_guidance_prompt,
            part_observation.tokenized_positive_guidance_prompt_mask,
            part_observation.tokenized_negative_guidance_prompt,
            part_observation.tokenized_negative_guidance_prompt_mask,
            part_observation.state,
        )

    def _sla_hidden_capture_spec(self, images) -> HiddenCaptureSpec:
        """Capture expert-0's image tokens at the configured layer."""
        sla = self.sla_config
        image_token_count = sum(
            (height // 14) * (width // 14)
            for height, width in (image_hw(img) for img in images)
        )
        layer_index = None if sla.vla_adapt_layers_align else sla.vla_layers_align
        if layer_index is not None and layer_index < 0:
            depth = (
                self.paligemma_with_expert.paligemma.config.text_config.num_hidden_layers
            )
            layer_index = depth + layer_index
        return HiddenCaptureSpec(
            expert_index=0,
            layer_index=layer_index,
            token_count=image_token_count,
        )

    def _sla_extra_loss(
        self,
        data,
        prefix_out,
        captured_hidden,
        device,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Add ``align_loss_coeff * align_loss`` and log the raw alignment loss."""
        align_targets = data.get("align_targets")
        align_mask = data.get("align_mask")
        if align_targets is None or align_mask is None:
            raise ValueError(
                "SLA training requires 'align_targets' and 'align_mask' in the "
                "batch; the worker did not inject them."
            )
        if captured_hidden is None:
            raise RuntimeError(
                "SLA alignment loss is enabled but no hidden state was captured; "
                "check that the flow pass ran the dual-expert forward."
            )
        align_loss = self.align_projector(
            captured_hidden,
            align_targets.to(device),
            align_mask.to(device).bool(),
        )
        weighted = self.sla_config.align_loss_coeff * align_loss
        return weighted, {"align_loss": float(align_loss.detach().item())}
