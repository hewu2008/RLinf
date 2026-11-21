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

"""Configuration for the SLA spatial alignment loss.

The field names and defaults mirror ``TrainConfig`` in the SLA reference
project so a YAML block can be copied over with minimal translation. The JAX
alignment implementation is the semantic baseline; the three known differences
from the SLA PyTorch port are documented where they matter (the projector
structure, the hidden-state index, and the VLA augmentation policy).
"""

from __future__ import annotations

import dataclasses
from typing import Literal

AlignTargetModel = Literal["auto", "vggt", "omnivggt"]

_ALLOWED_TARGET_MODELS = ("auto", "vggt", "omnivggt")
_ALLOWED_POOLING = ("bilinear",)


def image_hw(image) -> tuple[int, int]:
    """Return ``(height, width)`` for a single 4D image in either layout.

    RLinf's pipeline mixes ``[B, H, W, C]`` and ``[B, C, H, W]`` depending on
    where the observation came from, so the spatial extent is taken from the two
    dims that are larger than the channel count.
    """
    channels_last = image.shape[-1] <= 4
    if channels_last:
        return int(image.shape[1]), int(image.shape[2])
    return int(image.shape[2]), int(image.shape[3])


@dataclasses.dataclass(frozen=True)
class SLAConfig:
    """Spatial alignment configuration carried on ``OpenPi0Config.sla``.

    ``enabled=False`` (or an absent ``sla`` block) leaves the pi0.5 forward path
    bit-for-bit unchanged: no projector is built, no hidden states are captured,
    and the worker does not run the feature extractor.

    Args:
        enabled: Master switch. When false every other field is ignored.
        align_target_model: ``auto`` infers the frozen model from the weight path.
        vggt_weight_path: Directory holding ``OmniVGGT.safetensors`` (or VGGT
            ``model.pt``). Absolute paths are recommended.
        vggt_dim: Feature width of the frozen target model (OmniVGGT/VGGT-L is
            1024).
        align_loss_coeff: Weight of the alignment loss added to the flow loss.
        vla_layers_align: Expert-0 transformer layer to read image tokens from.
            Negative values index from the end (``depth + value``); gemma_2b has
            depth 18, so ``-1`` is layer 17.
        vla_adapt_layers_align: Mix all captured layers with a per-layer sigmoid
            gate instead of reading a single layer.
        vggt_layers_align: Target layer to pool. ``-1`` is the last VGGT layer.
        vggt_adapt_layers_align: Stack every target layer and mix them with a
            sigmoid gate.
        pooling_func: Resampling mode for the target features; only ``bilinear``
            is implemented.
        use_vggt_pe: Add the UV sinusoidal positional embedding before pooling.
        use_vlm_norm: LayerNorm the VLA hidden states before the projector.
        iSF_zscore: Z-score the target features along the spatial axis.
        ignore_img_padding_area: Drop target tokens that fall in the letterbox
            padding introduced by ``resize_with_pad``.
        align_feature_batch_size: Chunk size when running the frozen extractor to
            bound its activation memory.
    """

    enabled: bool = False
    align_target_model: AlignTargetModel = "omnivggt"
    vggt_weight_path: str = ""
    vggt_dim: int = 1024
    align_loss_coeff: float = 0.5
    vla_layers_align: int = 12
    vla_adapt_layers_align: bool = False
    vggt_layers_align: int = -1
    vggt_adapt_layers_align: bool = False
    pooling_func: str = "bilinear"
    use_vggt_pe: bool = True
    use_vlm_norm: bool = True
    iSF_zscore: bool = False
    ignore_img_padding_area: bool = True
    align_feature_batch_size: int | None = 16

    def __post_init__(self) -> None:
        if self.align_target_model not in _ALLOWED_TARGET_MODELS:
            raise ValueError(
                "align_target_model must be one of "
                f"{_ALLOWED_TARGET_MODELS}, got {self.align_target_model!r}."
            )
        if self.pooling_func not in _ALLOWED_POOLING:
            raise ValueError(
                f"pooling_func must be one of {_ALLOWED_POOLING}, got "
                f"{self.pooling_func!r}."
            )
        if self.enabled:
            if not self.vggt_weight_path:
                raise ValueError(
                    "sla.enabled is true but vggt_weight_path is empty; point it "
                    "at the frozen OmniVGGT/VGGT weights."
                )
            if self.align_loss_coeff <= 0:
                raise ValueError(
                    "sla.enabled is true but align_loss_coeff must be positive, "
                    f"got {self.align_loss_coeff}."
                )
            if self.align_feature_batch_size is not None and (
                self.align_feature_batch_size <= 0
            ):
                raise ValueError(
                    "align_feature_batch_size must be positive or None, got "
                    f"{self.align_feature_batch_size}."
                )


def infer_target_model(config: SLAConfig) -> Literal["vggt", "omnivggt"]:
    """Resolve the frozen feature model from the configured target and path.

    Mirrors ``infer_target_model`` in the SLA reference: an explicit ``vggt`` or
    ``omnivggt`` wins, otherwise ``auto`` decides from the weight path.

    Args:
        config: The alignment configuration.

    Returns:
        ``"vggt"`` or ``"omnivggt"``.
    """
    target = config.align_target_model
    weight_path = config.vggt_weight_path.lower()
    if target in ("vggt", "omnivggt"):
        return target
    if "omnivggt" in weight_path:
        return "omnivggt"
    if "vggt" in weight_path:
        return "vggt"
    raise ValueError(
        "align_target_model='auto' could not infer the model from "
        f"vggt_weight_path={config.vggt_weight_path!r}; include 'vggt' or "
        "'omnivggt' in the path or set align_target_model explicitly."
    )
