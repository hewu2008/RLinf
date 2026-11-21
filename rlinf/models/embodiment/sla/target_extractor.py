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

"""Frozen VGGT/OmniVGGT feature extractor for the SLA alignment loss.

This is a PyTorch port of ``TorchAlignFeatureExtractor`` from the SLA reference
(``openpi/training/align_utils.py``). Multi-GPU sharding, dlpack feature
transfer, and the offline feature cache are intentionally dropped: RLinf runs
one extractor per training rank on that rank's device and keeps the math the
same.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from rlinf.models.embodiment.sla.config import SLAConfig, infer_target_model

# Patch size shared by VGGT and OmniVGGT (DINOv2 ViT-L/14 stem).
PATCH_SIZE = 14
# VGGT resizes every camera to a 518x518 square.
_TARGET_RESOLUTION = 518
# Values written into the letterbox band by ``resize_with_pad`` in [-1, 1].
_PAD_FILL = -1.0


def letterbox_padding_mask(images: torch.Tensor) -> torch.Tensor:
    """Recover the ``resize_with_pad`` letterbox mask from padded images.

    ``resize_with_pad`` pads with a constant ``-1.0`` in ``[-1, 1]`` (black), so
    the pad band is the outermost contiguous run of all-``-1.0`` rows and
    columns. This reproduces the padding geometry the JAX pipeline obtains from
    an explicit ``image_padding_mask`` without threading a new field through the
    RLinf data pipeline.

    Args:
        images: ``[B, H, W, C]`` images in ``[-1, 1]``, already padded to a
            common resolution.

    Returns:
        ``[B, H, W]`` boolean mask, ``True`` on real pixels.
    """
    is_pad = (images == _PAD_FILL).all(dim=-1)  # [B, H, W]
    batch, height, width = is_pad.shape
    row_pad = is_pad.all(dim=-1)  # [B, H]
    col_pad = is_pad.all(dim=-2)  # [B, W]

    mask = torch.ones((batch, height, width), dtype=torch.bool, device=images.device)
    for b in range(batch):
        top = _leading_true(row_pad[b])
        bottom = _leading_true(row_pad[b].flip(0))
        left = _leading_true(col_pad[b])
        right = _leading_true(col_pad[b].flip(0))
        if top:
            mask[b, :top, :] = False
        if bottom:
            mask[b, height - bottom :, :] = False
        if left:
            mask[b, :, :left] = False
        if right:
            mask[b, :, width - right :] = False
    return mask


def _leading_true(flags: torch.Tensor) -> int:
    """Return the length of the leading run of ``True`` values."""
    false_positions = (~flags).nonzero(as_tuple=False)
    if false_positions.numel() == 0:
        return int(flags.numel())
    return int(false_positions[0, 0].item())


def _to_minus_one_one(image: torch.Tensor) -> torch.Tensor:
    """Coerce an image to float32 in ``[-1, 1]``.

    RLinf's OpenPI data pipeline already delivers ``[-1, 1]`` floats; the other
    ranges are accepted so the extractor is not silently wrong if a caller hands
    it ``uint8`` or ``[0, 1]`` frames.
    """
    if image.dtype == torch.uint8:
        return image.to(torch.float32) / 127.5 - 1.0
    image = image.to(torch.float32)
    max_value = float(image.max())
    if float(image.min()) >= 0.0 and max_value <= 1.0:
        return image * 2.0 - 1.0
    if max_value > 1.5:
        return image / 127.5 - 1.0
    return image


class TargetFeatureExtractor:
    """Run the frozen VGGT/OmniVGGT model and pool features to VLA tokens.

    Args:
        config: The alignment configuration.
        device: Device holding the frozen model.
        model: Optional pre-built frozen model, injected by tests. When omitted
            the extractor loads OmniVGGT/VGGT from ``vggt_weight_path``.
    """

    def __init__(
        self,
        config: SLAConfig,
        *,
        device: torch.device | str | None = None,
        model: torch.nn.Module | None = None,
    ) -> None:
        if not config.enabled:
            raise ValueError("TargetFeatureExtractor requires sla.enabled=True.")
        self.config = config
        self.target_model = infer_target_model(config)
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        if model is None:
            model = self._load_model()
        model = model.to(self.device)
        model.eval()
        for param in model.parameters():
            param.requires_grad = False
        self.model = model

    def _load_model(self) -> torch.nn.Module:
        checkpoint = self._checkpoint_path()
        if self.target_model == "omnivggt":
            from rlinf.models.embodiment.sla.omnivggt.models.omnivggt import (
                OmniVGGT,
            )

            model: torch.nn.Module = OmniVGGT(
                enable_camera=False,
                enable_point=False,
                enable_depth=False,
                pretrained_patch_embed=False,
            )
            from safetensors.torch import load_file

            model.load_state_dict(load_file(checkpoint), strict=False)
        else:
            from rlinf.models.embodiment.sla.vggt.models.vggt import VGGT

            model = VGGT(
                enable_camera=False,
                enable_point=False,
                enable_depth=False,
                enable_track=False,
                feature_only=True,
            )
            state_dict = torch.load(checkpoint, map_location="cpu")
            model.load_state_dict(state_dict, strict=False)
        return model

    def _checkpoint_path(self) -> str:
        filename = (
            "OmniVGGT.safetensors" if self.target_model == "omnivggt" else "model.pt"
        )
        path = os.path.join(self.config.vggt_weight_path, filename)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"SLA target weights not found: {path}. Point "
                "sla.vggt_weight_path at a directory containing "
                f"{filename}."
            )
        return path

    @torch.inference_mode()
    def __call__(
        self,
        images: dict[str, torch.Tensor],
        image_masks: dict[str, torch.Tensor] | None,
        *,
        reference_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract pooled target features and the alignment mask.

        Args:
            images: Camera name -> ``[B, H, W, C]`` images in ``[-1, 1]``.
            image_masks: Optional camera name -> ``[B]`` validity mask. Missing
                cameras are treated as always valid.
            reference_tokens: Number of target tokens after pooling
                (``per_image_tokens * num_cameras``).

        Returns:
            ``targets`` ``[B, reference_tokens, 2 * vggt_dim]`` in bf16 (or
            ``[B, layers, reference_tokens, ...]`` when target adapt layers are
            enabled) and ``align_mask`` ``[B, reference_tokens]`` bool.
        """
        chunk_size = self.config.align_feature_batch_size
        batch_size = next(iter(images.values())).shape[0]
        if chunk_size is None or chunk_size >= batch_size:
            return self._extract(images, image_masks, reference_tokens)

        target_chunks = []
        mask_chunks = []
        for start in range(0, batch_size, chunk_size):
            stop = min(start + chunk_size, batch_size)
            chunk_target, chunk_mask = self._extract(
                {k: v[start:stop] for k, v in images.items()},
                None
                if image_masks is None
                else {k: v[start:stop] for k, v in image_masks.items()},
                reference_tokens,
            )
            target_chunks.append(chunk_target)
            mask_chunks.append(chunk_mask)
        return torch.cat(target_chunks, dim=0), torch.cat(mask_chunks, dim=0)

    def _extract(
        self,
        images: dict[str, torch.Tensor],
        image_masks: dict[str, torch.Tensor] | None,
        reference_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from rlinf.models.embodiment.sla.vggt.heads.utils import custom_pooling
        from rlinf.models.embodiment.sla.vggt.utils.load_fn import (
            preprocess_images_from_openpi,
        )

        prepared, padding_masks, masks = self._prepare_images(images, image_masks)
        feature_layer = (
            None
            if self.config.vggt_adapt_layers_align
            else self.config.vggt_layers_align
        )

        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.device.type == "cuda",
        ):
            vggt_images = preprocess_images_from_openpi(prepared)
            features, patch_start_idx = self.model.aggregator(
                vggt_images, feature_layer=feature_layer
            )

        hidden = [feature[:, :, patch_start_idx:, :] for feature in features]

        height, width = vggt_images.shape[-2:]
        patch_h, patch_w = height // PATCH_SIZE, width // PATCH_SIZE
        reference = torch.zeros(
            (vggt_images.shape[0], reference_tokens, 1),
            dtype=hidden[0].dtype,
            device=self.device,
        )
        pooled = [
            custom_pooling(
                feature,
                (patch_h, patch_w),
                (height, width),
                reference,
                self.config.pooling_func,
                self.config.use_vggt_pe,
            )
            for feature in hidden
        ]
        if self.config.vggt_adapt_layers_align:
            target = torch.stack(pooled, dim=1)
        else:
            target = pooled[0].float()
        align_mask = self._make_align_mask(masks, padding_masks, reference_tokens)
        return target.to(torch.bfloat16), align_mask

    def _prepare_images(
        self,
        images: dict[str, torch.Tensor],
        image_masks: dict[str, torch.Tensor] | None,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        prepared = []
        padding_masks = []
        masks = []
        for key, image in images.items():
            image = torch.as_tensor(image, device=self.device)
            if image.ndim != 4:
                raise ValueError(
                    f"Expected image {key} to have shape [B,H,W,C], got "
                    f"{tuple(image.shape)}."
                )
            # Accept both BHWC (RLinf's pipeline) and BCHW.
            if image.shape[-1] > 4 and image.shape[1] <= 4:
                image = image.permute(0, 2, 3, 1)
            empty = not bool(torch.any(image))
            if empty:
                # Mirror the SLA extractor: a fully empty camera contributes no
                # signal, so feed white pixels and keep the mask all valid.
                image = torch.ones_like(image, dtype=torch.float32)
                padding_mask = torch.ones(
                    image.shape[:3], dtype=torch.bool, device=self.device
                )
            else:
                # Bring the image to [-1, 1] so the letterbox band reads as a
                # constant -1.0 regardless of the caller's range.
                image = _to_minus_one_one(image)
                padding_mask = letterbox_padding_mask(image)
                image = torch.clamp(image / 2.0 + 0.5, 0, 1)
            image[~padding_mask] = 1.0
            prepared.append(image.permute(0, 3, 1, 2).contiguous())
            padding_masks.append(padding_mask)
            if image_masks is not None and key in image_masks:
                mask = torch.as_tensor(image_masks[key], device=self.device).bool()
            else:
                mask = torch.ones(image.shape[0], dtype=torch.bool, device=self.device)
            masks.append(mask)
        return prepared, padding_masks, masks

    def _make_align_mask(
        self,
        img_masks: list[torch.Tensor],
        padding_masks: list[torch.Tensor],
        reference_tokens: int,
    ) -> torch.Tensor:
        tokens_per_img = reference_tokens // len(img_masks)
        mask = torch.repeat_interleave(
            torch.stack(img_masks, dim=1), repeats=tokens_per_img, dim=1
        )
        if self.config.ignore_img_padding_area:
            padding = torch.stack(padding_masks, dim=1)  # [B, N, H, W]
            target_size = padding.shape[-1] // PATCH_SIZE
            downsampled = (
                F.interpolate(
                    padding.float(), size=(target_size, target_size), mode="nearest"
                )
                .bool()
                .flatten(start_dim=1)
            )
            mask = mask & downsampled
        return mask
