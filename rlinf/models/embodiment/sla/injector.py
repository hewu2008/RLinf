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

"""Worker-side glue that turns a batch's images into SLA target features.

Both the CFG worker and the SFT worker call :meth:`SlaBatchInjector.inject`
with the observation they already hold, and get back the ``align_targets`` and
``align_mask`` tensors to add to the model input. Feature extraction happens on
the rank's device through a single-slot async provider, so callers can submit
one micro-batch ahead of training.
"""

from __future__ import annotations

import torch

from rlinf.models.embodiment.sla.align_provider import AlignFeatures, AlignProvider
from rlinf.models.embodiment.sla.config import SLAConfig, image_hw
from rlinf.models.embodiment.sla.target_extractor import PATCH_SIZE


class SlaBatchInjector:
    """Compute SLA target features for observation batches on one rank.

    Args:
        config: The alignment configuration.
        device: Device hosting the frozen extractor.
    """

    def __init__(
        self,
        config: SLAConfig,
        *,
        device: torch.device | str | None = None,
        provider: AlignProvider | None = None,
    ) -> None:
        if not config.enabled:
            raise ValueError("SlaBatchInjector requires sla.enabled=True.")
        self.config = config
        self.provider = provider or AlignProvider(config, device=device)

    @staticmethod
    def reference_tokens(images: dict[str, torch.Tensor]) -> int:
        """Target token count: sum over cameras of ``H/14 * W/14``.

        RLinf resizes every camera to a square 224x224 before the model, so each
        camera contributes ``(224 // 14) ** 2 == 256`` tokens, matching SLA's
        ``sum((H//14)*(W//14))`` over the original images.
        """
        total = 0
        for image in images.values():
            height, width = image_hw(image)
            total += (height // PATCH_SIZE) * (width // PATCH_SIZE)
        return total

    def submit(self, images, image_masks=None) -> int:
        """Queue one micro-batch and return its reference token count."""
        reference_tokens = self.reference_tokens(images)
        self.provider.submit(images, image_masks, reference_tokens=reference_tokens)
        return reference_tokens

    def result(self) -> AlignFeatures:
        """Collect the queued micro-batch's features."""
        return self.provider.result()

    def inject(self, images, image_masks=None) -> tuple[torch.Tensor, torch.Tensor]:
        """Synchronously compute features for one micro-batch."""
        self.submit(images, image_masks)
        features = self.result()
        return features.targets, features.mask

    def close(self) -> None:
        self.provider.close()
