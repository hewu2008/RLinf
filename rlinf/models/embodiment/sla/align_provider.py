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

"""Single-slot async wrapper around the frozen feature extractor.

Mirrors ``AsyncAlignFeatureWorker`` from the SLA reference: submit the next
micro-batch while the current one trains, then collect the result. A single
background thread keeps the frozen model on one stream so the extractor and the
training forward never share a CUDA stream.
"""

from __future__ import annotations

import concurrent.futures
from typing import NamedTuple

import torch

from rlinf.models.embodiment.sla.config import SLAConfig
from rlinf.models.embodiment.sla.target_extractor import TargetFeatureExtractor


class AlignFeatures(NamedTuple):
    """Pooled target features and their validity mask."""

    targets: torch.Tensor
    mask: torch.Tensor


class AlignProvider:
    """Compute SLA target features off the training path.

    Args:
        config: The alignment configuration.
        device: Device that hosts the frozen extractor.
        extractor: Optional pre-built extractor, injected by tests.
    """

    def __init__(
        self,
        config: SLAConfig,
        *,
        device: torch.device | str | None = None,
        extractor: TargetFeatureExtractor | None = None,
    ) -> None:
        if not config.enabled:
            raise ValueError("AlignProvider requires sla.enabled=True.")
        self.config = config
        self.extractor = extractor or TargetFeatureExtractor(config, device=device)
        self.reference_tokens = None
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self.future: concurrent.futures.Future[AlignFeatures] | None = None

    def submit(
        self,
        images: dict[str, torch.Tensor],
        image_masks: dict[str, torch.Tensor] | None,
        *,
        reference_tokens: int,
    ) -> None:
        """Queue one micro-batch of observations for feature extraction."""
        if self.future is not None:
            raise RuntimeError("An align batch is already pending.")
        self.future = self.executor.submit(
            self.extractor, images, image_masks, reference_tokens=reference_tokens
        )

    def result(self) -> AlignFeatures:
        """Block on the pending batch and return its features."""
        if self.future is None:
            raise RuntimeError("No align batch is pending.")
        future, self.future = self.future, None
        targets, mask = future.result()
        return AlignFeatures(targets=targets, mask=mask)

    def close(self) -> None:
        self.executor.shutdown(wait=True)
