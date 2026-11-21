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

"""Spatial-Language-Action (SLA) alignment training support.

The numerical contract follows the JAX reference implementation in the SLA
project (``openpi/models/pi0_align.py`` and ``openpi/models/projectors.py``).
The frozen VGGT/OmniVGGT feature extractor was already a PyTorch component
there, so this package reuses that design directly.
"""

from rlinf.models.embodiment.sla.align_projector import AlignProjector
from rlinf.models.embodiment.sla.config import SLAConfig, image_hw, infer_target_model

__all__ = ["AlignProjector", "SLAConfig", "image_hw", "infer_target_model"]
