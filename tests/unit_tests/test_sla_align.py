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

"""SLA alignment loss: projector, mask geometry, and hidden capture.

The frozen OmniVGGT forward needs multi-gigabyte weights and is exercised by the
SLA e2e run, so these tests cover the pure pieces: the projector math against a
hand-written reference, the letterbox mask geometry, the per-camera token
counts, and the in-tree Gemma capture point. Everything runs on CPU.
"""

from __future__ import annotations

import pytest
import torch

from rlinf.models.embodiment.sla.align_projector import AlignProjector
from rlinf.models.embodiment.sla.config import SLAConfig, infer_target_model
from rlinf.models.embodiment.sla.injector import SlaBatchInjector
from rlinf.models.embodiment.sla.target_extractor import (
    TargetFeatureExtractor,
    letterbox_padding_mask,
)


def _enabled_config(**overrides) -> SLAConfig:
    base = {
        "enabled": True,
        "vggt_weight_path": "/tmp/omnivggt",
        "vggt_dim": 8,
    }
    base.update(overrides)
    return SLAConfig(**base)


def _reference_align_loss(projector: AlignProjector, llm, target, mask):
    import torch.nn.functional as F

    x = projector.vlm_norm(llm) if projector.vlm_norm is not None else llm
    x = F.gelu(projector.fc1(x))
    x = projector.fc2(x)
    x = x.float()
    target = target.float()
    x = x / torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_min(1e-6)
    target = target / torch.linalg.vector_norm(target, dim=-1, keepdim=True).clamp_min(
        1e-6
    )
    per_token = 1.0 - (x * target).sum(dim=-1)
    mask = mask.float()
    denom = mask.sum(dim=-1).clamp_min(1.0)
    return ((per_token * mask).sum(dim=-1) / denom).mean()


def test_projector_matches_reference_and_mask_normalization():
    torch.manual_seed(0)
    config = _enabled_config()
    projector = AlignProjector(llm_dim=32, config=config).float()
    batch, seq = 2, 6
    llm = torch.randn(batch, seq, 32)
    target = torch.randn(batch, seq, 2 * config.vggt_dim)
    mask = torch.ones(batch, seq, dtype=torch.bool)
    mask[0, 3:] = False

    got = projector(llm, target, mask)
    expected = _reference_align_loss(projector, llm, target, mask)
    assert torch.allclose(got, expected, atol=1e-6)
    assert torch.isfinite(got)


def test_projector_empty_mask_returns_zero():
    config = _enabled_config()
    projector = AlignProjector(llm_dim=16, config=config).float()
    llm = torch.randn(2, 5, 16)
    target = torch.randn(2, 5, 2 * config.vggt_dim)
    empty = torch.zeros(2, 5, dtype=torch.bool)
    assert projector(llm, target, empty).item() == 0.0


def test_projector_adapt_layers_path():
    config = _enabled_config(vla_adapt_layers_align=True, vggt_adapt_layers_align=True)
    projector = AlignProjector(llm_dim=16, config=config).float()
    layers, batch, seq = 3, 2, 4
    llm = torch.randn(batch, layers, seq, 16)
    target = torch.randn(batch, layers, seq, 2 * config.vggt_dim)
    mask = torch.ones(batch, seq, dtype=torch.bool)
    loss = projector(llm, target, mask)
    assert torch.isfinite(loss)


def test_letterbox_padding_mask_recovers_pad_band():
    # 224x224 canvas, a 180x224 real region centred with 22 rows of pad on each
    # side; resize_with_pad writes -1.0 into the band.
    image = torch.zeros(1, 224, 224, 3)
    image[:, :22, :, :] = -1.0
    image[:, 202:, :, :] = -1.0
    mask = letterbox_padding_mask(image)
    assert mask.shape == (1, 224, 224)
    assert not mask[0, :22, :].any()
    assert not mask[0, 202:, :].any()
    assert mask[0, 22:202, :].all()


def test_letterbox_padding_mask_full_image_is_all_valid():
    image = torch.zeros(1, 224, 224, 3)
    mask = letterbox_padding_mask(image)
    assert mask.all()


def test_reference_tokens_is_256_per_square_camera():
    images = {
        "base_0_rgb": torch.zeros(2, 224, 224, 3),
        "left_wrist_0_rgb": torch.zeros(2, 224, 224, 3),
    }
    assert SlaBatchInjector.reference_tokens(images) == 256 * 2


def test_infer_target_model_auto_and_explicit():
    auto = _enabled_config(align_target_model="auto", vggt_weight_path="a/omnivggt")
    assert infer_target_model(auto) == "omnivggt"
    auto_vggt = _enabled_config(align_target_model="auto", vggt_weight_path="a/vggt")
    assert infer_target_model(auto_vggt) == "vggt"
    explicit = _enabled_config(align_target_model="vggt", vggt_weight_path="a/omnivggt")
    assert infer_target_model(explicit) == "vggt"


def test_config_rejects_bad_values():
    with pytest.raises(ValueError):
        SLAConfig(enabled=True, vggt_weight_path="", vggt_dim=8)
    with pytest.raises(ValueError):
        SLAConfig(enabled=True, vggt_weight_path="x", pooling_func="nearest")
    with pytest.raises(ValueError):
        SLAConfig(align_target_model="bogus")


def test_config_disabled_skips_validation():
    # A disabled block tolerates empty paths so an unused YAML block is inert.
    config = SLAConfig(enabled=False, vggt_weight_path="")
    assert config.enabled is False


class _FakeAggregator(torch.nn.Module):
    """Return a fixed feature list so the extractor's pooling is testable."""

    def __init__(self, num_cameras: int, tokens: int, dim: int):
        super().__init__()
        self.num_cameras = num_cameras
        self.tokens = tokens
        self.dim = dim
        self.patch_start_idx = 5

    def forward(self, images, feature_layer=None):
        batch = images.shape[0]
        # Include the 5 camera/register prefix tokens that the extractor strips.
        feature = torch.ones(batch, self.num_cameras, self.tokens + 5, self.dim)
        return [feature], self.patch_start_idx


class _FakeModel(torch.nn.Module):
    def __init__(self, aggregator):
        super().__init__()
        self.aggregator = aggregator


def test_extractor_shapes_and_mask_through_fake_model():
    config = _enabled_config(vggt_dim=1024, ignore_img_padding_area=False)
    num_cameras = 2
    model = _FakeModel(
        _FakeAggregator(
            num_cameras=num_cameras, tokens=37 * 37, dim=2 * config.vggt_dim
        )
    )
    extractor = TargetFeatureExtractor(config, device="cpu", model=model)
    images = {
        "base_0_rgb": torch.zeros(2, 224, 224, 3),
        "left_wrist_0_rgb": torch.zeros(2, 224, 224, 3),
    }
    reference_tokens = 256 * num_cameras
    targets, mask = extractor(images, None, reference_tokens=reference_tokens)
    assert targets.shape == (2, reference_tokens, 2 * config.vggt_dim)
    assert targets.dtype == torch.bfloat16
    assert mask.shape == (2, reference_tokens)
    assert mask.all()


def test_extractor_ignores_letterbox_padding_tokens():
    config = _enabled_config(vggt_dim=1024, ignore_img_padding_area=True)
    model = _FakeModel(
        _FakeAggregator(num_cameras=1, tokens=37 * 37, dim=2 * config.vggt_dim)
    )
    extractor = TargetFeatureExtractor(config, device="cpu", model=model)
    # A half-height letterboxed image in [-1, 1]: top and bottom rows are pad.
    image = torch.zeros(1, 224, 224, 3)
    image[:, :56, :, :] = -1.0
    image[:, 168:, :, :] = -1.0
    _, mask = extractor({"base_0_rgb": image}, None, reference_tokens=256)
    assert mask.shape == (1, 256)
    # The pad rows must drop some tokens, but not all of them.
    assert not mask.all()
    assert mask.any()


def test_extractor_accepts_zero_one_image_range():
    config = _enabled_config(vggt_dim=1024, ignore_img_padding_area=False)
    model = _FakeModel(
        _FakeAggregator(num_cameras=1, tokens=37 * 37, dim=2 * config.vggt_dim)
    )
    extractor = TargetFeatureExtractor(config, device="cpu", model=model)
    image = torch.full((1, 224, 224, 3), 0.5)
    targets, mask = extractor({"base_0_rgb": image}, None, reference_tokens=256)
    assert targets.shape == (1, 256, 2 * config.vggt_dim)
    assert mask.all()


def test_gemma_hidden_capture_matches_manual_forward():
    from rlinf.models.embodiment.openpi.modules import gemma

    torch.manual_seed(0)
    cfg = gemma.Config(
        width=16, depth=2, mlp_dim=32, num_heads=2, num_kv_heads=1, head_dim=8
    )
    module = gemma.Module(
        [cfg], embed_dtype="float32", use_gradient_checkpointing=False
    ).eval()

    batch, seq = 2, 7
    x = torch.randn(batch, seq, 16)
    mask = torch.ones(batch, seq, seq, dtype=torch.bool)
    positions = torch.arange(seq)[None].expand(batch, -1)

    with torch.no_grad():
        default_out = module([x], positions, mask)
        spec = gemma.HiddenCaptureSpec(expert_index=0, layer_index=0, token_count=3)
        captured_out = module([x], positions, mask, hidden_capture=spec)

    # The default path is unchanged by the extra capture argument plumbing.
    assert len(default_out) == 2
    assert torch.allclose(default_out[0][0], captured_out[0][0], atol=1e-6)
    assert captured_out[2].shape == (batch, 3, 16)

    # The captured tensor is exactly block 0's post-FFN residual output.
    xs = [x.to(module.embed_dtype)]
    with torch.no_grad():
        for i, layer in enumerate(module.layers):
            xs, _ = layer(xs, None, positions, mask.unsqueeze(1), [None], False, True)
            if i == 0:
                expected = xs[0][:, :3, :].clone()
    assert torch.allclose(captured_out[2], expected, atol=1e-6)


def test_gemma_hidden_capture_negative_index_is_last_layer():
    from rlinf.models.embodiment.openpi.modules import gemma

    torch.manual_seed(0)
    cfg = gemma.Config(
        width=16, depth=3, mlp_dim=32, num_heads=2, num_kv_heads=1, head_dim=8
    )
    module = gemma.Module(
        [cfg], embed_dtype="float32", use_gradient_checkpointing=False
    ).eval()
    batch, seq = 1, 5
    x = torch.randn(batch, seq, 16)
    mask = torch.ones(batch, seq, seq, dtype=torch.bool)
    positions = torch.arange(seq)[None].expand(batch, -1)
    spec = gemma.HiddenCaptureSpec(expert_index=0, layer_index=-1, token_count=None)
    with torch.no_grad():
        _, _, captured = module([x], positions, mask, hidden_capture=spec)
    assert captured.shape == (batch, seq, 16)


def _build_tiny_paligemma():
    pytest.importorskip("transformers")
    gemma_pytorch = pytest.importorskip("openpi.models_pytorch.gemma_pytorch")

    class _Cfg:
        width = 32
        mlp_dim = 64
        num_heads = 8
        head_dim = 4
        depth = 2
        num_kv_heads = 1

    torch.manual_seed(0)
    model = gemma_pytorch.PaliGemmaWithExpertModel(
        _Cfg(), _Cfg(), use_adarms=[False, True], precision="float32"
    ).eval()
    return model


def test_dual_expert_forward_matches_wheel_and_captures():
    """The fused loop must reproduce the wheel exactly, capture included."""
    model = _build_tiny_paligemma()
    from rlinf.models.embodiment.sla.dual_expert_forward import (
        HiddenCaptureSpec,
        dual_expert_forward,
    )

    batch, prefix_len, suffix_len = 1, 5, 3
    prefix = torch.randn(batch, prefix_len, 32)
    suffix = torch.randn(batch, suffix_len, 32)
    cond = torch.randn(batch, 32)
    total = prefix_len + suffix_len
    att = torch.zeros(batch, total, total)
    for i in range(total):
        att[:, i, : i + 1] = 1
    att4 = torch.where(att[:, None, :, :].bool(), 0.0, -2.3819763e38)
    positions = torch.arange(total)[None].expand(batch, -1)
    kwargs = {
        "attention_mask": att4,
        "position_ids": positions,
        "past_key_values": None,
        "inputs_embeds": [prefix, suffix],
        "use_cache": False,
        "adarms_cond": [None, cond],
    }

    with torch.no_grad():
        wheel_out, _ = model.forward(**kwargs)
        plain_out, _ = dual_expert_forward(model, **kwargs)
        spec = HiddenCaptureSpec(layer_index=0, token_count=4)
        captured_out = dual_expert_forward(model, hidden_capture=spec, **kwargs)

    assert torch.allclose(wheel_out[0], plain_out[0], atol=1e-5)
    assert torch.allclose(wheel_out[1], plain_out[1], atol=1e-5)
    assert captured_out[2].shape == (batch, 4, 32)
    assert torch.allclose(wheel_out[0], captured_out[0][0], atol=1e-5)
