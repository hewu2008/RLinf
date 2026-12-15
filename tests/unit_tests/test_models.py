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

"""Model registration, embeddings, inference adapters, and reward helpers."""

from __future__ import annotations

import asyncio
import dataclasses
import importlib.util
import inspect
import logging
import math
import os
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from rlinf.algorithms.losses import compute_ppo_critic_loss
from rlinf.config import SupportedModel, validate_embodied_cfg
from rlinf.hybrid_engines.fsdp.utils import get_fsdp_wrap_policy
from rlinf.models import get_model, register_model
from rlinf.models.embodiment.modules.rlt_token_transformer import (
    RLTTokenTransformer,
)
from rlinf.models.embodiment.openpi.apxinf_adapter import (
    OpenPIApxInfAdapter,
    _active_token_ids,
)
from rlinf.models.embodiment.openpi.modules.model import IMAGE_KEYS, Observation
from rlinf.models.embodiment.openpi.modules.subtask import (
    SubtaskClassifier,
    subtask_class_loss,
    subtask_cue_hidden,
)
from rlinf.models.embodiment.openpi.pi0 import Pi0, euler_denoise_loop, make_attn_mask
from rlinf.models.embodiment.openpi.sampling import rl_sampler
from rlinf.models.embodiment.openpi.sampling.rtc_guidance import (
    RTCGuidanceContext,
    rtc_denoise_loop,
    rtc_guidance_scale,
    sample_actions_with_rtc_guidance,
)
from rlinf.models.embodiment.openpi.tasks.eval import (
    Pi0Eval,
    _resolve_subtask_mode,
    advantage_prompts,
    stabilize_subtask_class,
)
from rlinf.models.embodiment.openpi.transforms.subtask import (
    SubtaskFromIndex,
    SubtaskPaligemmaTokenizer,
    TokenizePi05SubtaskGuidanceInputs,
    TokenizePi05SubtaskInputs,
    load_subtask_table,
    load_subtasks,
)
from rlinf.models.embodiment.openpi_cfg import _freeze_except_subtask_classifier
from rlinf.models.embodiment.openpi_cfg.openpi_cfg_action_model import (
    OpenPi0Config,
    OpenPi0ForCFGActionPrediction,
)
from rlinf.scheduler import Worker
from rlinf.utils.env_helpers import HistoryManager
from rlinf.utils.env_helpers.delay_sampler import (
    ConstantDelaySampler,
    DelaySampler,
    ExponentialDelaySampler,
    GaussianDelaySampler,
    UniformDelaySampler,
)
from rlinf.workers.rollout.phyai import phyai_rollout_worker
from rlinf.workers.rollout.phyai.phyai_rollout_worker import PhyAIRolloutWorker


class _DummyModel:
    def __init__(self):
        self.device = None

    def to(self, device):
        self.device = device
        return self


class _DummyBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(4, 4)


class _DummyFSDPModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.block = _DummyBlock()
        self.head = torch.nn.Linear(4, 2)
        self.head._fsdp_wrap_name = "custom_head"


def test_custom_model_registration_smoke():
    model_type = f"custom_model_smoke_{int(time.time() * 1000)}"
    received = {"torch_dtype": None}

    def _builder(cfg, torch_dtype):
        received["torch_dtype"] = torch_dtype
        return _DummyModel()

    register_model(model_type, _builder, category="embodied")

    supported_model = SupportedModel(model_type)
    assert supported_model.value == model_type

    cfg = OmegaConf.create(
        {
            "model_type": model_type,
            "precision": "fp32",
            "is_lora": False,
        }
    )
    model = get_model(cfg)

    assert isinstance(model, _DummyModel)
    assert received["torch_dtype"] == torch.float32


def test_custom_model_registration_with_fsdp_wrap_policy():
    model_type = f"custom_model_fsdp_{int(time.time() * 1000)}"

    def _builder(cfg, torch_dtype):
        return _DummyFSDPModel()

    register_model(
        model_type,
        _builder,
        category="embodied",
    )

    cfg = OmegaConf.create(
        {
            "model_type": model_type,
            "precision": "fp32",
            "is_lora": False,
        }
    )
    fsdp_cfg = OmegaConf.create(
        {
            "wrap_policy": {
                "transformer_layer_cls_to_wrap": ["_DummyBlock"],
                "module_classes_to_wrap": ["_DummyBlock"],
                "no_split_names": ["custom_head"],
            },
            "use_orig_params": True,
        }
    )
    model = get_model(cfg)
    wrap_policy = get_fsdp_wrap_policy(
        module=model,
        config=fsdp_cfg,
        is_lora=False,
        model_type=model_type,
    )

    assert wrap_policy is not None
    assert wrap_policy(module=model.block, recurse=False, nonwrapped_numel=0)
    assert wrap_policy(module=model.head, recurse=False, nonwrapped_numel=0)


def _make_model(*, prefix_seq_len: int = 5) -> RLTTokenTransformer:
    torch.manual_seed(0)
    return RLTTokenTransformer(
        input_dim=8,
        embed_dim=8,
        prefix_seq_len=prefix_seq_len,
        num_layers=1,
        num_heads=2,
        dropout_rate=0.0,
    )


def test_decoder_causal_mask_blocks_future_teacher_targets():
    model = _make_model()
    model.eval()
    rl_tokens = torch.randn(1, 1, model.embed_dim)
    targets = torch.randn(1, model.prefix_seq_len, model.input_dim)

    changed_targets = targets.clone()
    changed_targets[:, 2:] += 100.0

    original_output = model.decode(rl_tokens, targets)
    changed_output = model.decode(rl_tokens, changed_targets)

    # target[2:] enters decoder positions 3+, so positions 0..2 must not
    # change when causal attention prevents access to future positions.
    torch.testing.assert_close(
        original_output[:, :3],
        changed_output[:, :3],
        rtol=1e-6,
        atol=1e-6,
    )
    assert not torch.allclose(original_output[:, 3:], changed_output[:, 3:])


def test_loss_masks_trailing_padding():
    model = _make_model(prefix_seq_len=4)
    model.eval()
    prefix_embs = torch.randn(2, 4, model.input_dim)
    mask = torch.tensor(
        [
            [True, True, False, False],
            [True, True, True, False],
        ]
    )

    loss, _ = model.loss(prefix_embs, mask)
    reconstructed, _ = model.reconstruct(prefix_embs, mask)
    valid = mask.unsqueeze(-1).to(dtype=torch.float32)
    expected_loss = (
        torch.square(reconstructed.float() - prefix_embs.float()) * valid
    ).sum() / (valid.sum() * model.input_dim)
    torch.testing.assert_close(loss, expected_loss)

    changed_padding = prefix_embs.clone()
    changed_padding[~mask] += 1000.0
    changed_loss, _ = model.loss(changed_padding, mask)
    torch.testing.assert_close(loss, changed_loss, rtol=1e-5, atol=1e-5)


def test_reconstruct_output_shape_matches_prefix_embeddings():
    model = _make_model(prefix_seq_len=4)
    prefix_embs = torch.randn(3, 4, model.input_dim)

    reconstructed, _ = model.reconstruct(prefix_embs)

    assert reconstructed.shape == prefix_embs.shape


def test_reconstruct_detaches_targets_but_trains_encoder_and_decoder():
    model = _make_model(prefix_seq_len=4)
    prefix_embs = torch.randn(2, 4, model.input_dim, requires_grad=True)

    loss, _ = model.loss(prefix_embs)
    loss.backward()

    assert prefix_embs.grad is None
    encoder_grad_norm = sum(
        parameter.grad.abs().sum().item()
        for parameter in model.encoder.parameters()
        if parameter.grad is not None
    )
    decoder_grad_norm = sum(
        parameter.grad.abs().sum().item()
        for parameter in model.decoder.parameters()
        if parameter.grad is not None
    )
    assert encoder_grad_norm > 0
    assert decoder_grad_norm > 0


class _FakeValueExpert:
    def __init__(self, image_emb, lang_emb):
        self.image_emb = image_emb
        self.lang_emb = lang_emb

    def embed_image(self, image):
        return self.image_emb.to(device=image.device)

    def embed_language_tokens(self, tokens):
        return self.lang_emb.to(device=tokens.device)


def _load_value_critic_model(monkeypatch):
    value_model_dir = (
        Path(__file__).resolve().parents[2]
        / "rlinf/models/embodiment/value_model/recap"
    )
    package_name = "value_model_under_test"
    package = ModuleType(package_name)
    package.__path__ = [str(value_model_dir)]
    monkeypatch.setitem(sys.modules, package_name, package)

    module_name = f"{package_name}.modeling_critic"
    spec = importlib.util.spec_from_file_location(
        module_name,
        value_model_dir / "modeling_critic.py",
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)
    return module.ValueCriticModel


def test_value_model_does_not_rescale_gemma3_language_embeddings(monkeypatch):
    """Gemma3 embed_tokens already applies sqrt(hidden_size) internally."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("transformers.Gemma3ForCausalLM")

    ValueCriticModel = _load_value_critic_model(monkeypatch)

    hidden_size = 4
    image_emb = torch.zeros(1, 2, hidden_size)
    lang_emb = torch.arange(12, dtype=torch.float32).reshape(1, 3, hidden_size)

    model = SimpleNamespace(
        gradient_checkpointing_enabled=False,
        training=False,
        value_expert=_FakeValueExpert(image_emb=image_emb, lang_emb=lang_emb),
        _apply_checkpoint=lambda func, *args: func(*args),
    )

    prefix_embs, prefix_pad_masks = ValueCriticModel.embed_prefix(
        model,
        images=[torch.empty(1, 3, 8, 8)],
        img_masks=[torch.tensor([True])],
        lang_tokens=torch.tensor([[1, 2, 3]]),
        lang_masks=torch.tensor([[True, True, False]]),
    )

    torch.testing.assert_close(prefix_embs[:, 2:], lang_emb)
    torch.testing.assert_close(
        prefix_pad_masks,
        torch.tensor([[True, True, True, True, False]]),
    )


_STARVLA_UTILS_DIR = (
    Path(__file__).resolve().parents[2] / "rlinf/models/embodiment/starvla/utils"
)
_FRANKA_ACTION_STATS = {
    "q01": [-0.5] * 7,
    "q99": [0.5] * 7,
    "min": [-1.0] * 7,
    "max": [1.0] * 7,
    "mask": [True] * 6 + [False],
}


def _load_starvla_util(name: str) -> ModuleType:
    # The starvla package __init__ imports starVLA, which only its venv has.
    spec = importlib.util.spec_from_file_location(
        f"starvla_{name}_under_test", _STARVLA_UTILS_DIR / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(("source", "bound"), [("q01q99", 0.5), ("minmax", 1.0)])
def test_starvla_action_stats_follow_the_configured_source(source, bound):
    action_space = _load_starvla_util("action_space")
    model = SimpleNamespace(norm_stats={"franka": {"action": _FRANKA_ACTION_STATS}})

    stats = action_space.resolve_action_norm_stats(
        model, "franka", action_dim=7, action_stats_source=source
    )

    np.testing.assert_array_equal(stats["q99"], [bound] * 7)
    np.testing.assert_array_equal(stats["q01"], [-bound] * 7)
    np.testing.assert_array_equal(stats["mask"], [True] * 6 + [False])


def test_starvla_action_stats_name_the_available_keys_for_an_unknown_key():
    action_space = _load_starvla_util("action_space")
    model = SimpleNamespace(norm_stats={"franka": {"action": _FRANKA_ACTION_STATS}})

    with pytest.raises(RuntimeError, match=r"available keys: \['franka'\]"):
        action_space.resolve_action_norm_stats(model, "libero_spatial", action_dim=7)


def test_starvla_action_stats_require_a_norm_stats_mapping():
    action_space = _load_starvla_util("action_space")

    with pytest.raises(RuntimeError, match="no usable 'norm_stats' mapping"):
        action_space.resolve_action_norm_stats(
            SimpleNamespace(norm_stats=None), "franka", action_dim=7
        )


def test_starvla_env_actions_keep_their_shape_and_map_the_libero_gripper(monkeypatch):
    action_space = _load_starvla_util("action_space")
    received_shapes = []

    def unnormalize_actions(actions, action_norm_stats):
        received_shapes.append(actions.shape)
        return actions

    tools = ModuleType("starVLA.model.tools")
    tools.FrameworkTools = SimpleNamespace(unnormalize_actions=unnormalize_actions)
    monkeypatch.setitem(sys.modules, "starVLA.model.tools", tools)

    normalized = np.zeros((2, 3, 7), dtype=np.float32)
    normalized[..., 0] = 0.25
    normalized[0, :, 6] = 1.0
    stats = {"q99": np.ones(7), "q01": -np.ones(7), "mask": np.ones(7, dtype=bool)}

    env_actions = action_space.unnormalize_actions_for_env(
        normalized, stats, policy_setup="libero"
    )

    # starVLA unnormalizes [T, action_dim]; the chunk layout comes back intact.
    assert received_shapes == [(6, 7)]
    assert env_actions.shape == (2, 3, 7)
    np.testing.assert_array_equal(env_actions[..., 0], 0.25)
    # LIBERO wants the 0/1 gripper as -1 (open) / +1 (closed).
    np.testing.assert_array_equal(env_actions[0, :, 6], -1.0)
    np.testing.assert_array_equal(env_actions[1, :, 6], 1.0)


def test_starvla_autocast_targets_the_worker_accelerator(monkeypatch):
    accelerator = _load_starvla_util("accelerator")
    # CPU stands in for a non-CUDA accelerator such as an Ascend NPU.
    monkeypatch.setattr(Worker, "torch_device_type", "cpu")

    with accelerator.accelerator_autocast(torch.bfloat16):
        assert torch.is_autocast_enabled("cpu")
        assert torch.get_autocast_dtype("cpu") == torch.bfloat16


def test_starvla_autocast_is_a_noop_without_an_accelerator(monkeypatch):
    accelerator = _load_starvla_util("accelerator")
    monkeypatch.setattr(Worker, "torch_device_type", None)

    with accelerator.accelerator_autocast(torch.bfloat16):
        assert not torch.is_autocast_enabled("cpu")
        assert not torch.is_autocast_enabled("cuda")


def test_starvla_gaussian_is_float32_and_keeps_the_gradient_path():
    accelerator = _load_starvla_util("accelerator")
    mean = torch.zeros(2, 3, dtype=torch.bfloat16, requires_grad=True)
    log_std = torch.nn.Parameter(torch.zeros(3))

    dist = accelerator.build_gaussian(mean, log_std.exp())
    sample = dist.rsample()

    assert dist.loc.dtype == dist.scale.dtype == sample.dtype == torch.float32
    dist.log_prob(sample.detach()).sum().backward()
    assert mean.grad is not None and mean.grad.dtype == torch.bfloat16
    assert log_std.grad is not None


class _QwenVisionPatchEmbed(torch.nn.Module):
    """Shape contract of Qwen2.5-VL PatchEmbed: Conv3d kernel == stride."""

    def __init__(self, in_channels=3, temporal=2, patch=4, embed_dim=8):
        super().__init__()
        self.in_channels = in_channels
        self.temporal_patch_size = temporal
        self.patch_size = patch
        kernel = (temporal, patch, patch)
        self.proj = torch.nn.Conv3d(
            in_channels, embed_dim, kernel_size=kernel, stride=kernel, bias=False
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states.view(
            -1,
            self.in_channels,
            self.temporal_patch_size,
            self.patch_size,
            self.patch_size,
        )
        hidden_states = self.proj(hidden_states.to(self.proj.weight.dtype))
        return hidden_states.view(-1, self.proj.out_channels)


def test_qwen_vl_linear_patch_embed_matches_conv3d_and_backprops():
    from rlinf.models.embodiment.qwen_vl_linear_patch_embed import (
        _linear_patch_embed_forward,
    )

    torch.manual_seed(0)
    module = _QwenVisionPatchEmbed()
    patches = torch.randn(5, 3 * 2 * 4 * 4, requires_grad=True)

    conv_out = module(patches)
    linear_out = _linear_patch_embed_forward(module, patches)
    torch.testing.assert_close(linear_out, conv_out, rtol=1e-5, atol=1e-5)

    linear_out.sum().backward()
    assert module.proj.weight.grad is not None
    assert patches.grad is not None


def test_qwen_vl_linear_patch_embed_is_rebound_on_npu(monkeypatch):
    from rlinf.models.embodiment.qwen_vl_linear_patch_embed import (
        _linear_patch_embed_forward,
        patch_vision_patch_embed,
    )
    from rlinf.scheduler import AcceleratorType

    monkeypatch.setattr(Worker, "accelerator_type", AcceleratorType.NPU)
    model = torch.nn.Sequential(_QwenVisionPatchEmbed())
    original_forward = model[0].forward

    assert patch_vision_patch_embed(model) == 1
    assert model[0].forward.__func__ is _linear_patch_embed_forward
    assert original_forward.__func__ is not _linear_patch_embed_forward


def test_qwen_vl_linear_patch_embed_is_left_alone_on_nvidia(monkeypatch):
    from rlinf.models.embodiment.qwen_vl_linear_patch_embed import (
        patch_vision_patch_embed,
    )
    from rlinf.scheduler import AcceleratorType

    monkeypatch.setattr(Worker, "accelerator_type", AcceleratorType.NV_GPU)
    model = torch.nn.Sequential(_QwenVisionPatchEmbed())

    assert patch_vision_patch_embed(model) == 0
    assert model[0].forward.__func__ is _QwenVisionPatchEmbed.forward


_WAN_NPU_PATCHES = "rlinf.envs.sim.world_model.backend.npu_patches"


@pytest.fixture
def wan_dit(monkeypatch):
    """diffsynth's Wan DiT module, whose operators the NPU patches rebind."""
    from rlinf.utils.patcher import Patcher

    def flash_attention(q, k, v, num_heads, compatibility_mode=False):
        return q

    def rope_apply(x, freqs, num_heads):
        return x

    class RMSNorm(torch.nn.Module):
        def forward(self, x):
            return x

    dit = ModuleType("diffsynth.models.wan_video_dit")
    dit.flash_attention, dit.rope_apply, dit.RMSNorm = (
        flash_attention,
        rope_apply,
        RMSNorm,
    )
    for name in ("diffsynth", "diffsynth.models"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, dit.__name__, dit)
    yield dit
    Patcher.clear()


def _import_wan_npu_patches(monkeypatch, *, mindiesd: bool) -> ModuleType:
    """Import the Wan NPU patches on an Ascend stack with or without MindIE-SD."""
    vendor = {"torch_npu": ModuleType("torch_npu"), "mindiesd": None}
    if mindiesd:
        names = (
            "mindiesd",
            "mindiesd.layers",
            "mindiesd.layers.flash_attn",
            "mindiesd.layers.flash_attn.attention_forward",
        )
        vendor.update({name: ModuleType(name) for name in names})
        vendor["mindiesd"].rotary_position_embedding = lambda *args, **kwargs: None
        vendor[names[-1]].attention_forward = lambda *args, **kwargs: None
    for name, module in vendor.items():
        monkeypatch.setitem(sys.modules, name, module)

    spec = importlib.util.find_spec(_WAN_NPU_PATCHES)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, _WAN_NPU_PATCHES, module)
    spec.loader.exec_module(module)
    return module


def _patch_like_wan_backend(npu_patches: ModuleType) -> None:
    """Run the patch sequence ``WanBackend._build_pipeline`` runs."""
    from rlinf.utils.patcher import Patcher

    Patcher.clear()
    npu_patches.apply_npu_patches(Patcher)
    Patcher.apply()


def _wan_operators(dit: ModuleType) -> tuple:
    return dit.flash_attention, dit.rope_apply, dit.RMSNorm.forward


def test_wan_npu_patches_leave_diffsynth_alone_on_nvidia(wan_dit, monkeypatch):
    from rlinf.scheduler import AcceleratorType

    npu_patches = _import_wan_npu_patches(monkeypatch, mindiesd=True)
    monkeypatch.setattr(Worker, "accelerator_type", AcceleratorType.NV_GPU)
    operators = _wan_operators(wan_dit)

    _patch_like_wan_backend(npu_patches)
    assert _wan_operators(wan_dit) == operators


def test_wan_npu_patches_log_why_mindiesd_is_unavailable(wan_dit, monkeypatch, caplog):
    from rlinf.scheduler import AcceleratorType

    npu_patches = _import_wan_npu_patches(monkeypatch, mindiesd=False)
    monkeypatch.setattr(Worker, "accelerator_type", AcceleratorType.NPU)
    operators = _wan_operators(wan_dit)

    _patch_like_wan_backend(npu_patches)
    assert _wan_operators(wan_dit) == operators
    assert "import of mindiesd halted" in caplog.text


def test_wan_npu_patches_rebind_the_dit_operators_on_every_build(wan_dit, monkeypatch):
    from rlinf.scheduler import AcceleratorType

    npu_patches = _import_wan_npu_patches(monkeypatch, mindiesd=True)
    monkeypatch.setattr(Worker, "accelerator_type", AcceleratorType.NPU)
    kernels = (
        npu_patches.npu_flash_attention,
        npu_patches.npu_rope_apply,
        npu_patches.npu_rmsnorm_forward,
    )

    # Every WanBackend in the process repeats the sequence on the patched module.
    for _ in range(2):
        _patch_like_wan_backend(npu_patches)
        assert _wan_operators(wan_dit) == kernels


_DREAMZERO_NPU_PATCHES = "rlinf.models.embodiment.dreamzero.patch.npu_patches"


@pytest.fixture
def dreamzero_npu_patches(monkeypatch) -> ModuleType:
    """DreamZero's NPU operators, loaded without the DreamZero (groot) package.

    The dreamzero package ``__init__`` builds the model and imports groot; the
    replacement operators only need torch.
    """
    path = (
        Path(__file__).resolve().parents[2]
        / "rlinf/models/embodiment/dreamzero/patch/npu_patches.py"
    )
    spec = importlib.util.spec_from_file_location(_DREAMZERO_NPU_PATCHES, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, _DREAMZERO_NPU_PATCHES, module)
    spec.loader.exec_module(module)
    return module


def _complex_rope_params(max_seq_len: int, dim: int) -> torch.Tensor:
    """DreamZero's CUDA RoPE table: complex128 rotations per channel pair."""
    angles = torch.outer(
        torch.arange(max_seq_len),
        1.0 / torch.pow(10000, torch.arange(0, dim, 2).to(torch.float64).div(dim)),
    )
    return torch.polar(torch.ones_like(angles), angles)


def _complex_rope_apply(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    batch, seq_len, heads, _ = x.shape
    pairs = torch.view_as_complex(x.double().reshape(batch, seq_len, heads, -1, 2))
    return torch.view_as_real(pairs * freqs.unsqueeze(0)).flatten(3).float()


def _video_rope_freqs(tables: list[torch.Tensor], f: int, h: int, w: int):
    """Concatenate the frame/height/width tables per token, as the DiT does."""
    return torch.cat(
        [
            tables[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            tables[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            tables[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ],
        dim=-1,
    ).reshape(f * h * w, 1, -1)


def test_dreamzero_npu_rope_matches_the_complex_cuda_rope(dreamzero_npu_patches):
    ops = dreamzero_npu_patches
    head_dim, f, h, w = 128, 3, 4, 5
    num_action, num_state, blocks = 16, 1, 2
    splits = [head_dim - 4 * (head_dim // 6), 2 * (head_dim // 6), 2 * (head_dim // 6)]
    video = _video_rope_freqs([ops.rope_params(1024, d) for d in splits], f, h, w)
    video_ref = _video_rope_freqs(
        [_complex_rope_params(1024, d) for d in splits], f, h, w
    )
    action, action_ref = (
        ops.rope_params(10240, head_dim),
        _complex_rope_params(10240, head_dim),
    )
    state, state_ref = (
        ops.rope_params(1024, head_dim),
        _complex_rope_params(1024, head_dim),
    )
    torch.manual_seed(0)

    x = torch.randn(2, f * h * w, 4, head_dim)
    torch.testing.assert_close(
        ops.rope_apply(x, None, video), _complex_rope_apply(x, video_ref)
    )

    # Training appends every action block, then every state block.
    register = blocks * (num_action + num_state)
    x = torch.randn(2, f * h * w + register, 4, head_dim)
    expected = torch.cat(
        [
            video_ref,
            action_ref[: blocks * num_action].unsqueeze(1),
            state_ref[: blocks * num_state].unsqueeze(1),
        ]
    )
    torch.testing.assert_close(
        ops.rope_action_apply(x, video, action, state, register, num_action, num_state),
        _complex_rope_apply(x, expected),
    )

    # A cached rollout block uses the offsets of its own action/state index.
    x = torch.randn(2, f * h * w + num_action + num_state, 4, head_dim)
    expected = torch.cat(
        [
            video_ref,
            action_ref[num_action : 2 * num_action].unsqueeze(1),
            state_ref[num_state : 2 * num_state].unsqueeze(1),
        ]
    )
    torch.testing.assert_close(
        ops.causal_rope_action_apply(
            x, video, action, state, num_action + num_state, num_action, num_state, 1
        ),
        _complex_rope_apply(x, expected),
    )

    # FP32 angles drift ~3e-5 from FP64 at t=999; the DiT casts the embedding
    # to bf16 right after, whose rounding is ~100x coarser.
    timesteps = torch.tensor([0.0, 17.0, 999.0])
    angles = torch.outer(
        timesteps.double(),
        torch.pow(10000, -torch.arange(128, dtype=torch.float64).div(128)),
    )
    torch.testing.assert_close(
        ops.sinusoidal_embedding_1d(256, timesteps),
        torch.cat([angles.cos(), angles.sin()], dim=1).float(),
        atol=1e-4,
        rtol=0,
    )


def _masked_attention(q, k, v, mask):
    """Attention over [B, L, H, D] tensors with an explicit [B, Lq, Lk] mask."""
    q, k, v = q.float(), k.float(), v.float()
    scores = torch.einsum("bqhd,bkhd->bhqk", q, k) / q.shape[-1] ** 0.5
    scores = scores.masked_fill(~mask[:, None], float("-inf"))
    return torch.einsum("bhqk,bkhd->bqhd", scores.softmax(-1), v).nan_to_num(0.0)


def test_dreamzero_npu_attention_aligns_masks_like_flash_attention(
    dreamzero_npu_patches,
):
    attention = dreamzero_npu_patches.flash_attention
    torch.manual_seed(0)
    q = torch.randn(2, 6, 2, 8, dtype=torch.bfloat16)
    k = torch.randn(2, 10, 2, 8, dtype=torch.bfloat16)
    v = torch.randn(2, 10, 2, 8, dtype=torch.bfloat16)
    rows, cols = torch.arange(6)[:, None], torch.arange(10)[None]
    # FlashAttention aligns causal and window masks to the bottom-right corner,
    # so query i of 6 sees key i + 4 of 10, not key i as in SDPA's is_causal.
    diagonal = rows + 4
    lengths = torch.tensor([10, 7])
    cases = {
        "causal": ({"causal": True}, cols <= diagonal),
        "window": (
            {"window_size": (3, 0)},
            (cols >= diagonal - 3) & (cols <= diagonal),
        ),
        "k_lens": ({"k_lens": lengths}, cols < lengths[:, None, None]),
    }
    for name, (kwargs, mask) in cases.items():
        expected = _masked_attention(q, k, v, mask.expand(2, 6, 10))
        actual = attention(q, k, v, **kwargs)
        assert actual.dtype == torch.bfloat16, name
        torch.testing.assert_close(actual.float(), expected, atol=2e-2, rtol=2e-2)

    # Padded query rows have no keys to attend to and come back as zeros.
    q_lens = torch.tensor([6, 4])
    actual = attention(q, k, v, q_lens=q_lens, k_lens=lengths)
    assert actual[1, 4:].abs().max() == 0
    torch.testing.assert_close(
        actual[1, :4].float(),
        _masked_attention(q, k, v, (cols < 7).expand(2, 6, 10))[1, :4],
        atol=2e-2,
        rtol=2e-2,
    )


def test_dreamzero_npu_patches_leave_torch_alone_off_npu(
    dreamzero_npu_patches, monkeypatch
):
    from rlinf.scheduler import AcceleratorType
    from rlinf.utils.patcher import Patcher

    monkeypatch.setattr(Worker, "accelerator_type", AcceleratorType.NV_GPU)
    Patcher.clear()
    dreamzero_npu_patches.apply_npu_patches(Patcher)
    # Nothing is registered, so applying never imports DreamZero.
    Patcher.apply()
    Patcher.clear()

    assert not torch._dynamo.config.disable
    assert "torch_npu.contrib.transfer_to_npu" not in sys.modules


def _history_cfg():
    return OmegaConf.create(
        {
            "model": {
                "history_buffers": {
                    "main": {
                        "history_size": 2,
                        "min_history_size": 1,
                        "input_interval": 3,
                        "history_keys": ["main_images"],
                        "input_on_done": True,
                    }
                }
            }
        }
    )


def _append_step(manager: HistoryManager, value: int) -> None:
    manager.append_to_history_entries(
        {"main_images": torch.tensor([[value], [value + 10]])}
    )


def test_build_history_input_skips_between_interval_ticks():
    manager = HistoryManager(_history_cfg(), num_envs=2)
    _append_step(manager, 1)
    _append_step(manager, 2)

    history_input, history_length = manager.build_history_input(
        torch.tensor([False, False])
    )

    assert history_input == {}
    assert history_length == {}
    assert manager.history_counts == [2, 2]


def test_build_history_input_emits_on_interval_tick():
    manager = HistoryManager(_history_cfg(), num_envs=2)
    _append_step(manager, 1)
    _append_step(manager, 2)
    _append_step(manager, 3)

    history_input, history_length = manager.build_history_input(
        torch.tensor([False, False])
    )

    assert history_length == {"main": [2, 2]}
    assert history_input["main"]["main_images"][0] == [
        torch.tensor([2]),
        torch.tensor([3]),
    ]
    assert history_input["main"]["main_images"][1] == [
        torch.tensor([12]),
        torch.tensor([13]),
    ]


def _success_potential_state_machine():
    from rlinf.models.embodiment.reward.vlm_reward_model import (
        ShapedVLMRewardModel,
    )

    model = ShapedVLMRewardModel.__new__(ShapedVLMRewardModel)
    model.potential_gamma = 1.0
    model.potential_scale = 1.0
    model.potential_ema_alpha = 0.5
    model.potential_clip = 0.0
    model.success_threshold = 0.5
    model.success_bonus = 1.0
    model.success_confirmation_windows = 1
    model.gt_success_bonus = 0.0
    model.infer_micro_batch_size = 0
    model._previous_potentials = None
    model._success_fired = None
    model._success_streak = None
    return model


def test_empty_history_input_still_resets_shaping_state_on_done():
    model = _success_potential_state_machine()
    model._previous_potentials = torch.tensor([0.4, 0.8])
    model._success_fired = torch.tensor([True, True])
    model._success_streak = torch.tensor([3, 1], dtype=torch.int32)

    rewards = model.compute_reward(
        {
            "history_input": {},
            "dones": torch.tensor([True, False]),
        }
    )

    assert rewards.tolist() == pytest.approx([0.0, 0.0])
    assert torch.isnan(model._previous_potentials[0])
    assert float(model._previous_potentials[1]) == pytest.approx(0.8)
    assert model._success_fired.tolist() == [False, True]
    assert model._success_streak.tolist() == [0, 1]


VALUE_CLIP = 0.2
HUBER_DELTA = 10.0


def _critic_metrics(values, prev_values, returns, loss_mask=None):
    _, metrics = compute_ppo_critic_loss(
        values=values,
        returns=returns,
        prev_values=prev_values,
        value_clip=VALUE_CLIP,
        huber_delta=HUBER_DELTA,
        loss_mask=loss_mask,
    )
    return metrics


def test_value_clip_ratio_is_zero_when_no_update_is_clipped():
    prev_values = torch.zeros(4, 8)
    values = torch.full((4, 8), VALUE_CLIP / 2)
    returns = torch.zeros(4, 8)

    metrics = _critic_metrics(values, prev_values, returns)

    assert float(metrics["critic/value_clip_ratio"]) == pytest.approx(0.0)


def test_value_clip_ratio_reports_the_fraction_of_clipped_updates():
    prev_values = torch.zeros(4, 8)
    returns = torch.zeros(4, 8)
    # Half of the entries move outside the trust region, half stay inside.
    values = torch.full((4, 8), VALUE_CLIP / 2)
    values[:, :4] = 10 * VALUE_CLIP

    metrics = _critic_metrics(values, prev_values, returns)

    assert float(metrics["critic/value_clip_ratio"]) == pytest.approx(0.5)


def test_value_clip_ratio_grows_with_the_size_of_the_value_update():
    prev_values = torch.zeros(4, 8)
    returns = torch.zeros(4, 8)

    ratios = [
        float(
            _critic_metrics(torch.full((4, 8), scale), prev_values, returns)[
                "critic/value_clip_ratio"
            ]
        )
        for scale in (0.5 * VALUE_CLIP, 2 * VALUE_CLIP)
    ]

    assert ratios == [pytest.approx(0.0), pytest.approx(1.0)]


def test_value_clip_ratio_ignores_masked_out_entries():
    prev_values = torch.zeros(4, 8)
    returns = torch.zeros(4, 8)
    loss_mask = torch.zeros(4, 8, dtype=torch.bool)
    loss_mask[:, :2] = True

    # Every valid entry is clipped; every padded entry is not.
    values = torch.zeros(4, 8)
    values[:, :2] = 10 * VALUE_CLIP

    metrics = _critic_metrics(values, prev_values, returns, loss_mask=loss_mask)

    assert float(metrics["critic/value_clip_ratio"]) == pytest.approx(1.0)


def test_value_clip_ratio_broadcasts_a_narrower_loss_mask():
    prev_values = torch.zeros(4, 8, 3)
    returns = torch.zeros(4, 8, 3)
    loss_mask = torch.zeros(4, 8, 1, dtype=torch.bool)
    loss_mask[:, :4] = True

    values = torch.zeros(4, 8, 3)
    values[:, :2] = 10 * VALUE_CLIP

    metrics = _critic_metrics(values, prev_values, returns, loss_mask=loss_mask)

    # 2 of the 4 unmasked steps are clipped.
    assert float(metrics["critic/value_clip_ratio"]) == pytest.approx(0.5)


def test_value_clip_ratio_is_zero_when_every_entry_is_masked_out():
    prev_values = torch.zeros(4, 8)
    returns = torch.zeros(4, 8)
    loss_mask = torch.zeros(4, 8, dtype=torch.bool)
    values = torch.full((4, 8), 10 * VALUE_CLIP)

    metrics = _critic_metrics(values, prev_values, returns, loss_mask=loss_mask)

    assert float(metrics["critic/value_clip_ratio"]) == pytest.approx(0.0)


def test_value_loss_is_unchanged_by_the_metric_computation():
    torch.manual_seed(0)
    prev_values = torch.randn(4, 8)
    values = torch.randn(4, 8, requires_grad=True)
    returns = torch.randn(4, 8)

    loss, metrics = compute_ppo_critic_loss(
        values=values,
        returns=returns,
        prev_values=prev_values,
        value_clip=VALUE_CLIP,
        huber_delta=HUBER_DELTA,
        loss_mask=None,
    )

    value_pred_clipped = prev_values + (values - prev_values).clamp(
        -VALUE_CLIP, VALUE_CLIP
    )
    expected = torch.max(
        torch.nn.functional.huber_loss(
            values, returns, delta=HUBER_DELTA, reduction="none"
        ),
        torch.nn.functional.huber_loss(
            value_pred_clipped, returns, delta=HUBER_DELTA, reduction="none"
        ),
    ).mean()

    assert float(loss.detach()) == pytest.approx(float(expected.detach()), abs=1e-6)
    assert loss.requires_grad
    assert not metrics["critic/value_clip_ratio"].requires_grad


def test_create_builds_expected_sampler_types():
    constant = DelaySampler.create(
        OmegaConf.create({"type": "constant", "delay": 0.12})
    )
    uniform = DelaySampler.create(
        OmegaConf.create({"type": "uniform", "min_delay": 0.03, "max_delay": 0.08})
    )
    exponential = DelaySampler.create(
        OmegaConf.create({"type": "exponential", "rate": 0.5})
    )
    gaussian = DelaySampler.create(
        OmegaConf.create({"type": "gaussian", "mean": 0.20, "stddev": 0.03})
    )

    assert isinstance(constant, ConstantDelaySampler)
    assert isinstance(uniform, UniformDelaySampler)
    assert isinstance(exponential, ExponentialDelaySampler)
    assert isinstance(gaussian, GaussianDelaySampler)


def test_create_accepts_none():
    assert DelaySampler.create(None) is None


def test_same_seed_produces_same_sequence_per_sampler():
    first = UniformDelaySampler(min_delay=0.1, max_delay=0.2, seed=2026)
    second = UniformDelaySampler(min_delay=0.1, max_delay=0.2, seed=2026)

    assert first.sample(8) == second.sample(8)


def test_constant_sampler_uses_seconds_helpers():
    sampler = ConstantDelaySampler(delay=0.25)

    assert sampler.sample(3) == [0.25, 0.25, 0.25]
    assert sampler.sample_one() == 0.25


def test_gaussian_sampler_never_returns_negative_seconds():
    sampler = GaussianDelaySampler(mean=0, stddev=0.1, seed=0)

    assert all(delay >= 0 for delay in sampler.sample(100))


def test_invalid_ranges_raise_clear_errors():
    with pytest.raises(ValueError, match="min_delay must be <="):
        UniformDelaySampler(min_delay=0.2, max_delay=0.1)

    with pytest.raises(ValueError, match="rate must be > 0"):
        ExponentialDelaySampler(rate=0)


def test_num_samples_must_be_non_negative_int():
    sampler = ConstantDelaySampler(delay=1)

    with pytest.raises(TypeError, match="num_samples must be an int"):
        sampler.sample(1.5)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="num_samples must be >= 0"):
        sampler.sample(-1)


class _FakeEnv:
    """Minimal non-gym env exposing the chunk_step/reset surface."""

    def chunk_step(self, *args, **kwargs):
        return "stepped"

    def reset(self, *args, **kwargs):
        return "obs", {}


# Mock gymnasium and its transitive imports for unit-test environments that
# do not install the embodied extras. A minimal gym.Wrapper shim is enough
# because InsertDelay only delegates to self.env.


class _FakeGymEnv:
    pass


class _FakeGymWrapper:
    def __init__(self, env):
        self.env = env


_fake_gym = MagicMock()
_fake_gym.Env = _FakeGymEnv
_fake_gym.Wrapper = _FakeGymWrapper

if "gymnasium" not in sys.modules:
    sys.modules["gymnasium"] = _fake_gym
if "imageio" not in sys.modules:
    sys.modules["imageio"] = MagicMock()


def _delayed_env(delay: float):
    from rlinf.envs.wrappers import InsertDelay

    return InsertDelay(
        _FakeEnv(), OmegaConf.create({"type": "constant", "delay": delay})
    )


def test_chunk_step_does_not_block_the_caller():
    env = _delayed_env(0.5)

    start = time.monotonic()
    assert env.chunk_step() == "stepped"
    elapsed = time.monotonic() - start

    # The delay is sampled, not slept: blocking here would stall the event loop.
    assert elapsed < 0.05


def test_wait_delay_waits_out_the_accumulated_delay():
    env = _delayed_env(0.05)
    env.chunk_step()
    env.chunk_step()

    start = time.monotonic()
    asyncio.run(env.wait_delay())
    elapsed = time.monotonic() - start

    # Both sampled delays are paid, never dropped.
    assert elapsed == pytest.approx(0.1, abs=0.03)


def test_wait_delay_yields_to_other_coroutines():
    env = _delayed_env(0.2)
    env.chunk_step()
    progressed = []

    async def main():
        async def ticker():
            for _ in range(4):
                await asyncio.sleep(0.01)
                progressed.append(1)

        await asyncio.gather(env.wait_delay(), ticker())

    asyncio.run(main())
    # A blocking sleep would have starved the ticker entirely.
    assert len(progressed) == 4


def test_wait_delay_is_a_noop_when_nothing_is_pending():
    env = _delayed_env(0.5)

    start = time.monotonic()
    asyncio.run(env.wait_delay())

    assert time.monotonic() - start < 0.05


def test_delay_metrics_report_every_sample():
    env = _delayed_env(0.03)
    env.chunk_step()
    env.reset()

    metrics = env.insert_delay_metrics()

    assert metrics.tolist() == pytest.approx([0.03, 0.03])
    assert env.insert_delay_metrics().numel() == 0


class _FakeApxInfModel:
    action_horizon = 10
    action_dim = 32
    num_views = 2
    image_size = 224

    def __init__(self, output_shape=(10, 32)):
        self.output_shape = output_shape
        self.calls = []
        self.closed = False

    def infer_rgb(self, rgb_u8, layout, token_ids, *, noise=None):
        self.calls.append((rgb_u8, layout, token_ids, noise))
        offset = len(self.calls) * 1000
        return (
            np.arange(np.prod(self.output_shape), dtype=np.float32).reshape(
                self.output_shape
            )
            + offset
        )

    def close(self):
        self.closed = True


class _FakeApxInfProcessor:
    def __init__(self):
        self.preprocess_calls = []
        self.postprocess_calls = []

    def preprocess_batch(self, env_obs, *, num_views, image_size):
        self.preprocess_calls.append((env_obs, num_views, image_size))
        prepared = []
        for index in range(len(env_obs["task_descriptions"])):
            prepared.append(
                {
                    "rgb_u8": np.full(
                        (num_views, image_size, image_size, 3),
                        index,
                        dtype=np.uint8,
                    ),
                    "token_ids": np.array([index, index + 1], dtype=np.uint32),
                    "state": np.full(32, index, dtype=np.float32),
                }
            )
        return prepared

    def postprocess_batch(self, normalized_actions, prepared):
        self.postprocess_calls.append((normalized_actions.copy(), prepared))
        return torch.from_numpy(normalized_actions[:, :5, :7].copy())


def _apxinf_model_cfg(**apxinf_overrides):
    apxinf = {
        "action_horizon": 10,
        "num_flow_steps": 5,
        "noise_source": "apxinf",
        "seed": 0,
        **apxinf_overrides,
    }
    return OmegaConf.create(
        {
            "model_type": "openpi",
            "model_path": "/not/loaded/in/unit/test",
            "num_action_chunks": 5,
            "action_dim": 7,
            "openpi": {
                "config_name": "pi05_libero",
                "num_steps": 5,
                "noise_method": "flow_sde",
                "noise_level": 0.3,
            },
            "apxinf": apxinf,
        }
    )


def _apxinf_env_obs(batch_size=2):
    return {
        "main_images": torch.zeros(batch_size, 8, 8, 3, dtype=torch.uint8),
        "wrist_images": torch.ones(batch_size, 8, 8, 3, dtype=torch.uint8),
        "extra_view_images": None,
        "states": torch.zeros(batch_size, 8),
        "task_descriptions": [f"task {index}" for index in range(batch_size)],
    }


def _apxinf_adapter(*, model=None, processor=None, **apxinf_overrides):
    return OpenPIApxInfAdapter(
        _apxinf_model_cfg(**apxinf_overrides),
        "cpu",
        model=model or _FakeApxInfModel(),
        processor=processor or _FakeApxInfProcessor(),
    )


def test_apxinf_strips_openpi_prompt_padding_before_l1_inference():
    transformed = {
        "tokenized_prompt": np.array([2, 42, 108, 0, 0], dtype=np.int32),
        "tokenized_prompt_mask": np.array([True, True, True, False, False]),
    }

    tokens = _active_token_ids(transformed)

    np.testing.assert_array_equal(tokens, np.array([2, 42, 108], dtype=np.uint32))
    assert tokens.flags.c_contiguous


def test_apxinf_calls_l1_infer_rgb_and_delegates_pre_and_postprocessing():
    model = _FakeApxInfModel()
    processor = _FakeApxInfProcessor()
    adapter = _apxinf_adapter(model=model, processor=processor)
    env_obs = _apxinf_env_obs()

    actions, result = adapter.predict_action_batch(env_obs, mode="eval")

    assert actions.shape == (2, 5, 7)
    assert actions.dtype == torch.float32
    assert processor.preprocess_calls == [(env_obs, 2, 224)]
    assert len(model.calls) == 2
    assert model.calls[0][0].shape == (2, 224, 224, 3)
    assert model.calls[0][0].dtype == np.uint8
    assert model.calls[0][1] == "nhwc"
    assert model.calls[0][2].dtype == np.uint32
    assert model.calls[0][3] is None
    normalized = processor.postprocess_calls[0][0]
    assert normalized.shape == (2, 10, 32)
    assert len(result["apxinf_timing"]) == 2


def test_apxinf_explicit_noise_is_split_and_forwarded_exactly():
    model = _FakeApxInfModel()
    adapter = _apxinf_adapter(model=model, noise_source="observation")
    env_obs = _apxinf_env_obs()
    env_obs["noise"] = torch.arange(2 * 10 * 32, dtype=torch.float32).reshape(2, 10, 32)

    adapter.predict_action_batch(env_obs)

    np.testing.assert_array_equal(model.calls[0][3], env_obs["noise"][0].numpy())
    np.testing.assert_array_equal(model.calls[1][3], env_obs["noise"][1].numpy())


def test_apxinf_observation_noise_is_required():
    adapter = _apxinf_adapter(noise_source="observation")
    with pytest.raises(ValueError, match="requires env_obs"):
        adapter.predict_action_batch(_apxinf_env_obs())


def test_apxinf_observation_noise_does_not_override_other_noise_sources():
    env_obs = _apxinf_env_obs()
    explicit_noise = torch.full((2, 10, 32), 123.0)
    env_obs["noise"] = explicit_noise

    apxinf_model = _FakeApxInfModel()
    _apxinf_adapter(model=apxinf_model, noise_source="apxinf").predict_action_batch(
        env_obs
    )
    assert all(call[3] is None for call in apxinf_model.calls)

    torch_model = _FakeApxInfModel()
    torch_adapter = _apxinf_adapter(model=torch_model, noise_source="torch")
    torch_adapter.predict_action_batch(env_obs)
    assert all(call[3] is not None for call in torch_model.calls)
    for index, call in enumerate(torch_model.calls):
        assert not np.array_equal(call[3], explicit_noise[index].numpy())


def test_apxinf_torch_noise_is_reproducible_and_has_model_shape():
    model_a = _FakeApxInfModel()
    model_b = _FakeApxInfModel()
    adapter_a = _apxinf_adapter(model=model_a, noise_source="torch", seed=7)
    adapter_b = _apxinf_adapter(model=model_b, noise_source="torch", seed=7)

    adapter_a.predict_action_batch(_apxinf_env_obs())
    adapter_b.predict_action_batch(_apxinf_env_obs())

    assert model_a.calls[0][3].shape == (10, 32)
    np.testing.assert_array_equal(model_a.calls[0][3], model_b.calls[0][3])
    np.testing.assert_array_equal(model_a.calls[1][3], model_b.calls[1][3])


def test_apxinf_rejects_bad_normalized_action_shape():
    adapter = _apxinf_adapter(model=_FakeApxInfModel(output_shape=(10, 7)))
    with pytest.raises(ValueError, match="normalized actions have shape"):
        adapter.predict_action_batch(_apxinf_env_obs(batch_size=1))


def test_apxinf_rejects_mismatched_openpi_and_apxinf_flow_steps():
    with pytest.raises(ValueError, match="must match OpenPI num_steps"):
        _apxinf_adapter(num_flow_steps=10)


def test_apxinf_rejects_training_mode():
    adapter = _apxinf_adapter()
    with pytest.raises(ValueError, match="eval-only"):
        adapter.predict_action_batch(_apxinf_env_obs(), mode="train")


def test_apxinf_close_delegates_to_model():
    model = _FakeApxInfModel()
    adapter = _apxinf_adapter(model=model)
    adapter.close()
    assert model.closed


def test_so101_openpi_transforms_pad_six_joint_contract():
    np = pytest.importorskip("numpy")
    pytest.importorskip("openpi")
    from openpi.models import model as openpi_model

    from rlinf.models.embodiment.openpi.policies.so101_policy import SO101Inputs

    image = np.zeros((8, 8, 3), dtype=np.uint8)
    result = SO101Inputs(action_dim=32, model_type=openpi_model.ModelType.PI05)(
        {
            "observation/image": image,
            "observation/state": np.zeros(6, dtype=np.float32),
            "actions": np.zeros((20, 6), dtype=np.float32),
            "prompt": "reach a joint configuration",
        }
    )
    assert result["state"].shape == (32,)
    assert result["actions"].shape == (20, 32)
    assert result["image"]["base_0_rgb"].shape == image.shape
    assert not result["image_mask"]["left_wrist_0_rgb"]


def test_so101_dataconfig_repacks_lerobot_task_as_prompt():
    np = pytest.importorskip("numpy")
    pytest.importorskip("openpi")
    from openpi.models.pi0_config import Pi0Config

    from rlinf.models.embodiment.openpi.dataconfig.so101_dataconfig import (
        SO101JointDataConfig,
    )

    data_config = SO101JointDataConfig(repo_id="so101_joint").create(
        assets_dirs=Path("/tmp/nonexistent-openpi-assets"),
        model_config=Pi0Config(pi05=True),
    )
    raw_sample = {
        "image": np.zeros((8, 8, 3), dtype=np.uint8),
        "state": np.zeros(6, dtype=np.float32),
        "actions": np.zeros((2, 6), dtype=np.float32),
        "task": "reach a joint configuration",
    }

    repacked = data_config.repack_transforms.inputs[0](raw_sample)

    assert repacked["prompt"] == raw_sample["task"]
    assert "task" not in repacked


def test_zerith_dataconfig_action_sequence_keys_are_raw_lerobot_columns():
    pytest.importorskip("numpy")
    pytest.importorskip("openpi")
    from openpi.models.pi0_config import Pi0Config

    from rlinf.models.embodiment.openpi.dataconfig.zerith_dataconfig import (
        LeRobotZerithDataConfig,
    )

    data_config = LeRobotZerithDataConfig(repo_id="zerith").create(
        assets_dirs=Path("/tmp/nonexistent-openpi-assets"),
        model_config=Pi0Config(pi05=True),
    )
    repack_structure = data_config.repack_transforms.inputs[0].structure

    # LeRobot expands delta_timestamps over raw dataset columns; only the
    # repack transform afterwards renames them to the OpenPI keys.
    assert set(data_config.action_sequence_keys) <= set(repack_structure.values())


def test_zerith_repack_splits_the_two_wrist_views():
    from rlinf.models.embodiment.openpi.transforms.env import repack_env_obs

    base = np.full((1, 4, 4, 3), 1, dtype=np.uint8)
    left_wrist = np.full((1, 4, 4, 3), 2, dtype=np.uint8)
    right_wrist = np.full((1, 4, 4, 3), 3, dtype=np.uint8)
    states = np.arange(23, dtype=np.float32)[None]

    repacked = repack_env_obs(
        "pi05_zerith",
        {
            "main_images": base,
            "extra_view_images": np.stack([left_wrist, right_wrist], axis=1),
            "states": states,
            "task_descriptions": ["sort the objects"],
        },
        select_state=lambda state: state,
    )

    assert repacked["observation/image"] is base
    np.testing.assert_array_equal(repacked["observation/left_wrist_image"], left_wrist)
    np.testing.assert_array_equal(
        repacked["observation/right_wrist_image"], right_wrist
    )
    np.testing.assert_array_equal(repacked["observation/state"], states)
    assert repacked["prompt"] == ["sort the objects"]


def test_zero_dims_tolerates_samples_without_actions():
    pytest.importorskip("numpy")
    pytest.importorskip("openpi")
    from rlinf.models.embodiment.openpi.transforms.zero_dims import ZeroDims

    # The transform sits in the input group, which an inference sample reaches
    # without actions; training samples still get the base-velocity dims zeroed.
    sample = {"state": np.zeros(23, dtype=np.float32), "prompt": "sort"}
    assert "actions" not in ZeroDims((21, 22))(sample)

    with_actions = {"actions": np.ones((2, 23), dtype=np.float32)}
    zeroed = ZeroDims((21, 22))(with_actions)["actions"]
    assert zeroed[:, 0].tolist() == [1.0, 1.0]
    assert zeroed[:, 21].tolist() == [0.0, 0.0]
    assert zeroed[:, 22].tolist() == [0.0, 0.0]


# Classifier-free guidance in the eval samplers. Both Euler loops integrate the
# per-step velocity linearly, so a stand-in whose velocity is constant per
# branch pins the mixing weight exactly.


def _cfg_observation(branch: float) -> Observation:
    """Observation whose ``state`` carries the branch identity."""
    return Observation(
        images={key: torch.zeros(1, 224, 224, 3) for key in IMAGE_KEYS},
        image_masks={key: torch.ones(1, dtype=torch.bool) for key in IMAGE_KEYS},
        state=torch.full((1, 1), branch),
        tokenized_prompt=torch.zeros(1, 4, dtype=torch.long),
        tokenized_prompt_mask=torch.ones(1, 4, dtype=torch.bool),
    )


class _BranchedVelocityPi0:
    """Stand-in Pi0 whose per-branch velocity is carried in the prefix cache."""

    action_horizon = 2
    action_dim = 2
    _plain_denoise_fn = None

    def build_prefix_cache(self, observation):
        value = observation.state[:, 0].reshape(-1, 1, 1, 1)
        return None, torch.ones(1, 1, dtype=torch.bool), ((value, value),)

    def run_suffix(self, observation, x_t, t_tensor, kv_cache, prefix_mask):
        del observation, prefix_mask
        value = kv_cache[0][0].reshape(-1, 1, 1).to(x_t.dtype)
        return value + torch.zeros_like(x_t)

    def velocity_from_suffix(self, suffix_out_act):
        return suffix_out_act


def test_cfg_mixes_the_plain_and_advantaged_velocity():
    plain = _cfg_observation(0.0)
    advantage = _cfg_observation(1.0)
    noise = torch.zeros(1, 2, 2)
    model = _BranchedVelocityPi0()

    def sample(observation, **kwargs):
        return Pi0.sample_actions(
            model, observation, num_steps=4, noise=noise.clone(), **kwargs
        )

    v_plain = sample(plain)
    v_advantage = sample(advantage)
    v_mixed = sample(plain, cond_observation=advantage, cfg_scale=0.25)

    torch.testing.assert_close(v_plain, torch.zeros_like(v_plain))
    torch.testing.assert_close(v_advantage, -torch.ones_like(v_advantage))
    torch.testing.assert_close(v_mixed, 0.75 * v_plain + 0.25 * v_advantage)


def test_rtc_sampling_mixes_the_cfg_velocity():
    plain = _cfg_observation(0.0)
    advantage = _cfg_observation(1.0)
    noise = torch.zeros(1, 2, 2)
    model = _BranchedVelocityPi0()
    rtc_context = RTCGuidanceContext()

    def sample(observation, **kwargs):
        return sample_actions_with_rtc_guidance(
            model,
            observation,
            rtc_context,
            num_steps=4,
            noise=noise.clone(),
            **kwargs,
        )

    v_plain = sample(plain)
    v_advantage = sample(advantage)
    v_mixed = sample(plain, cond_observation=advantage, cfg_scale=0.5)

    torch.testing.assert_close(v_plain, torch.zeros_like(v_plain))
    torch.testing.assert_close(v_advantage, -torch.ones_like(v_advantage))
    torch.testing.assert_close(v_mixed, 0.5 * (v_plain + v_advantage))


class _LinearVelocityPi0:
    """Stand-in Pi0 with velocity ``v = 2x``, so the Jacobian is known."""

    action_horizon = 1
    action_dim = 1
    _plain_denoise_fn = None

    def build_prefix_cache(self, observation):
        zeros = torch.zeros(1, 1, 1)
        return None, torch.ones(1, 1, dtype=torch.bool), ((zeros, zeros),)

    def run_suffix(self, observation, x_t, t_tensor, kv_cache, prefix_mask):
        del observation, t_tensor, kv_cache, prefix_mask
        return 2.0 * x_t

    def velocity_from_suffix(self, suffix_out_act):
        return suffix_out_act


def test_rtc_guidance_scale_matches_the_paper_formula():
    def scale(paper_tau, clip=5.0):
        return rtc_guidance_scale(torch.tensor(paper_tau), clip).item()

    # Both ends of the loop clamp at beta; the middle is (tau^2 + (1-tau)^2)
    # / (tau (1-tau)).
    assert scale(0.0) == pytest.approx(5.0)
    assert scale(0.5) == pytest.approx(2.0)
    assert scale(1.0) == pytest.approx(5.0)
    assert scale(0.5, clip=1.0) == pytest.approx(1.0)


def test_rtc_exact_guidance_uses_the_pigdm_jacobian():
    model = _LinearVelocityPi0()
    observation = _cfg_observation(0.0)
    target = torch.ones(1, 1, 1)
    mask = torch.ones(1, 1, 1)

    def sample(mode, guidance_steps=None):
        return rtc_denoise_loop(
            model,
            observation,
            None,
            rl_sampler.get_timesteps(1, torch.device("cpu")),
            torch.zeros(1, 1, 1),
            target,
            mask,
            num_steps=1,
            guidance_clip=1.0,
            cfg_scale=0.0,
            guidance_mode=mode,
            guidance_steps=guidance_steps,
        )

    # At t = 1 the clean estimate is x1 = x - t v = -x, so the residual is +1.
    # Identity applies it as is; the exact mode multiplies by the
    # (1 - t dv/dx)^T = 1 - 2 Jacobian.
    torch.testing.assert_close(sample("approx"), torch.ones(1, 1, 1))
    torch.testing.assert_close(sample("exact"), -torch.ones(1, 1, 1))
    torch.testing.assert_close(sample("exact", guidance_steps=0), torch.ones(1, 1, 1))

    with pytest.raises(ValueError, match="guidance_mode"):
        rtc_denoise_loop(
            model,
            observation,
            None,
            rl_sampler.get_timesteps(1, torch.device("cpu")),
            torch.zeros(1, 1, 1),
            target,
            mask,
            num_steps=1,
            guidance_clip=1.0,
            cfg_scale=0.0,
            guidance_mode="paper",
        )


class _OpposedVelocityPi0:
    """Velocity ``+2x`` on the plain branch and ``-2x`` on the conditioned one."""

    action_horizon = 1
    action_dim = 1
    _plain_denoise_fn = None

    def build_prefix_cache(self, observation):
        sign = 1.0 if float(observation.state[0, 0]) < 0.5 else -1.0
        cache = torch.full((1, 1, 1), sign)
        return None, torch.ones(1, 1, dtype=torch.bool), ((cache, cache),)

    def run_suffix(self, observation, x_t, t_tensor, kv_cache, prefix_mask):
        del observation, t_tensor, prefix_mask
        return kv_cache[0][0] * 2.0 * x_t

    def velocity_from_suffix(self, suffix_out_act):
        return suffix_out_act


def test_rtc_exact_guidance_differentiates_the_mixed_velocity():
    """The PiGDM term must use the CFG-mixed velocity, not each branch alone."""
    model = _OpposedVelocityPi0()
    timesteps = rl_sampler.get_timesteps(1, torch.device("cpu"))

    def sample(mode):
        return rtc_denoise_loop(
            model,
            _cfg_observation(0.0),
            _cfg_observation(1.0),
            timesteps,
            torch.full((1, 1, 1), 0.3),
            torch.ones(1, 1, 1),
            torch.ones(1, 1, 1),
            num_steps=1,
            guidance_clip=1.0,
            cfg_scale=0.5,
            guidance_mode=mode,
        )

    # With beta = 0.5 the two branches cancel, so the mixed velocity and its
    # Jacobian are both zero and the exact correction is the residual itself.
    # Correcting each branch separately and averaging would yield -0.7 instead.
    torch.testing.assert_close(sample("exact"), sample("approx"))


def test_rtc_reanchor_moves_the_leftover_onto_the_current_state():
    from rlinf.models.embodiment.openpi.sampling.rtc_guidance import (
        ActionAnchor,
        reanchor_prev_actions,
    )

    anchor = ActionAnchor(
        delta_mask=torch.tensor([True, True, False]),
        action_scale=torch.tensor([0.5, 0.25, 0.25]),
        state_mean=torch.zeros(3),
        state_scale=torch.tensor([2.0, 1.0, 1.0]),
    )
    prev_actions = torch.zeros(1, 2, 3)
    # The previous request was 0.2 rad ahead on dim 0 (a delta: the target must
    # absorb it) and on dim 2 (absolute: the target must not move).
    prev_state = torch.tensor([[0.2, 0.0, 0.2]])
    cur_state = torch.zeros(1, 3)  # normalized state of this request

    reanchored = reanchor_prev_actions(prev_actions, prev_state, cur_state, anchor)

    torch.testing.assert_close(reanchored[0, :, 0], torch.full((2,), 0.4))
    torch.testing.assert_close(reanchored[0, :, 1], torch.zeros(2))
    torch.testing.assert_close(reanchored[0, :, 2], torch.zeros(2))
    # The caller keeps its buffer: the sampler copies the target into its own.
    torch.testing.assert_close(prev_actions, torch.zeros(1, 2, 3))


def test_rtc_action_anchor_reads_the_openpi_pipeline():
    transforms = pytest.importorskip("openpi.transforms")
    normalize = pytest.importorskip("openpi.shared.normalize")
    from rlinf.models.embodiment.openpi.sampling.rtc_guidance import (
        action_anchor_from_transforms,
    )

    stats = {
        "actions": normalize.NormStats(
            mean=np.zeros(3, dtype=np.float32),
            std=np.array([1.0, 2.0, 3.0], dtype=np.float32),
        ),
        "state": normalize.NormStats(
            mean=np.array([0.5, 0.0, 0.0], dtype=np.float32),
            std=np.array([2.0, 1.0, 1.0], dtype=np.float32),
        ),
    }
    input_fn = transforms.compose([transforms.DeltaActions([True, False, True])])
    output_fn = transforms.compose([transforms.Unnormalize(norm_stats=stats)])

    anchor = action_anchor_from_transforms(input_fn, output_fn)

    assert anchor is not None
    assert anchor.delta_mask.tolist() == [True, False, True]
    torch.testing.assert_close(
        anchor.action_scale, torch.tensor([1.0, 2.0, 3.0]) + 1e-6
    )
    torch.testing.assert_close(anchor.state_mean, torch.tensor([0.5, 0.0, 0.0]))
    torch.testing.assert_close(anchor.state_scale, torch.tensor([2.0, 1.0, 1.0]) + 1e-6)
    # No norm stats (or no delta transform) means the leftover is left alone.
    assert action_anchor_from_transforms(input_fn, transforms.compose([])) is None


def test_rtc_session_carries_the_previous_state_into_the_context():
    from inference.server.policy_service import PolicyService, RTCSession

    state = torch.ones(1, 23)
    session = RTCSession(model_actions=torch.zeros(1, 2, 32), state=state)

    context = PolicyService._build_rtc_context(
        session, {"executed_horizon": 4, "predicted_delay_steps": 2}
    )

    assert context.prev_state is state
    assert context.executed_horizon == 4
    assert context.delay_steps == 2


def test_rtc_denoise_loop_matches_the_cfg_mix():
    plain = _cfg_observation(0.0)
    advantage = _cfg_observation(1.0)
    model = _BranchedVelocityPi0()
    timesteps = rl_sampler.get_timesteps(4, torch.device("cpu"))
    target = torch.zeros(1, model.action_horizon, model.action_dim)
    mask = torch.zeros(1, model.action_horizon, 1)

    def sample(observation, cond_observation=None, cfg_scale=0.0):
        return rtc_denoise_loop(
            model,
            observation,
            cond_observation,
            timesteps,
            torch.zeros(1, model.action_horizon, model.action_dim),
            target,
            mask,
            num_steps=4,
            guidance_clip=5.0,
            cfg_scale=cfg_scale,
        )

    v_plain = sample(plain)
    v_advantage = sample(advantage)
    v_mixed = sample(plain, cond_observation=advantage, cfg_scale=0.5)

    torch.testing.assert_close(v_plain, torch.zeros_like(v_plain))
    torch.testing.assert_close(v_advantage, -torch.ones_like(v_advantage))
    torch.testing.assert_close(v_mixed, 0.5 * (v_plain + v_advantage))


def test_rtc_denoise_loop_batches_the_cfg_branches():
    """One suffix pass per step serves both branches when CFG is on."""
    model = _BranchedVelocityPi0()
    shapes = []
    real_run_suffix = model.run_suffix

    def counting_run_suffix(observation, x_t, t_tensor, kv_cache, prefix_mask):
        shapes.append(
            (
                x_t.shape[0],
                t_tensor.shape[0],
                prefix_mask.shape[0],
                kv_cache[0][0].shape[0],
            )
        )
        return real_run_suffix(observation, x_t, t_tensor, kv_cache, prefix_mask)

    model.run_suffix = counting_run_suffix
    plain = _cfg_observation(0.0)
    advantage = _cfg_observation(1.0)
    timesteps = rl_sampler.get_timesteps(4, torch.device("cpu"))
    target = torch.zeros(1, model.action_horizon, model.action_dim)
    mask = torch.zeros(1, model.action_horizon, 1)

    def sample(cond_observation=None):
        shapes.clear()
        actions = rtc_denoise_loop(
            model,
            plain,
            cond_observation,
            timesteps,
            torch.zeros(1, model.action_horizon, model.action_dim),
            target,
            mask,
            num_steps=4,
            guidance_clip=5.0,
            cfg_scale=0.5,
        )
        return actions, list(shapes)

    guided, guided_shapes = sample(advantage)
    plain_only, plain_shapes = sample()

    assert guided_shapes == [(2, 2, 2, 2)] * 4
    assert plain_shapes == [(1, 1, 1, 1)] * 4
    torch.testing.assert_close(
        guided, 0.5 * (plain_only + _sample_advantage(advantage))
    )


def _sample_advantage(observation):
    """Sample the plain loop on a single observation, for the mixture check."""
    model = _BranchedVelocityPi0()
    timesteps = rl_sampler.get_timesteps(4, torch.device("cpu"))
    return rtc_denoise_loop(
        model,
        observation,
        None,
        timesteps,
        torch.zeros(1, model.action_horizon, model.action_dim),
        torch.zeros(1, model.action_horizon, model.action_dim),
        torch.zeros(1, model.action_horizon, 1),
        num_steps=4,
        guidance_clip=5.0,
        cfg_scale=0.0,
    )


def test_plain_euler_loop_batches_the_cfg_branches():
    """``rtc=off`` requests mix the branches in one suffix pass as well."""
    model = _BranchedVelocityPi0()
    shapes = []
    real_run_suffix = model.run_suffix

    def counting_run_suffix(observation, x_t, t_tensor, kv_cache, prefix_mask):
        shapes.append((x_t.shape[0], t_tensor.shape[0], prefix_mask.shape[0]))
        return real_run_suffix(observation, x_t, t_tensor, kv_cache, prefix_mask)

    model.run_suffix = counting_run_suffix
    plain = _cfg_observation(0.0)
    advantage = _cfg_observation(1.0)
    noise = torch.zeros(1, model.action_horizon, model.action_dim)

    Pi0.sample_actions(
        model,
        plain,
        num_steps=4,
        noise=noise,
        cond_observation=advantage,
        cfg_scale=0.5,
    )
    assert shapes == [(2, 2, 2)] * 4

    shapes.clear()
    Pi0.sample_actions(model, plain, num_steps=4, noise=noise)
    assert shapes == [(1, 1, 1)] * 4


def test_stack_cfg_branches_keeps_each_branch_mask_and_cache():
    from rlinf.models.embodiment.openpi.sampling.rtc_guidance import stack_cfg_branches

    plain = _cfg_observation(0.0)
    advantage = _cfg_observation(1.0)
    plain_mask = torch.tensor([[True, True, False]])
    cond_mask = torch.tensor([[True, True, True]])
    plain_cache = ((torch.zeros(1, 3, 1, 1), torch.zeros(1, 3, 1, 1)),)
    cond_cache = ((torch.ones(1, 3, 1, 1), torch.ones(1, 3, 1, 1)),)

    observation, mask, cache = stack_cfg_branches(
        plain, advantage, plain_mask, cond_mask, plain_cache, cond_cache
    )

    assert observation.state.tolist() == [[0.0], [1.0]]
    assert mask.tolist() == [[True, True, False], [True, True, True]]
    assert cache[0][0].shape[0] == 2
    assert cache[0][0][0].abs().sum() == 0 and cache[0][0][1].abs().sum() == 3


def test_stack_cfg_branches_rejects_unequal_prefix_lengths():
    from rlinf.models.embodiment.openpi.sampling.rtc_guidance import stack_cfg_branches

    plain = _cfg_observation(0.0)
    advantage = _cfg_observation(1.0)
    mask = torch.ones(1, 3, dtype=torch.bool)
    plain_cache = ((torch.zeros(1, 3, 1, 1), torch.zeros(1, 3, 1, 1)),)
    cond_cache = ((torch.zeros(1, 5, 1, 1), torch.zeros(1, 5, 1, 1)),)

    with pytest.raises(ValueError, match="equally long prefixes"):
        stack_cfg_branches(plain, advantage, mask, mask, plain_cache, cond_cache)


def test_rtc_denoise_loop_ignores_an_empty_overlap():
    model = _BranchedVelocityPi0()
    observation = _cfg_observation(0.5)
    timesteps = rl_sampler.get_timesteps(4, torch.device("cpu"))
    noise = torch.zeros(1, model.action_horizon, model.action_dim)
    mask = torch.zeros(1, model.action_horizon, 1)

    def sample(target):
        return rtc_denoise_loop(
            model,
            observation,
            None,
            timesteps,
            noise,
            target,
            mask,
            num_steps=4,
            guidance_clip=5.0,
            cfg_scale=0.0,
        )

    guided = sample(torch.full((1, model.action_horizon, model.action_dim), 3.0))
    unguided = sample(torch.zeros(1, model.action_horizon, model.action_dim))

    assert torch.equal(guided, unguided)


class _TensorVelocityPi0:
    """Tensor-only stand-in for Pi0, so the loop traces into one graph.

    The branch identity rides in the prefix cache, which is what the batched
    CFG path concatenates.
    """

    action_horizon = 2
    action_dim = 2

    def build_prefix_cache(self, observation):
        prefix_mask = torch.ones(
            1, 1, dtype=torch.bool, device=observation.state.device
        )
        value = observation.state[:, 0].reshape(1, 1, 1, 1)
        return None, prefix_mask, ((value, value),)

    def run_suffix(self, observation, x_t, t_tensor, kv_cache, prefix_mask):
        del observation, prefix_mask
        value = kv_cache[0][0].reshape(-1, 1, 1)
        return value + torch.zeros_like(x_t) + t_tensor[:, None, None]

    def velocity_from_suffix(self, suffix_out_act):
        return suffix_out_act


def _device_observation(branch: float, device: torch.device) -> Observation:
    return Observation(
        images={key: torch.zeros(1, 8, 8, 3, device=device) for key in IMAGE_KEYS},
        image_masks={
            key: torch.ones(1, dtype=torch.bool, device=device) for key in IMAGE_KEYS
        },
        state=torch.full((1, 1), branch, device=device),
        tokenized_prompt=torch.zeros(1, 4, dtype=torch.long, device=device),
        tokenized_prompt_mask=torch.ones(1, 4, dtype=torch.bool, device=device),
    )


def _install_fake_cuda_graph(monkeypatch):
    """Serve a LoopGraphSampler on CPU by faking the capture API."""
    import contextlib

    replays = []

    class _FakeGraph:
        def replay(self):
            replays.append(1)

    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _FakeGraph)
    monkeypatch.setattr(torch.cuda, "graph", lambda graph: contextlib.nullcontext())
    return replays


def test_loop_graph_sampler_recaptures_when_a_scalar_changes(monkeypatch):
    """A scalar folded into the kernels must force a new capture."""
    from rlinf.models.embodiment.openpi.sampling.rtc_guidance import (
        LoopGraphSampler,
    )

    replays = _install_fake_cuda_graph(monkeypatch)
    runs = []

    def denoise(model, x, *, scale):
        del model
        runs.append(scale)
        return x * scale

    sampler = LoopGraphSampler(denoise)
    x = torch.ones(1, 1)
    first = sampler(None, x, scale=1.0)
    same = sampler(None, x, scale=1.0)
    changed = sampler(None, x, scale=2.0)

    # A capture warms the kernels twice and records once; a replay adds none.
    assert runs == [1.0, 1.0, 1.0, 2.0, 2.0, 2.0]
    assert len(replays) == 3
    assert torch.equal(first, torch.ones(1, 1))
    assert torch.equal(same, torch.ones(1, 1))
    assert torch.equal(changed, torch.full((1, 1), 2.0))


def test_loop_graph_sampler_rejects_non_scalar_arguments():
    """An argument the sampler cannot compare must fail instead of replaying."""
    from rlinf.models.embodiment.openpi.sampling.rtc_guidance import (
        LoopGraphSampler,
    )

    def denoise(model, x, *, scale):
        del model
        return x * scale

    sampler = LoopGraphSampler(denoise)

    with pytest.raises(TypeError, match="scalar keyword arguments only"):
        sampler(None, torch.ones(1, 1), scale=torch.ones(1))


def test_rtc_sampling_without_a_leftover_skips_the_captured_loop():
    """A request with no overlap runs eagerly, so it cannot seed the graph."""
    model = _BranchedVelocityPi0()
    calls = []

    def captured(*args, **kwargs):
        calls.append(1)
        raise AssertionError("a request with no leftover must not replay the graph")

    actions = sample_actions_with_rtc_guidance(
        model,
        _cfg_observation(0.0),
        RTCGuidanceContext(),
        num_steps=2,
        noise=torch.zeros(1, model.action_horizon, model.action_dim),
        guidance_mode="exact",
        denoise_fn=captured,
    )

    assert calls == []
    assert actions.shape == (1, model.action_horizon, model.action_dim)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_loop_graph_sampler_matches_the_eager_loop():
    from rlinf.models.embodiment.openpi.sampling.rtc_guidance import (
        LoopGraphSampler,
    )

    device = torch.device("cuda")
    model = _TensorVelocityPi0()
    plain = _device_observation(0.0, device)
    advantage = _device_observation(1.0, device)
    timesteps = rl_sampler.get_timesteps(4, device)
    noise = torch.zeros(1, model.action_horizon, model.action_dim, device=device)
    target = torch.zeros(1, model.action_horizon, model.action_dim, device=device)
    mask = torch.zeros(1, model.action_horizon, 1, device=device)

    def sample(denoise_fn):
        return denoise_fn(
            model,
            plain,
            advantage,
            timesteps,
            noise,
            target,
            mask,
            num_steps=4,
            guidance_clip=5.0,
            cfg_scale=0.5,
        )

    eager = sample(rtc_denoise_loop)
    graph_sampler = LoopGraphSampler(rtc_denoise_loop)
    captured = sample(graph_sampler)
    replayed = sample(graph_sampler)

    assert torch.equal(captured, eager)
    assert torch.equal(replayed, eager)
    assert replayed.data_ptr() != captured.data_ptr()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_loop_graph_sampler_recaptures_a_changed_scalar():
    """A graph folds ``guidance_clip`` in, so a new value must recapture."""
    from rlinf.models.embodiment.openpi.sampling.rtc_guidance import (
        LoopGraphSampler,
    )

    device = torch.device("cuda")
    model = _TensorVelocityPi0()
    plain = _device_observation(0.0, device)
    timesteps = rl_sampler.get_timesteps(4, device)
    noise = torch.zeros(1, model.action_horizon, model.action_dim, device=device)
    target = torch.ones(1, model.action_horizon, model.action_dim, device=device)
    mask = torch.ones(1, model.action_horizon, 1, device=device)

    def sample(denoise_fn, clip):
        return denoise_fn(
            model,
            plain,
            None,
            timesteps,
            noise,
            target,
            mask,
            num_steps=4,
            guidance_clip=clip,
            cfg_scale=0.0,
        )

    eager_low = sample(rtc_denoise_loop, 1.0)
    eager_high = sample(rtc_denoise_loop, 4.0)
    assert not torch.equal(eager_low, eager_high)

    graph_sampler = LoopGraphSampler(rtc_denoise_loop)
    assert torch.equal(sample(graph_sampler, 1.0), eager_low)
    assert torch.equal(sample(graph_sampler, 4.0), eager_high)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_euler_denoise_loop_replays_from_a_graph():
    from rlinf.models.embodiment.openpi.sampling.rtc_guidance import (
        LoopGraphSampler,
    )

    device = torch.device("cuda")
    model = _TensorVelocityPi0()
    plain = _device_observation(0.0, device)
    advantage = _device_observation(1.0, device)
    noise = torch.zeros(1, model.action_horizon, model.action_dim, device=device)

    def sample(denoise_fn):
        return denoise_fn(model, plain, advantage, noise, num_steps=4, cfg_scale=0.5)

    eager = sample(euler_denoise_loop)
    captured = sample(LoopGraphSampler(euler_denoise_loop))

    assert torch.equal(captured, eager)


@pytest.fixture
def attention_backend_switch():
    """Yield the setter and restore the process-wide backend afterwards."""
    from rlinf.models.embodiment.openpi.modules.utils import (
        attention_backend,
        set_attention_backend,
    )

    before = attention_backend()
    yield set_attention_backend
    set_attention_backend(before)


def _dummy_attention(num_heads=None, num_kv_heads=None):
    """Two-expert attention at toy size, like the prefix + action-expert pair."""
    from rlinf.models.embodiment.openpi.modules import gemma

    config = gemma.get_config("dummy")
    if num_heads is not None:
        config = dataclasses.replace(
            config, num_heads=num_heads, num_kv_heads=num_kv_heads
        )
    return gemma.Attention([config, config]).eval(), config


def _previous_attention(q, k, v, attn_mask, num_kv_heads, head_dim):
    """The implementation before the mask broadcast, kept as the parity oracle."""
    B, T = q.shape[0], q.shape[1]
    K = num_kv_heads
    G = q.shape[2] // K
    q = q * (head_dim**-0.5)
    q_r = q.reshape(B, T, K, G, head_dim)
    k_r = k.reshape(B, k.shape[1], K, head_dim)
    v_r = v.reshape(B, v.shape[1], K, head_dim)
    logits = torch.einsum("BTKGH,BSKH->BKGTS", q_r.float(), k_r.float())
    mask_for_logits = attn_mask[:, :, None, :, :].expand_as(logits).bool()
    masked_logits = logits.masked_fill(~mask_for_logits, -2.3819763e38)
    probs = torch.softmax(masked_logits, dim=-1).to(q.dtype)
    encoded = torch.einsum("BKGTS,BSKH->BTKGH", probs, v_r.to(q.dtype))
    return encoded.reshape(B, T, K * G, head_dim)


def _reference_attention(q, k, v, attn_mask):
    """Head-by-head attention, so the GQA grouping is checked independently."""
    B, T, heads, head_dim = q.shape
    group = heads // k.shape[2]
    out = torch.zeros_like(q)
    for head in range(heads):
        kv_head = head // group
        scores = torch.einsum("btd,bsd->bts", q[:, :, head], k[:, :, kv_head])
        scores = (scores * head_dim**-0.5).masked_fill(~attn_mask[:, 0], float("-inf"))
        out[:, :, head] = torch.einsum(
            "bts,bsd->btd", scores.softmax(-1), v[:, :, kv_head]
        )
    return out


def test_gemma_attention_eager_keeps_the_previous_numbers():
    attention, config = _dummy_attention()
    torch.manual_seed(0)
    q = torch.randn(2, 5, config.num_heads, config.head_dim) * 0.3
    k = torch.randn(2, 7, config.num_kv_heads, config.head_dim) * 0.3
    v = torch.randn(2, 7, config.num_kv_heads, config.head_dim) * 0.3
    mask = torch.ones(2, 1, 5, 7, dtype=torch.bool)
    mask[:, :, 3:, 5:] = False

    with torch.no_grad():
        actual = attention._attend_eager(q, k, v, mask, q.dtype)
    expected = _previous_attention(q, k, v, mask, config.num_kv_heads, config.head_dim)

    assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    ("dtype", "atol"), [(torch.float32, 1e-5), (torch.bfloat16, 3e-3)]
)
def test_gemma_attention_paths_match_the_reference(dtype, atol):
    attention, config = _dummy_attention(num_heads=4, num_kv_heads=2)
    torch.manual_seed(0)
    q = torch.randn(2, 5, config.num_heads, config.head_dim, dtype=dtype) * 0.3
    k = torch.randn(2, 7, config.num_kv_heads, config.head_dim, dtype=dtype) * 0.3
    v = torch.randn(2, 7, config.num_kv_heads, config.head_dim, dtype=dtype) * 0.3
    # Every query keeps at least one key, so no row is fully masked.
    mask = torch.ones(2, 1, 5, 7, dtype=torch.bool)
    mask[:, :, 3:, 5:] = False

    with torch.no_grad():
        eager = attention._attend_eager(q, k, v, mask, dtype)
        sdpa = attention._attend_sdpa(q, k, v, mask)
    expected = _reference_attention(q.float(), k.float(), v.float(), mask)

    assert sdpa.dtype == dtype
    for actual in (eager, sdpa):
        torch.testing.assert_close(actual.float(), expected, atol=atol, rtol=1e-2)


def test_gemma_attention_masked_keys_cannot_leak_into_the_output():
    attention, config = _dummy_attention()
    torch.manual_seed(0)
    q = torch.randn(1, 4, config.num_heads, config.head_dim) * 0.3
    k = torch.randn(1, 6, config.num_kv_heads, config.head_dim) * 0.3
    v = torch.randn(1, 6, config.num_kv_heads, config.head_dim) * 0.3
    mask = torch.ones(1, 1, 4, 6, dtype=torch.bool)
    mask[:, :, :, 4:] = False
    poisoned = v.clone()
    poisoned[:, 4:] = 1e4

    with torch.no_grad():
        eager_before = attention._attend_eager(q, k, v, mask, q.dtype)
        sdpa_before = attention._attend_sdpa(q, k, v, mask)
        eager_after = attention._attend_eager(q, k, poisoned, mask, q.dtype)
        sdpa_after = attention._attend_sdpa(q, k, poisoned, mask)

    assert torch.equal(eager_after, eager_before)
    assert torch.equal(sdpa_after, sdpa_before)


def test_gemma_attention_sdpa_serves_the_full_sequence_pass_only(
    attention_backend_switch, monkeypatch
):
    from rlinf.models.embodiment.openpi.modules import gemma

    attention, config = _dummy_attention()
    calls = []
    real_sdpa = gemma.F.scaled_dot_product_attention

    def counting_sdpa(*args, **kwargs):
        calls.append(1)
        return real_sdpa(*args, **kwargs)

    monkeypatch.setattr(gemma.F, "scaled_dot_product_attention", counting_sdpa)
    torch.manual_seed(0)
    prefix = torch.randn(1, 4, config.width)
    mask = torch.ones(1, 1, 4, 4, dtype=torch.bool)
    positions = torch.arange(4)[None]

    attention_backend_switch("eager")
    with torch.no_grad():
        attention([prefix, None], positions, mask)
    assert not calls, "the eager backend must not reach the fused kernel"

    attention_backend_switch("sdpa")
    with torch.no_grad():
        attention([prefix, None], positions, mask)
    assert calls, "the full-sequence pass must use the fused kernel"

    calls.clear()
    suffix = torch.randn(1, 2, config.width)
    cache = (
        torch.randn(1, 4, config.num_kv_heads, config.head_dim),
        torch.randn(1, 4, config.num_kv_heads, config.head_dim),
    )
    with torch.no_grad():
        attention(
            [None, suffix],
            positions[:, :2],
            torch.ones(1, 1, 2, 6, dtype=torch.bool),
            kv_cache=cache,
        )
    assert not calls, "an incremental step must keep the eager math"

    with torch.enable_grad():
        attention([prefix, None], positions, mask)
    assert not calls, "autograd must keep the eager math"


def test_set_attention_backend_rejects_an_unknown_name(attention_backend_switch):
    with pytest.raises(ValueError, match="eager.*sdpa"):
        attention_backend_switch("flash")


def test_advantage_prompts_match_the_cfg_training_suffix():
    assert advantage_prompts(["sort the objects"], "positive") == [
        "sort the objects\nAdvantage: positive"
    ]
    assert advantage_prompts(["sort the objects"], "negative") == [
        "sort the objects\nAdvantage: negative"
    ]
    with pytest.raises(ValueError, match="guidance_type"):
        advantage_prompts(["sort the objects"], "no_guide")


def test_cfg_guidance_observation_is_skipped_at_zero_scale():
    def env_obs_to_observation(env_obs):
        raise AssertionError("cfgrl_guidance_scale=0 must not build a second branch")

    evaluator = SimpleNamespace(
        cfgrl_guidance_scale=0.0,
        guidance_type="positive",
        env_obs_to_observation=env_obs_to_observation,
    )

    assert (
        Pi0Eval._guidance_observation(evaluator, {"task_descriptions": ["sort"]})
        is None
    )


def test_cfg_guidance_observation_appends_the_advantage_suffix():
    seen = {}

    def env_obs_to_observation(env_obs):
        seen.update(env_obs)
        return _cfg_observation(1.0)

    evaluator = SimpleNamespace(
        cfgrl_guidance_scale=0.5,
        guidance_type="positive",
        env_obs_to_observation=env_obs_to_observation,
    )
    env_obs = {
        "states": np.zeros((1, 23), dtype=np.float32),
        "task_descriptions": ["sort"],
    }

    observation = Pi0Eval._guidance_observation(evaluator, env_obs)

    assert observation is not None
    assert seen["task_descriptions"] == ["sort\nAdvantage: positive"]
    assert env_obs["task_descriptions"] == ["sort"]


def _stub_apxinf_robo(monkeypatch, resolved_tactics=None):
    """Install a fake ``apxinf_robo`` and record what ``_load_model`` asks it for."""
    seen = {}

    def load_bare_model(path, **kwargs):
        seen["path"] = path
        seen["kwargs"] = kwargs
        return _FakeApxInfModel()

    def resolve_tactics(device, precision, **kwargs):
        seen["resolve"] = {"device": device, "precision": precision, **kwargs}
        return resolved_tactics

    module = ModuleType("apxinf_robo")
    module.load_bare_model = load_bare_model
    engine = ModuleType("apxinf_robo.engine")
    engine.resolve_tactics = resolve_tactics
    module.engine = engine
    monkeypatch.setitem(sys.modules, "apxinf_robo", module)
    monkeypatch.setitem(sys.modules, "apxinf_robo.engine", engine)
    return seen


def test_apxinf_loads_through_the_apxinf_robo_l1_entry_point(monkeypatch):
    seen = _stub_apxinf_robo(monkeypatch)

    OpenPIApxInfAdapter(_apxinf_model_cfg(), "cpu", processor=_FakeApxInfProcessor())

    assert seen["path"] == Path("/not/loaded/in/unit/test")
    kwargs = seen["kwargs"]
    assert kwargs["model"] == "pi05"
    assert kwargs["device"] == "cpu"
    assert kwargs["precision"] == "bf16"
    assert kwargs["action_horizon"] == 10
    assert kwargs["num_flow_steps"] == 5
    assert kwargs["sampling_seed"] == 0
    # Left out so load_bare_model selects the tuned tactics.
    assert "tactics" not in kwargs
    assert "resolve" not in seen


def test_apxinf_a_configured_tactics_file_wins_over_the_default_selection(monkeypatch):
    seen = _stub_apxinf_robo(monkeypatch)

    OpenPIApxInfAdapter(
        _apxinf_model_cfg(tactics="/mine.json"), "cpu", processor=_FakeApxInfProcessor()
    )

    assert seen["kwargs"]["tactics"] == "/mine.json"
    assert "resolve" not in seen


def test_apxinf_an_explicit_weights_file_resolves_tactics_from_the_checkpoint_dir(
    monkeypatch,
):
    seen = _stub_apxinf_robo(monkeypatch, resolved_tactics="/ckpt/tactics.json")

    OpenPIApxInfAdapter(
        _apxinf_model_cfg(checkpoint="/ckpt/model-00001-of-00002.safetensors"),
        "cpu",
        processor=_FakeApxInfProcessor(),
    )

    # The weights file goes to the loader, the directory to the tactics lookup:
    # keying the lookup on the file would miss a checkpoint-local tactics.json.
    assert seen["path"] == Path("/ckpt/model-00001-of-00002.safetensors")
    assert seen["resolve"]["model_dir"] == Path("/not/loaded/in/unit/test")
    assert seen["resolve"]["precision"] == "bf16"
    assert seen["kwargs"]["tactics"] == "/ckpt/tactics.json"


def test_apxinf_a_missing_apxinf_robo_names_what_to_install(monkeypatch):
    # ``None`` in sys.modules is how CPython marks an import as unavailable.
    monkeypatch.setitem(sys.modules, "apxinf_robo", None)

    with pytest.raises(ImportError, match="apxinf_robo"):
        OpenPIApxInfAdapter(
            _apxinf_model_cfg(), "cpu", processor=_FakeApxInfProcessor()
        )


# PhyAI rollout backend. Workers are built through their constructor; only Ray
# placement, the weight-sync transport, and the PhyAI engine are faked.

_PHYAI_INSTALLED = importlib.util.find_spec("phyai") is not None
_requires_phyai = pytest.mark.skipif(
    not _PHYAI_INSTALLED, reason="PhyAI is not installed"
)


def _phyai_cfg(
    *,
    only_eval=False,
    openpi=None,
    phyai=None,
    algorithm=None,
    collect_transitions=False,
    rollout_model=None,
    ckpt_path=None,
):
    model = {
        "model_type": "openpi",
        "model_path": "/checkpoint",
        "precision": "bf16",
        "num_action_chunks": 5,
        "action_dim": 7,
        "num_steps": 3,
        "add_value_head": True,
        "openpi": {
            "config_name": "pi05_libero",
            "action_horizon": 10,
            "model_action_dim": 32,
            "max_token_len": 200,
            "num_images_in_input": 2,
            "value_after_vlm": True,
            **(openpi or {}),
        },
    }
    env = {"rollout_epoch": 1, "total_num_envs": 2, "max_steps_per_rollout_epoch": 10}
    cfg = {
        "runner": {
            "only_eval": only_eval,
            "val_check_interval": -1,
            "ckpt_path": ckpt_path,
        },
        "env": {"group_name": "EnvGroup", "train": env, "eval": dict(env)},
        "actor": {"group_name": "ActorGroup", "model": model},
        "rollout": {
            "group_name": "RolloutGroup",
            "pipeline_stage_num": 1,
            "collect_transitions": collect_transitions,
            "model": {**model, **(rollout_model or {})},
            "phyai": {"plugin": "pi05", **(phyai or {})},
        },
        "weight_syncer": {
            "type": "bucket",
            "bucket": {
                "bucket_size": 1 << 20,
                "bucket_dtype": None,
                "bucket_device": "cpu",
            },
        },
    }
    if algorithm is not None:
        cfg["algorithm"] = algorithm
    cfg = OmegaConf.create(cfg)
    # Hydra-composed configs are in struct mode, so missing keys raise.
    OmegaConf.set_struct(cfg, True)
    return cfg


class _OneGpuPlacement:
    def __init__(self, cfg, cluster):
        del cfg, cluster

    def get_world_size(self, component):
        del component
        return 1


def _build_phyai_worker(monkeypatch, cfg):
    """Build rank 0 of a one-GPU PhyAI rollout group without starting Ray."""

    def init_scheduler_side(worker):
        worker._rank = 0
        worker._world_size = 1
        worker._group_name = "RolloutGroup"
        worker.global_accelerator_ids = [0]
        worker._logger = logging.getLogger("phyai-test")
        worker._stacklevel = 1

    monkeypatch.setattr(Worker, "__init__", init_scheduler_side)
    monkeypatch.setattr(phyai_rollout_worker, "Cluster", lambda: None)
    monkeypatch.setattr(
        phyai_rollout_worker, "HybridComponentPlacement", _OneGpuPlacement
    )
    return PhyAIRolloutWorker(cfg)


class _FakePhyAIEngine:
    """Records what the worker asks of a PhyAI engine and returns ``result``."""

    def __init__(self, args=None):
        self.args = args
        self.kernel_env = os.environ.get("PHYAI_KERNEL_CONFIG")
        self.result = None
        self.requests = []
        self.events = []

    def step(self, request):
        self.requests.append(request)
        return self.result

    def rollout_step(self, request):
        self.requests.append(request)
        return self.result

    def begin_weight_update(self):
        self.events.append("begin")

    def update_weights(self, state_dict):
        self.events.append(("update", state_dict))

    def finish_weight_update(self, version=None):
        self.events.append(("finish", version))
        return SimpleNamespace(loaded=[])

    def abort_weight_update(self):
        self.events.append("abort")


def _phyai_input_transform(sample):
    base = np.asarray(sample["observation/image"], dtype=np.uint8)
    wrist = np.asarray(sample["observation/wrist_image"], dtype=np.uint8)
    state = np.asarray(sample["observation/state"], dtype=np.float64) / 10
    prompt_length = min(len(sample["prompt"]), 8)
    return {
        "image": {
            IMAGE_KEYS[0]: base,
            IMAGE_KEYS[1]: wrist,
            IMAGE_KEYS[2]: np.zeros_like(base),
        },
        "image_mask": {
            IMAGE_KEYS[0]: np.bool_(True),
            IMAGE_KEYS[1]: np.bool_(True),
            IMAGE_KEYS[2]: np.bool_(False),
        },
        "state": state,
        "tokenized_prompt": np.arange(8, dtype=np.int64),
        "tokenized_prompt_mask": np.arange(8) < prompt_length,
    }


def _phyai_output_transform(sample):
    return {"actions": sample["actions"][..., :7] + sample["state"][0]}


def _phyai_env_obs(batch_size=2):
    image_size = batch_size * 224 * 224 * 3
    main_images = torch.arange(image_size, dtype=torch.int64)
    wrist_images = torch.arange(image_size, dtype=torch.int64).flip(0)
    return {
        "main_images": main_images.remainder(251)
        .to(torch.uint8)
        .view(batch_size, 224, 224, 3),
        "wrist_images": wrist_images.remainder(251)
        .to(torch.uint8)
        .view(batch_size, 224, 224, 3),
        "states": torch.arange(batch_size * 8, dtype=torch.float32).view(batch_size, 8),
        "task_descriptions": ["pick", "place"][:batch_size],
    }


def _phyai_rollout_result(batch_size=2):
    return SimpleNamespace(
        actions=torch.arange(batch_size * 10 * 32, dtype=torch.float32).view(
            batch_size, 10, 32
        ),
        chains=torch.arange(batch_size * 4 * 10 * 32, dtype=torch.float32).view(
            batch_size, 4, 10, 32
        ),
        transition_logprobs=torch.arange(
            batch_size * 3 * 10 * 32, dtype=torch.float32
        ).view(batch_size, 3, 10, 32),
        raw_values=torch.tensor([[1.0], [2.0]]),
    )


def _init_phyai_worker(monkeypatch, cfg):
    """Build a PhyAI worker and run ``init_worker`` against a fake engine."""
    import phyai.engine
    import phyai.engine_config
    import phyai.models.pi05.main_pi05

    engines = []

    def make_engine(args):
        engines.append(_FakePhyAIEngine(args))
        return engines[-1]

    # Record the constructor arguments instead of validating them on a CPU host.
    for module, name in [
        (phyai.engine_config, "RuntimeConfig"),
        (phyai.engine_config, "DeviceConfig"),
        (phyai.engine_config, "EngineConfig"),
        (phyai.models.pi05.main_pi05, "PI05Args"),
        (phyai.engine, "EngineArgs"),
    ]:
        monkeypatch.setattr(module, name, SimpleNamespace)
    monkeypatch.setattr(phyai.engine, "Engine", make_engine)

    transform_calls = []

    def build_transforms(model_path, config_name, data_kwargs=None):
        transform_calls.append((model_path, config_name, data_kwargs))
        return [_phyai_input_transform], [_phyai_output_transform]

    # The real builder reads normalization stats from the checkpoint directory.
    monkeypatch.setattr(
        phyai_rollout_worker, "build_openpi_transforms", build_transforms
    )
    monkeypatch.setattr(Worker, "torch_device_type", "cpu")
    worker = _build_phyai_worker(monkeypatch, cfg)
    worker.init_worker()
    return worker, engines[0], transform_calls


def test_phyai_worker_rejects_an_unknown_engine_plugin(monkeypatch):
    with pytest.raises(NotImplementedError, match="pi05"):
        _build_phyai_worker(monkeypatch, _phyai_cfg(phyai={"plugin": "unknown"}))


def test_phyai_eval_worker_accepts_a_config_without_algorithm(monkeypatch):
    # Standalone evaluation configs have no algorithm section.
    worker = _build_phyai_worker(monkeypatch, _phyai_cfg(only_eval=True))

    assert worker.only_eval
    assert not worker.enable_rlt
    assert worker.weight_syncer is None


@pytest.mark.parametrize(
    ("collect_transitions", "loss_type", "expected"),
    [
        (False, "actor_critic", False),
        (True, "actor_critic", True),
        (True, "rlt_ac", False),
    ],
)
def test_phyai_worker_sends_raw_transition_obs_only_when_the_actor_reads_them(
    monkeypatch, collect_transitions, loss_type, expected
):
    cfg = _phyai_cfg(
        collect_transitions=collect_transitions,
        algorithm={"loss_type": loss_type},
    )
    worker = _build_phyai_worker(monkeypatch, cfg)

    assert worker.collect_raw_transition_obs is expected


def test_phyai_evaluate_routes_each_pipeline_stage_through_the_env_channel(
    monkeypatch,
):
    class _AsyncResult:
        def __init__(self, value):
            self.value = value

        async def async_wait(self):
            return self.value

    cfg = _phyai_cfg(only_eval=True)
    cfg.rollout.pipeline_stage_num = 2
    cfg.env.eval.total_num_envs = 4
    cfg.env.eval.max_steps_per_rollout_epoch = 5
    worker = _build_phyai_worker(monkeypatch, cfg)

    recv_calls = []
    send_calls = []
    predict_calls = []

    def recv_from(**kwargs):
        recv_calls.append(kwargs)
        stage_id = kwargs["route_key"]
        chunks = [
            {
                "obs": {
                    "states": torch.tensor([[stage_id * 2 + offset]]),
                    "task_descriptions": [f"stage-{stage_id}-{offset}"],
                },
                "final_obs": {"states": torch.tensor([[99]])},
                "rlt_switch_flags": torch.ones(1, dtype=torch.bool),
                "intervene_flags": torch.ones(1, dtype=torch.bool),
            }
            for offset in range(2)
        ]
        assert all(kwargs["infer_batch_size_fn"](chunk) == 1 for chunk in chunks)
        merged = kwargs["merge_fn"](chunks)
        assert set(merged) == {"obs"}
        return _AsyncResult(merged)

    def predict(obs, mode):
        predict_calls.append((obs, mode))
        return torch.zeros(2, 1, 1), {}

    # The channel transport and inference are out of scope here.
    monkeypatch.setattr(worker, "recv_from", recv_from)
    monkeypatch.setattr(worker, "send_to", lambda **kwargs: send_calls.append(kwargs))
    monkeypatch.setattr(worker, "predict", predict)

    asyncio.run(inspect.unwrap(PhyAIRolloutWorker.evaluate)(worker, "input", "output"))

    assert [call["route_key"] for call in recv_calls] == [0, 1]
    assert all(call["group_name"] == "EnvGroup" for call in recv_calls)
    assert all(call["channel"] == "input" for call in recv_calls)
    assert all(call["tag"] == "eval_rollout_results" for call in recv_calls)
    assert all(call["batch_size"] == 2 for call in recv_calls)
    assert len(predict_calls) == 2
    for stage_id, (obs, mode) in enumerate(predict_calls):
        assert mode == "eval"
        assert torch.equal(
            obs["states"], torch.tensor([[stage_id * 2], [stage_id * 2 + 1]])
        )
        assert obs["task_descriptions"] == [
            f"stage-{stage_id}-0",
            f"stage-{stage_id}-1",
        ]
    assert [call["route_key"] for call in send_calls] == [0, 1]
    assert all(call["group_name"] == "EnvGroup" for call in send_calls)
    assert all(call["channel"] == "output" for call in send_calls)
    assert all(call["tag"] == "eval_rollout_results" for call in send_calls)
    assert all(call["batch_size"] == 2 for call in send_calls)
    assert all(call["data"].device.type == "cpu" for call in send_calls)
    assert all(call["data"].is_contiguous() for call in send_calls)


def _phyai_worker_with_engine(monkeypatch):
    worker = _build_phyai_worker(monkeypatch, _phyai_cfg())
    engine = _FakePhyAIEngine()
    # Stands in for init_worker, which needs the PhyAI package.
    worker._engine = engine
    worker._weight_target = phyai_rollout_worker._PhyAIWeightTarget(engine)
    return worker, engine


def _broadcast_buckets(monkeypatch, worker, buckets):
    """Deliver ``buckets`` in order through the worker's weight broadcast."""

    class _Pending:
        def __init__(self, value):
            self.value = value

        async def async_wait(self):
            if isinstance(self.value, Exception):
                raise self.value
            return self.value

    pending = iter(buckets)
    monkeypatch.setattr(
        worker, "broadcast", lambda *args, **kwargs: _Pending(next(pending))
    )


def _bucket_header(total_buckets, version):
    return {
        "total_buckets": torch.tensor(total_buckets),
        "syncer_version": torch.tensor(version),
    }


@pytest.mark.parametrize("has_accelerator", [False, True])
def test_phyai_weight_sync_loads_every_bucket_in_phyai_layout(
    monkeypatch, has_accelerator
):
    worker, engine = _phyai_worker_with_engine(monkeypatch)
    empty_cache = MagicMock()
    worker.torch_platform = (
        SimpleNamespace(empty_cache=empty_cache) if has_accelerator else None
    )
    qkv = torch.arange(18, dtype=torch.float32).reshape(6, 3)
    gating = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    value_bias = torch.ones(4)
    _broadcast_buckets(
        monkeypatch,
        worker,
        [
            {
                **_bucket_header(total_buckets=2, version=7),
                "model.img.encoder.layers.0.attn.in_proj_weight": qkv,
            },
            {
                "model.llm.layers.0.mlps.1.w_gating": gating,
                "value_head.mlp.0.bias": value_bias,
            },
        ],
    )

    asyncio.run(inspect.unwrap(PhyAIRolloutWorker.sync_model_from_actor)(worker))

    assert engine.events[0] == "begin"
    assert [event[0] for event in engine.events[1:3]] == ["update", "update"]
    assert engine.events[3] == ("finish", 7)
    assert worker.version == 7
    weights = {**engine.events[1][1], **engine.events[2][1]}
    vision_prefix = (
        "paligemma_with_expert.paligemma.model.vision_tower.vision_model."
        "encoder.layers.0.self_attn"
    )
    assert torch.equal(weights[f"{vision_prefix}.q_proj.weight"], qkv[:2])
    assert torch.equal(weights[f"{vision_prefix}.k_proj.weight"], qkv[2:4])
    assert torch.equal(weights[f"{vision_prefix}.v_proj.weight"], qkv[4:])
    expert_prefix = "paligemma_with_expert.gemma_expert.model.layers.0.mlp"
    assert torch.equal(weights[f"{expert_prefix}.gate_proj.weight"], gating[0].T)
    assert torch.equal(weights[f"{expert_prefix}.up_proj.weight"], gating[1].T)
    assert weights["value_head.mlp.0.bias"] is value_bias
    if has_accelerator:
        empty_cache.assert_called_once_with()
    else:
        empty_cache.assert_not_called()


def test_phyai_weight_sync_aborts_and_keeps_the_version_when_a_bucket_fails(
    monkeypatch,
):
    worker, engine = _phyai_worker_with_engine(monkeypatch)
    _broadcast_buckets(
        monkeypatch,
        worker,
        [
            {
                **_bucket_header(total_buckets=2, version=7),
                "value_head.mlp.0.bias": torch.ones(4),
            },
            ConnectionError("actor rank 0 went away"),
        ],
    )

    with pytest.raises(ConnectionError, match="went away"):
        asyncio.run(inspect.unwrap(PhyAIRolloutWorker.sync_model_from_actor)(worker))

    assert [
        event if isinstance(event, str) else event[0] for event in engine.events
    ] == [
        "begin",
        "update",
        "abort",
    ]
    assert worker.version == 0


@_requires_phyai
@pytest.mark.parametrize("only_eval", [False, True])
@pytest.mark.parametrize(
    "kernel_config",
    [
        None,
        "~/phyai-kernel.yaml",
        {
            "schema": "phyai.kernel/v1",
            "profile": "static",
            "defaults": {"fallback": "error"},
            "overrides": [],
        },
    ],
)
def test_phyai_init_builds_the_engine_from_the_model_config(
    monkeypatch, tmp_path, only_eval, kernel_config
):
    monkeypatch.setenv("PHYAI_KERNEL_CONFIG", "/environment/kernel.yaml")
    trained_weight = torch.ones(4, 4)
    ckpt_path = tmp_path / "trained.pt"
    torch.save({"model.state_proj.weight": trained_weight}, ckpt_path)
    cfg = _phyai_cfg(
        only_eval=only_eval,
        ckpt_path=str(ckpt_path),
        phyai={"params_dtype": "bf16", "kernel_config": kernel_config},
        rollout_model={"model_path": "/rollout-checkpoint", "num_action_chunks": 10},
    )

    worker, engine, transform_calls = _init_phyai_worker(monkeypatch, cfg)

    # An inline kernel policy hides the environment override from the engine only.
    assert engine.kernel_env == (
        None if isinstance(kernel_config, dict) else "/environment/kernel.yaml"
    )
    assert os.environ["PHYAI_KERNEL_CONFIG"] == "/environment/kernel.yaml"
    engine_args = engine.args
    if isinstance(kernel_config, dict):
        assert engine_args.config.kernel.policy_config == kernel_config
        assert engine_args.config.kernel.config_path is None
    else:
        expected_path = str(Path(kernel_config).expanduser()) if kernel_config else None
        assert engine_args.config.kernel.config_path == expected_path
        assert engine_args.config.kernel.policy_config is None
    plugin_args = engine_args.plugin_args
    plugin_cfg = plugin_args.config
    assert engine_args.config.device.params_dtype is torch.bfloat16
    assert plugin_args.checkpoint_dir == "/rollout-checkpoint"
    assert plugin_cfg.chunk_size == 10
    assert plugin_cfg.max_action_dim == 32
    assert plugin_cfg.num_inference_steps == 3
    assert plugin_cfg.critic_action_chunk is None
    assert plugin_cfg.add_value_head
    assert plugin_cfg.value_after_vlm
    # Training keeps the actor's model and takes only the path from rollout.model.
    assert worker.model_cfg.num_action_chunks == (10 if only_eval else 5)
    assert transform_calls == [("/rollout-checkpoint", "pi05_libero", None)]
    assert engine.events[0] == "begin"
    assert engine.events[1][0] == "update"
    assert torch.equal(engine.events[1][1]["state_proj.weight"], trained_weight)
    assert engine.events[2] == ("finish", None)


@_requires_phyai
def test_phyai_eval_sends_the_preprocessed_observation_to_the_engine(monkeypatch):
    worker, engine, _ = _init_phyai_worker(monkeypatch, _phyai_cfg(only_eval=True))
    env_obs = _phyai_env_obs()
    engine.result = _phyai_rollout_result().actions

    actions, result = inspect.unwrap(PhyAIRolloutWorker.predict)(
        worker, env_obs, mode="eval"
    )

    (request,) = engine.requests
    assert torch.equal(request.input_ids, torch.arange(8).expand(2, -1))
    assert torch.equal(request.lang_lens, torch.tensor([4, 5]))
    assert request.pixel_values.shape[1] == 2
    assert request.pixel_values.dtype is torch.float32
    assert request.pixel_values.is_contiguous()
    for index, images in enumerate((env_obs["main_images"], env_obs["wrist_images"])):
        normalized = images.to(torch.float32) / 255 * 2 - 1
        assert torch.equal(
            request.pixel_values[:, index], normalized.permute(0, 3, 1, 2)
        )
    normalized_state = env_obs["states"] / 10
    assert torch.equal(
        actions, engine.result[:, :5, :7] + normalized_state[:, :1, None]
    )
    assert result["prev_logprobs"] is None
    assert result["prev_values"] is None


@_requires_phyai
def test_phyai_train_predict_returns_the_actor_replay_contract(monkeypatch):
    batch_size = 2
    cfg = _phyai_cfg(
        openpi={"noise_method": "flow_sde", "noise_level": 0.5, "ignore_last": True}
    )
    worker, engine, _ = _init_phyai_worker(monkeypatch, cfg)
    env_obs = _phyai_env_obs(batch_size)
    rollout_result = _phyai_rollout_result(batch_size)
    engine.result = rollout_result

    def select_denoise_step(low, high):
        # ignore_last leaves the final of the three steps out of the draw.
        assert (low, high) == (0, 1)
        return 1

    monkeypatch.setattr(phyai_rollout_worker.random, "randint", select_denoise_step)

    actions, result = inspect.unwrap(PhyAIRolloutWorker.predict)(
        worker, env_obs, mode="train"
    )

    normalized_state = env_obs["states"] / 10
    model_actions = rollout_result.actions
    expected_actions = model_actions[:, :5, :7] + normalized_state[:, :1, None]
    (request,) = engine.requests
    assert request.pixel_values.dtype is torch.float32
    assert request.noise is None
    assert request.step_noise is None
    torch.testing.assert_close(
        request.sigmas, torch.tensor([[0.0, math.sqrt(0.5), 0.0]]).expand(2, -1)
    )
    assert actions.shape == (batch_size, 5, 7)
    assert torch.equal(actions, expected_actions)
    assert torch.equal(
        result["prev_logprobs"], rollout_result.transition_logprobs[:, 1, :5, :7]
    )
    assert torch.equal(result["prev_values"], torch.tensor([[1.0], [2.0]]))
    forward_inputs = result["forward_inputs"]
    assert torch.equal(forward_inputs["chains"], rollout_result.chains)
    assert forward_inputs["denoise_inds"].eq(1).all()
    assert torch.equal(
        forward_inputs["obs_state"],
        torch.nn.functional.pad(normalized_state, (0, 24)),
    )
    assert torch.equal(
        forward_inputs["tokenized_prompt"], torch.arange(8).expand(2, -1)
    )
    assert torch.equal(
        forward_inputs["tokenized_prompt_mask"],
        torch.arange(8)[None] < torch.tensor([[4], [5]]),
    )
    assert torch.equal(forward_inputs["action"], actions.reshape(batch_size, -1))
    assert torch.equal(
        forward_inputs["model_action"], model_actions.reshape(batch_size, -1)
    )
    for key, image in zip(
        IMAGE_KEYS,
        (
            env_obs["main_images"],
            env_obs["wrist_images"],
            torch.zeros_like(env_obs["main_images"]),
        ),
        strict=True,
    ):
        assert torch.equal(
            forward_inputs[f"obs_image__{key}"], image.to(torch.float32) / 255 * 2 - 1
        )
        assert torch.equal(
            forward_inputs[f"obs_image_mask__{key}"],
            torch.full((batch_size,), key != IMAGE_KEYS[2]),
        )


@_requires_phyai
def test_phyai_train_predict_defaults_to_deterministic_denoising(monkeypatch):
    worker, engine, _ = _init_phyai_worker(monkeypatch, _phyai_cfg())
    engine.result = _phyai_rollout_result()

    inspect.unwrap(PhyAIRolloutWorker.predict)(worker, _phyai_env_obs(), mode="train")

    (request,) = engine.requests
    assert request.sigmas.eq(0).all()


@pytest.fixture
def phyai_example_cfg(monkeypatch):
    from hydra import compose, initialize_config_dir

    config_dir = Path(__file__).resolve().parents[2] / "examples/embodiment/config"
    monkeypatch.setenv("EMBODIED_PATH", str(config_dir.parent))
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        return compose(config_name="libero_spatial_ppo_openpi_pi05_phyai")


def test_phyai_example_config_validates_and_shares_the_actor_checkpoint(
    phyai_example_cfg,
):
    validate_embodied_cfg(phyai_example_cfg)

    assert (
        phyai_example_cfg.rollout.model.model_path
        == phyai_example_cfg.actor.model.model_path
    )


def test_phyai_training_requires_bucket_weight_sync(phyai_example_cfg):
    phyai_example_cfg.weight_syncer.type = "patch"

    with pytest.raises(AssertionError, match="weight_syncer.type='bucket'.*'patch'"):
        validate_embodied_cfg(phyai_example_cfg)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("algorithm.loss_type", "embodied_dagger"),
        ("algorithm.loss_type", "rlt_ac"),
        ("algorithm.loss_type", "rlt_td3"),
        ("algorithm.adv_type", "opd"),
    ],
)
def test_phyai_training_rejects_unsupported_algorithms(phyai_example_cfg, path, value):
    if path == "algorithm.adv_type":
        phyai_example_cfg.algorithm.recompute_logprobs = False
    OmegaConf.update(phyai_example_cfg, path, value)

    with pytest.raises(AssertionError, match=f"rollout_backend='phyai', got '{value}'"):
        validate_embodied_cfg(phyai_example_cfg)


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        ("actor.model.add_value_head", False, "add_value_head=True"),
        ("actor.model.openpi.value_after_vlm", False, "value_after_vlm=True"),
        ("actor.model.openpi.value_vlm_mode", "last_token", "'last_token'"),
        ("actor.model.openpi.joint_logprob", True, "joint_logprob=False"),
        ("actor.model.openpi.noise_method", "flow_noise", "got 'flow_noise'"),
        ("actor.model.openpi.noise_level", -0.1, "noise_level.*got -0.1"),
        ("actor.model.openpi.noise_level", float("nan"), "noise_level.*got nan"),
        ("actor.model.openpi.num_images_in_input", 1, "num_images_in_input=2"),
    ],
)
def test_phyai_training_validates_the_actor_model(
    phyai_example_cfg, path, value, message
):
    OmegaConf.update(phyai_example_cfg, path, value)

    with pytest.raises(AssertionError, match=message):
        validate_embodied_cfg(phyai_example_cfg)


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        ("pi05", False, "model.pi05=True"),
        ("openpi.paligemma_variant", "gemma_3b", "paligemma_variant='gemma_2b'"),
        (
            "openpi.action_expert_variant",
            "gemma_1b",
            "action_expert_variant='gemma_300m'",
        ),
        ("openpi.num_images_in_input", 4, "num_images_in_input in \\[1, 3\\]"),
    ],
)
def test_phyai_eval_validates_the_engine_plugin_model(
    phyai_example_cfg, path, value, message
):
    phyai_example_cfg.runner.only_eval = True
    OmegaConf.update(phyai_example_cfg.rollout.model, path, value)

    with pytest.raises(AssertionError, match=message):
        validate_embodied_cfg(phyai_example_cfg)


def test_phyai_eval_requires_a_nonempty_openpi_config_name(phyai_example_cfg):
    phyai_example_cfg.runner.only_eval = True
    phyai_example_cfg.rollout.model.openpi.config_name = ""

    with pytest.raises(ValueError, match="rollout.model.openpi.config_name"):
        validate_embodied_cfg(phyai_example_cfg)


def _cosmos3_sglang_cfg(batching_max_size=None):
    server = (
        {} if batching_max_size is None else {"batching_max_size": batching_max_size}
    )
    return OmegaConf.create(
        {
            "rollout": {
                "model": {"num_action_chunks": 16},
                "sglang": {"server": server},
            },
            "env": {"eval": {"env_type": "libero"}},
        }
    )


def test_cosmos3_sglang_requests_group_envs_by_prompt_up_to_the_server_batch():
    # The Cosmos3 server rejects a batch whose prompts tokenize to different
    # lengths, and one larger than its --batching-max-size.
    from rlinf.models.embodiment.cosmos3.sglang_adapter import Cosmos3SGLangAdapter

    adapter = Cosmos3SGLangAdapter(_cosmos3_sglang_cfg(batching_max_size=2), rank=0)
    tasks = ["pick the bowl", "open the drawer", "pick the bowl", "pick the bowl"]

    groups = adapter.request_groups({"task_descriptions": tasks})

    assert groups == [[0, 2], [3], [1]]


def test_cosmos3_sglang_requests_default_to_one_env_like_sglang():
    from rlinf.models.embodiment.cosmos3.sglang_adapter import Cosmos3SGLangAdapter

    adapter = Cosmos3SGLangAdapter(_cosmos3_sglang_cfg(), rank=0)

    groups = adapter.request_groups({"task_descriptions": ["a", "a", "a"]})

    assert groups == [[0], [1], [2]]


def test_sglang_request_groups_round_trip_to_env_order():
    from rlinf.models.embodiment.sglang_adapter import (
        gather_env_rows,
        select_env_rows,
    )

    env_obs = {
        "main_images": torch.arange(5).view(5, 1),
        "task_descriptions": ["a", "b", "a", "a", "b"],
        "wrist_images": None,
        "_rlinf_stage_id": 1,
    }
    groups = [[0, 2], [3], [1, 4]]

    parts = [select_env_rows(env_obs, group) for group in groups]
    assert parts[2]["task_descriptions"] == ["b", "b"]
    assert parts[0]["_rlinf_stage_id"] == 1 and parts[0]["wrist_images"] is None

    # Each "request" answers with its envs' rows; gathering restores env order.
    order = [index for group in groups for index in group]
    actions = gather_env_rows([p["main_images"] * 10 for p in parts], order)
    info = gather_env_rows([{"x": {"y": p["main_images"]}} for p in parts], order)
    assert torch.equal(actions, torch.arange(5).view(5, 1) * 10)
    assert torch.equal(info["x"]["y"], torch.arange(5).view(5, 1))


def test_cosmos3_sglang_response_keeps_every_env_in_input_order():
    # The action envelope carries one ``data`` entry per env of the request.
    from rlinf.models.embodiment.cosmos3.sglang_adapter import Cosmos3SGLangAdapter

    adapter = Cosmos3SGLangAdapter(_cosmos3_sglang_cfg(), rank=0)

    def entry(input_index, gripper):
        values = np.zeros((16, 12), dtype=np.float32)
        values[:, 3] = 1.0  # rot6d columns (1, 0, 0) and (0, 1, 0): no rotation
        values[:, 7] = 1.0
        values[:, 9] = gripper
        return {"input_index": input_index, "action": {"values": values}}

    actions, _ = adapter.parse_response(
        {"data": [entry(1, 0.5), entry(0, -0.5)]}, state={}
    )

    assert actions.shape == (2, 16, 7)
    assert torch.all(actions[0, :, 6] == -0.5)
    assert torch.all(actions[1, :, 6] == 0.5)


def test_psi0_rtc_prefix_survives_the_last_denoise_step():
    from rlinf.models.embodiment.psi0.psi0_sampler import (
        Psi0StochasticTransitionSampler,
    )

    class Scheduler:
        def set_timesteps(self, num_inference_steps, device=None):
            self.sigmas = torch.linspace(1.0, 0.0, num_inference_steps + 1)
            self.timesteps = self.sigmas[:-1] * 1000

    torch.manual_seed(0)
    batch_size, horizon, action_dim, overlap = 1, 30, 4, 6
    condition_actions = torch.zeros(batch_size, horizon, action_dim)
    condition_actions[:, :overlap] = torch.randn(batch_size, overlap, action_dim)
    condition_mask = torch.zeros(batch_size, horizon, dtype=torch.bool)
    condition_mask[:, :overlap] = True

    plan, transition = Psi0StochasticTransitionSampler().sample(
        scheduler=Scheduler(),
        num_inference_steps=10,
        initial_noise=torch.randn(batch_size, horizon, action_dim),
        # A non-zero velocity on the prefix would move it on every Euler step.
        velocity_fn=lambda samples, timestep: torch.ones_like(samples),
        condition_actions=condition_actions,
        condition_mask=condition_mask,
        generator=torch.Generator().manual_seed(1),
    )

    assert torch.equal(plan[:, :overlap], condition_actions[:, :overlap])
    assert not transition.sample_mask[:, :overlap].any()
    assert torch.all(transition.logprobs[:, :overlap] == 0)


@pytest.mark.parametrize("step", [0, 4, 9])
def test_lingbotvlav2_sde_has_finite_first_and_last_step_density(step):
    from rlinf.models.embodiment.lingbotvlav2.utils import (
        flow_sde_transition,
        gaussian_logprob,
    )

    x = torch.zeros(2, 50, 55)
    velocity = torch.ones_like(x, requires_grad=True)
    times = torch.linspace(1, 0, 11)
    time, delta = times[step], times[step] - times[step + 1]
    mean, std = flow_sde_transition(x, velocity, time, delta, 0.3)
    assert torch.isfinite(mean).all() and std > 0
    sample = (mean + std).detach()
    score = gaussian_logprob(sample, mean, std)
    expected = -0.5 - std.log() - 0.5 * np.log(2 * np.pi)
    torch.testing.assert_close(
        score, torch.full_like(score, expected), atol=1e-5, rtol=0
    )
    score.sum().backward()
    assert torch.isfinite(velocity.grad).all()


def test_lingbotvlav2_zero_noise_recovers_flow_ode():
    from rlinf.models.embodiment.lingbotvlav2.utils import (
        flow_sde_transition,
    )

    x, velocity = torch.randn(2, 50, 55), torch.randn(2, 50, 55)
    mean, std = flow_sde_transition(
        x, velocity, torch.tensor(0.5), torch.tensor(0.1), 0
    )
    torch.testing.assert_close(mean, x - 0.1 * velocity)
    assert std == 0


def test_lingbotvlav2_replay_reproduces_the_sampled_sde_step():
    from rlinf.models.embodiment.lingbotvlav2.utils import (
        sample_with_one_sde_step,
        score_sde_step,
    )

    weight = torch.nn.Parameter(torch.tensor(0.5))

    def velocity_fn(x, time):
        return weight * x + time.view(-1, 1, 1)

    torch.manual_seed(0)
    times = torch.linspace(1, 0, 11)
    noise = torch.randn(3, 50, 55)
    sde_steps = torch.tensor([0, 4, 9])
    with torch.no_grad():
        _, states, logprobs = sample_with_one_sde_step(
            noise, velocity_fn, times, 0.3, sde_steps
        )
        # The ODE over the first nine steps reaches the last step's input.
        before_last, _, _ = sample_with_one_sde_step(
            noise, velocity_fn, times[:10], 0.3, None
        )
    torch.testing.assert_close(states[0, 0], noise[0], rtol=0, atol=0)
    torch.testing.assert_close(states[2, 0], before_last[2], rtol=0, atol=0)

    replay = score_sde_step(states, velocity_fn, times, sde_steps, 0.3)
    torch.testing.assert_close(replay, logprobs, rtol=0, atol=0)
    replay.sum().backward()
    assert weight.grad is not None and torch.isfinite(weight.grad)


def test_lingbotvlav2_rl_trains_the_action_expert_but_not_its_routers():
    from rlinf.models.embodiment.lingbotvlav2.utils import is_rl_trainable

    layer = "model.qwenvl_with_expert.qwen_expert.model.layers.3.mlp"
    assert not is_rl_trainable(f"{layer}.gate.weight")
    assert is_rl_trainable(f"{layer}.experts.gate_proj")
    assert is_rl_trainable(f"{layer}.shared_expert.gate_proj.weight")
    assert is_rl_trainable("model.action_out_proj.weight")
    assert not is_rl_trainable(
        "model.qwenvl_with_expert.qwenvl.model.layers.0.mlp.gate_proj.weight"
    )


def _lingbotvlav2_ppo_cfg(overrides: dict):
    """The PPO settings LingBot-VLA V2 accepts, with dotted-key overrides."""
    cfg = OmegaConf.create(
        {
            "runner": {"task_type": "embodied", "only_eval": False},
            "actor": {
                "model": {"model_type": "lingbotvlav2", "precision": "fp32"},
                "fsdp_config": {
                    "strategy": "fsdp2",
                    "mixed_precision": {
                        "param_dtype": "bf16",
                        "cast_forward_inputs": False,
                    },
                },
            },
            "rollout": {"model": {"precision": "bf16"}},
            "algorithm": {"logprob_type": "token_level", "reward_type": "chunk_level"},
        }
    )
    for key, value in overrides.items():
        OmegaConf.update(cfg, key, value)
    return cfg


@pytest.mark.parametrize(
    "key,value,message",
    [
        ("algorithm.reward_type", "action_level", "reward_type=chunk_level"),
        ("actor.fsdp_config.strategy", "fsdp", "strategy=fsdp2"),
        ("actor.model.precision", "bf16", "actor.model.precision=fp32"),
        ("actor.fsdp_config.mixed_precision.param_dtype", "fp32", "param_dtype=bf16"),
        (
            "actor.fsdp_config.mixed_precision.cast_forward_inputs",
            True,
            "cast_forward_inputs",
        ),
        ("rollout.model.precision", "fp32", "rollout.model.precision=bf16"),
    ],
)
def test_lingbotvlav2_rejects_unsupported_ppo_settings(key, value, message):
    from rlinf.config import validate_embodied_cfg

    with pytest.raises(ValueError, match=message):
        validate_embodied_cfg(_lingbotvlav2_ppo_cfg({key: value}))


def test_lingbotvlav2_treats_a_missing_cast_forward_inputs_as_the_fsdp_default():
    from rlinf.config import validate_embodied_cfg

    cfg = _lingbotvlav2_ppo_cfg({})
    del cfg.actor.fsdp_config.mixed_precision["cast_forward_inputs"]
    with pytest.raises(ValueError, match="cast_forward_inputs"):
        validate_embodied_cfg(cfg)


def test_lingbotvlav2_eval_rejects_fp32_rollout_weights():
    from rlinf.config import validate_embodied_cfg

    cfg = OmegaConf.create(
        {
            "runner": {"task_type": "embodied_eval", "only_eval": True},
            "rollout": {
                "model": {
                    "model_type": "lingbotvlav2",
                    "num_action_chunks": 50,
                    "precision": "fp32",
                }
            },
        }
    )
    with pytest.raises(ValueError, match="rollout.model.precision=bf16"):
        validate_embodied_cfg(cfg)


def test_lingbotvlav2_smoke_config_composes(monkeypatch):
    from hydra import compose, initialize_config_dir

    root = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("REPO_PATH", str(root))
    monkeypatch.setenv("ROBOTWIN_ASSETS_PATH", "/explicit/asset")
    monkeypatch.setenv("LINGBOT_VLA_V2_PATH", "/explicit/lingbot-vla-v2")
    with initialize_config_dir(
        config_dir=str(root / "tests/e2e_tests/embodied"), version_base="1.1"
    ):
        cfg = compose(config_name="robotwin_ppo_lingbotvlav2")
    OmegaConf.resolve(cfg)
    assert dict(cfg.cluster.component_placement) == {"actor, env, rollout": "0-1"}
    assert cfg.actor.model.model_type == "lingbotvlav2"
    assert cfg.actor.model.action_dim == 14
    assert cfg.actor.model.num_action_chunks == 50
    assert cfg.actor.model.precision == "fp32" and cfg.rollout.model.precision == "bf16"
    assert not cfg.actor.fsdp_config.mixed_precision.cast_forward_inputs
    assert cfg.actor.model.lingbotvlav2.stats_path.startswith(
        "/explicit/lingbot-vla-v2/"
    )
    assert cfg.algorithm.adv_type == "gae" and cfg.algorithm.loss_type == "actor_critic"
    assert cfg.runner.max_steps == 2 and cfg.env.train.total_num_envs == 4


class _FakeSentencePiece:
    """Deterministic stand-in for sentencepiece (no model download in CI)."""

    def encode(self, text, add_bos=False, add_eos=False):
        ids = [10 + (ord(ch) % 20) for ch in text]
        if add_bos:
            ids = [1] + ids
        if add_eos:
            ids = ids + [1]
        return ids

    def decode(self, ids):
        return " ".join(str(int(token)) for token in ids)


class _FakeBaseTokenizer:
    def __init__(self, max_len: int = 64):
        self._tokenizer = _FakeSentencePiece()
        self._max_len = max_len


def _subtask_tokenizer(max_len: int = 256) -> SubtaskPaligemmaTokenizer:
    return SubtaskPaligemmaTokenizer(_FakeBaseTokenizer(max_len), max_len=max_len)


def test_load_subtasks_reads_meta_jsonl_and_defaults_to_empty(tmp_path):
    assert load_subtasks(tmp_path) == {}
    meta = tmp_path / "meta"
    meta.mkdir()
    (meta / "subtasks.jsonl").write_text(
        '{"subtask_index": 0, "subtask": "home"}\n\n'
        '{"subtask_index": 3, "subtask": "pick the pipe"}\n'
    )
    assert load_subtasks(tmp_path) == {0: "home", 3: "pick the pipe"}


def test_subtask_from_index_maps_missing_and_unknown_to_empty():
    transform = SubtaskFromIndex({2: "pick"})
    assert transform({"subtask_index": 2})["subtask"] == "pick"
    assert transform({"subtask_index": -1})["subtask"] == ""
    assert transform({"subtask_index": 9})["subtask"] == ""
    assert transform({})["subtask"] == ""


def test_subtask_from_index_emits_the_class_id():
    transform = SubtaskFromIndex({2: "pick"})
    assert int(transform({"subtask_index": 2})["subtask_class"]) == 2
    # Unannotated frames carry -1 so the class loss ignores them.
    assert int(transform({"subtask_index": -1})["subtask_class"]) == -1
    assert int(transform({"subtask_index": 9})["subtask_class"]) == -1
    assert int(transform({})["subtask_class"]) == -1


def test_load_subtask_table_accepts_file_and_root(tmp_path):
    meta = tmp_path / "meta"
    meta.mkdir()
    table_path = meta / "subtasks.jsonl"
    table_path.write_text(
        '{"subtask_index": 0, "subtask": "home"}\n'
        '{"subtask_index": 1, "subtask": "pick"}\n'
    )
    expected = {0: "home", 1: "pick"}
    assert load_subtask_table(table_path) == expected
    assert load_subtask_table(meta) == expected
    assert load_subtask_table(tmp_path) == expected
    with pytest.raises(FileNotFoundError, match="subtasks.jsonl"):
        load_subtask_table(tmp_path / "missing")


def test_subtask_classifier_reads_the_cue_token():
    # 2 image tokens + 5 prompt tokens; the AR block starts at prompt index 3,
    # so the cue is prompt index 2 for sample 0. Sample 1 has no annotation and
    # falls back to its last prompt token.
    prefix_out = torch.zeros(2, 7, 4)
    for position in range(7):
        prefix_out[:, position] = float(position)
    token_ar_mask = torch.tensor([[0, 0, 0, 1, 1], [0, 0, 0, 0, 0]], dtype=torch.bool)
    cue = subtask_cue_hidden(prefix_out, token_ar_mask)
    assert cue.shape == (2, 4)
    assert cue[0, 0].item() == 4.0  # image_len 2 + cue index 2
    assert cue[1, 0].item() == 6.0  # last prompt token


def test_subtask_classifier_maps_cue_to_logits():
    head = SubtaskClassifier(width=8, hidden_dim=4, num_classes=3)
    logits = head(torch.randn(5, 8))
    assert logits.shape == (5, 3)
    assert logits.dtype == torch.float32
    with pytest.raises(ValueError, match="num_classes"):
        SubtaskClassifier(width=8, hidden_dim=4, num_classes=0)


def test_subtask_head_only_config_requires_an_enabled_classifier():
    with pytest.raises(ValueError, match="subtask_classification=True"):
        OpenPi0Config(subtask_head_only=True)

    assert (
        OpenPi0Config(
            subtask_head_only=True,
            subtask_classification=True,
            train_subtask_prediction=True,
            num_subtask_classes=2,
            subtask_class_loss_weight=1.0,
        ).subtask_head_only
        is True
    )


def test_subtask_head_only_config_requires_positive_class_loss_weight():
    with pytest.raises(ValueError, match="positive subtask_class_loss_weight"):
        OpenPi0Config(
            subtask_head_only=True,
            subtask_classification=True,
            train_subtask_prediction=True,
            num_subtask_classes=2,
            subtask_class_loss_weight=0.0,
        )


def test_subtask_head_only_forward_returns_only_class_loss():
    class_loss = torch.tensor(2.0, requires_grad=True)
    model = SimpleNamespace(
        config=SimpleNamespace(positive_only_conditional=False, unconditional_prob=0.0),
        subtask_head_only=True,
        subtask_class_loss_weight=1.0,
        subtask_class_ce=lambda prefix_out, observation: (
            class_loss,
            torch.tensor(0.75),
            torch.tensor(1.0),
        ),
        _preprocess_observation=lambda observation, train: (
            {},
            {},
            torch.zeros(1, 1, dtype=torch.long),
            torch.ones(1, 1, dtype=torch.bool),
            torch.zeros(1, 1, dtype=torch.long),
            torch.ones(1, 1, dtype=torch.bool),
            torch.zeros(1, 1, dtype=torch.long),
            torch.ones(1, 1, dtype=torch.bool),
            torch.zeros(1, 1),
        ),
        _compute_flow_losses=lambda **kwargs: (
            torch.tensor(100.0),
            torch.ones(1),
            torch.zeros(1, 2, 3),
            None,
        ),
        _sla_hidden_capture_spec=lambda images: None,
    )
    data = {
        "observation": SimpleNamespace(),
        "actions": torch.zeros(1, 1, 1),
        "advantage": torch.ones(1, dtype=torch.bool),
    }

    loss, metrics = OpenPi0ForCFGActionPrediction.forward(
        model,
        data,
        time=torch.zeros(1),
        noise=torch.zeros(1, 1, 1),
    )

    assert torch.equal(loss, class_loss)
    assert metrics["subtask_head_only"] == 1.0
    assert metrics["subtask_class_accuracy"] == 0.75


def test_freeze_except_subtask_classifier_leaves_only_the_head_trainable():
    class _Policy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = torch.nn.Linear(4, 4)
            self.subtask_classifier = SubtaskClassifier(
                width=4, hidden_dim=3, num_classes=2
            )

    model = _Policy()
    trainable = _freeze_except_subtask_classifier(model)

    assert len(trainable) == 6
    assert all(name.startswith("subtask_classifier.") for name in trainable)
    assert all(
        parameter.requires_grad
        for name, parameter in model.named_parameters()
        if name.startswith("subtask_classifier.")
    )
    assert not any(
        parameter.requires_grad
        for name, parameter in model.named_parameters()
        if not name.startswith("subtask_classifier.")
    )


def test_freeze_except_subtask_classifier_requires_a_head():
    model = torch.nn.Linear(2, 2)
    with pytest.raises(ValueError, match="initialized subtask_classifier"):
        _freeze_except_subtask_classifier(model)


def _small_classifier_only_policy():
    from transformers import GemmaConfig, GemmaForCausalLM

    model = torch.nn.Module()
    model.paligemma_with_expert = torch.nn.Module()
    model.paligemma_with_expert.paligemma = GemmaForCausalLM(
        GemmaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
        )
    )
    model.subtask_classifier = SubtaskClassifier(16, 8, 3)
    return model


def _save_classifier_only_source(tmp_path):
    from peft import LoraConfig, get_peft_model

    source = _small_classifier_only_policy()
    source.paligemma_with_expert.paligemma.bfloat16()
    source.paligemma_with_expert.paligemma = get_peft_model(
        source.paligemma_with_expert.paligemma,
        LoraConfig(
            r=2,
            lora_alpha=2,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
                "lm_head",
            ],
        ),
    )
    with torch.no_grad():
        for name, param in source.named_parameters():
            if "lora_B." in name:
                param.normal_(std=0.02)
    state = {
        key: value.clone()
        for key, value in source.state_dict().items()
        if not key.startswith("subtask_classifier.")
    }
    path = tmp_path / "actor/model_state_dict/full_weights.pt"
    path.parent.mkdir(parents=True)
    torch.save(state, path)
    return source, state, path


def test_classifier_only_restores_lora_and_updates_only_head(tmp_path):
    from rlinf.models.embodiment.openpi_cfg.classifier_only import (
        load_classifier_only_checkpoint,
    )

    source, state, _ = _save_classifier_only_source(tmp_path)
    model = _small_classifier_only_policy()
    cfg = OmegaConf.create({"is_lora": True, "lora_rank": 2})
    load_classifier_only_checkpoint(model, cfg, str(tmp_path))
    _freeze_except_subtask_classifier(model)
    for key, value in state.items():
        restored = model.state_dict()[key]
        assert restored.dtype == value.dtype
        assert torch.equal(restored, value), key
    assert all(p.dtype == torch.float32 for p in model.subtask_classifier.parameters())
    tokens = torch.tensor([[1, 2, 3], [4, 5, 6]])
    source.eval()
    model.eval()
    with torch.no_grad():
        expected = source.paligemma_with_expert.paligemma(tokens).logits
        actual = model.paligemma_with_expert.paligemma(tokens).logits
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=0.01
    )
    assert {id(p) for group in optimizer.param_groups for p in group["params"]} == {
        id(p) for p in model.subtask_classifier.parameters()
    }
    features = torch.randn(8, 16)
    labels = torch.arange(8) % 3
    initial_loss = torch.nn.functional.cross_entropy(
        model.subtask_classifier(features), labels
    )
    for _ in range(20):
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(
            model.subtask_classifier(features), labels
        )
        loss.backward()
        optimizer.step()
    assert loss.item() < initial_loss.item()
    for key, value in state.items():
        assert torch.equal(model.state_dict()[key], value), key


@pytest.mark.parametrize(
    "damage", ["missing_lora", "unexpected", "shape", "partial_head"]
)
def test_classifier_only_rejects_incomplete_checkpoint(tmp_path, damage):
    from rlinf.models.embodiment.openpi_cfg.classifier_only import (
        load_classifier_only_checkpoint,
    )

    _, state, path = _save_classifier_only_source(tmp_path)
    key = next(key for key in state if "lora_B." in key)
    if damage == "missing_lora":
        del state[key]
    elif damage == "unexpected":
        state["unexpected.weight"] = torch.ones(1)
    elif damage == "shape":
        state[key] = state[key][:1]
    else:
        state["subtask_classifier.norm.bias"] = torch.zeros(16)
    torch.save(state, path)
    with pytest.raises(ValueError, match="restore every backbone and LoRA"):
        load_classifier_only_checkpoint(
            _small_classifier_only_policy(),
            OmegaConf.create({"is_lora": True, "lora_rank": 2}),
            str(tmp_path),
        )


def test_subtask_classifier_follows_the_backbone_dtype():
    """FSDP1 flattens one wrap unit into one dtype; the head must match it."""
    from rlinf.models.embodiment.openpi import _apply_openpi_param_dtypes

    class _HostPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.llm = torch.nn.Linear(2, 2, bias=False)
            self.subtask_classifier = SubtaskClassifier(
                width=2, hidden_dim=2, num_classes=3
            )

        def to_bfloat16_for_selected_params(self, precision):
            dtype = torch.bfloat16 if precision == "bfloat16" else torch.float32
            self.llm.to(dtype=dtype)

    bf16_model = _HostPolicy()
    _apply_openpi_param_dtypes(bf16_model, torch.bfloat16)
    assert bf16_model.llm.weight.dtype == torch.bfloat16
    assert bf16_model.subtask_classifier.out.weight.dtype == torch.bfloat16
    # The head still accepts the fp32 cue the model reads out.
    assert bf16_model.subtask_classifier(torch.randn(2, 2)).shape == (2, 3)

    fp32_model = _HostPolicy()
    _apply_openpi_param_dtypes(fp32_model, torch.float32)
    assert fp32_model.subtask_classifier.out.weight.dtype == torch.float32


def test_subtask_class_loss_ignores_unannotated_frames():
    logits = torch.tensor(
        [
            [5.0, 0.0, 0.0, 0.0],
            [0.0, 5.0, 0.0, 0.0],
            [0.0, 0.0, 5.0, 0.0],
        ]
    )
    loss, accuracy, count = subtask_class_loss(logits, torch.tensor([0, -1, 3]))
    assert count.item() == 2.0
    # Sample 2 predicts class 2 against label 3, so the accuracy is 1/2.
    assert accuracy.item() == 0.5
    # Only the annotated rows are scored; the -1 row contributes nothing.
    expected = torch.nn.functional.cross_entropy(logits[[0, 2]], torch.tensor([0, 3]))
    assert loss.item() == pytest.approx(expected.item())

    zeros_loss, zeros_accuracy, zeros_count = subtask_class_loss(
        logits, torch.tensor([-1, -1, -1])
    )
    assert zeros_count.item() == 0.0
    assert zeros_loss.item() == 0.0 and zeros_accuracy.item() == 0.0

    differentiable_logits = logits.clone().requires_grad_(True)
    zero_loss, _, _ = subtask_class_loss(
        differentiable_logits, torch.tensor([-1, -1, -1])
    )
    zero_loss.backward()
    assert differentiable_logits.grad is not None


def test_subtask_classifier_resolution_prefers_the_head():
    def config(**kwargs):
        return SimpleNamespace(
            subtask_mode=kwargs.get("mode"),
            subtask_classification=kwargs.get("classification", False),
            sample_subtask_prediction=kwargs.get("generate", False),
        )

    assert _resolve_subtask_mode(config(classification=True)) == "classifier"
    assert _resolve_subtask_mode(config(generate=True)) == "generate"
    assert _resolve_subtask_mode(config()) is None
    assert _resolve_subtask_mode(config(mode="off", classification=True)) is None
    assert (
        _resolve_subtask_mode(config(mode="generate", classification=True))
        == "generate"
    )
    with pytest.raises(ValueError, match="classifier"):
        _resolve_subtask_mode(config(mode="classifier"))


def test_subtask_sticky_class_holds_single_misreads():
    hold = {"threshold": 0.9, "patience": 3, "force_switch": 0}
    served, state, held = stabilize_subtask_class(None, 4, 0.99, **hold)
    assert served == 4 and held is False

    # One misread frame never switches the served class.
    served, state, held = stabilize_subtask_class(state, 5, 0.97, **hold)
    assert served == 4 and held is True

    # A read of the served class drops the candidate.
    served, state, held = stabilize_subtask_class(state, 4, 0.99, **hold)
    assert served == 4 and held is False and state[1] == 4

    # Three consecutive confident reads of the same class do switch.
    for expected_held in (True, True, False):
        served, state, held = stabilize_subtask_class(state, 5, 0.97, **hold)
        assert held is expected_held
    assert served == 5


def test_subtask_sticky_class_needs_confident_reads():
    hold = {"threshold": 0.9, "patience": 2, "force_switch": 0}
    _, state, _ = stabilize_subtask_class(None, 1, 0.99, **hold)
    for _ in range(5):
        served, state, held = stabilize_subtask_class(state, 2, 0.60, **hold)
        assert served == 1 and held is True


def test_subtask_sticky_class_force_switches_a_low_conf_transition():
    hold = {"threshold": 0.9, "patience": 3, "force_switch": 4}
    _, state, _ = stabilize_subtask_class(None, 0, 0.99, **hold)
    served_ids = []
    for _ in range(4):
        served, state, _ = stabilize_subtask_class(state, 6, 0.50, **hold)
        served_ids.append(served)
    assert served_ids == [0, 0, 0, 6]


def test_subtask_sticky_class_defaults_match_plain_argmax():
    hold = {"threshold": 0.0, "patience": 1, "force_switch": 0}
    state = None
    for class_id in (3, 7, 3, 9):
        served, state, held = stabilize_subtask_class(state, class_id, 0.4, **hold)
        assert served == class_id and held is False


def test_subtask_tokenizer_marks_only_the_subtask_for_loss():
    tokenizer = _subtask_tokenizer()
    tokens, token_mask, ar_mask, loss_mask = tokenizer.tokenize_subtask_training(
        "sort objects", "pick the pipe", None, max_subtask_len=8
    )
    prefix_len = len(tokenizer.encode_subtask_prefix("sort objects", None))
    subtask_len = int(loss_mask.sum())
    cue_len = int(token_mask.sum()) - prefix_len - subtask_len

    assert tokens.shape == (256,)
    assert prefix_len > 0 and subtask_len > 0 and cue_len > 0
    assert int(ar_mask.sum()) == subtask_len + cue_len
    assert tokens[loss_mask][-1] == 1
    assert not loss_mask[:prefix_len].any()


def test_subtask_tokenizer_truncation_keeps_eos():
    tokenizer = _subtask_tokenizer()
    tokens, _, _, loss_mask = tokenizer.tokenize_subtask_training(
        "task", "a very long subtask description", None, max_subtask_len=3
    )
    assert int(loss_mask.sum()) == 3
    assert tokens[loss_mask][-1] == 1


def test_tokenize_pi05_subtask_inputs_three_modes():
    tokenizer = _subtask_tokenizer()
    transform = TokenizePi05SubtaskInputs(tokenizer=tokenizer, max_subtask_len=8)

    labelled = transform({"prompt": "task", "subtask": "pick"})
    assert int(labelled["token_loss_mask"].sum()) > 0

    unlabelled = transform({"prompt": "task", "subtask": ""})
    assert int(unlabelled["token_loss_mask"].sum()) == 0
    assert int(unlabelled["token_ar_mask"].sum()) == 0

    serving = transform({"prompt": "task"})
    assert "token_loss_mask" not in serving
    assert int(serving["token_ar_mask"].sum()) > 0


def test_subtask_guidance_inputs_keep_one_subtask_per_branch():
    tokenizer = _subtask_tokenizer()
    transform = TokenizePi05SubtaskGuidanceInputs(
        tokenizer=tokenizer, max_subtask_len=8
    )
    out = transform({"prompt": "task", "subtask": "pick"})
    for key in (
        "tokenized_prompt",
        "tokenized_positive_guidance_prompt",
        "tokenized_negative_guidance_prompt",
    ):
        assert out[key].shape == (256,)
    assert int(out["token_loss_mask"].sum()) > 0


def test_subtask_advantage_follows_the_subtask_tokens():
    tokenizer = _subtask_tokenizer()
    plain = tokenizer.tokenize_subtask_training("task", "pick", None, max_subtask_len=8)
    cond = tokenizer.tokenize_subtask_training(
        "task", "pick", None, max_subtask_len=8, advantage="positive"
    )
    # The advantage segment comes after the subtask, so the supervised positions
    # are identical and only the trailing causal block grows.
    assert np.array_equal(np.flatnonzero(plain[3]), np.flatnonzero(cond[3]))
    assert cond[2].sum() > plain[2].sum()
    assert cond[1].sum() - plain[1].sum() == cond[2].sum() - plain[2].sum()


def test_subtask_lm_loss_only_scores_the_masked_tokens():
    fake_llm = SimpleNamespace(embedder=SimpleNamespace(decode=lambda x: x))
    model = SimpleNamespace(llm=fake_llm)
    observation = SimpleNamespace(
        tokenized_prompt=torch.tensor([[10, 2, 3, 4]]),
        token_loss_mask=torch.tensor([[False, False, True, True]]),
    )
    hidden = torch.zeros(1, 3, 5)
    hidden[0, 1, 3] = 10.0
    hidden[0, 2, 4] = 10.0
    prefix_out = torch.zeros(1, 6, 5)
    prefix_out[:, -4:-1] = hidden

    loss = Pi0.subtask_lm_loss(model, prefix_out, observation)
    assert loss.shape == (1,)
    assert loss.item() < 0.1

    observation.token_loss_mask = torch.zeros(1, 4, dtype=torch.bool)
    zero_loss = Pi0.subtask_lm_loss(model, prefix_out, observation)
    assert torch.count_nonzero(zero_loss) == 0


def test_compute_loss_terms_returns_zero_without_subtask():
    fake = SimpleNamespace(
        train_subtask_prediction=False,
        _flow_forward=lambda *args, **kwargs: (
            torch.zeros(1, 2, 3),
            torch.zeros(1, 2, 3),
            None,
            None,
            None,
        ),
    )
    flow, ce = Pi0.compute_loss_terms(fake, None, torch.zeros(1, 2, 3))
    assert flow.shape == (1, 2, 3)
    assert ce.shape == (1,)
    assert torch.count_nonzero(ce) == 0


def test_make_attn_mask_supports_per_sample_ar_masks():
    input_mask = torch.ones(2, 3, dtype=torch.bool)
    ar_mask = torch.tensor([[0, 0, 1], [0, 1, 1]], dtype=torch.bool)
    attn = make_attn_mask(input_mask, ar_mask)
    assert attn.shape == (2, 3, 3)
    assert attn[0, 0].tolist() == [True, True, False]
    assert attn[0, 2].tolist() == [True, True, True]
    assert attn[1, 1].tolist() == [True, True, False]


class _FakeGenLLM:
    def __init__(self):
        self.calls = 0
        self.embedder = SimpleNamespace(decode=self._decode)

    def embed(self, tokens):
        return torch.zeros(tokens.shape[0], tokens.shape[1], 4)

    def _decode(self, hidden):
        logits = torch.zeros(hidden.shape[0], 8)
        logits[:, 1] = 5.0
        return logits

    def __call__(self, embedded, **kwargs):
        self.calls += 1
        hidden = torch.zeros(embedded[0].shape[0], embedded[0].shape[1], 4)
        return [hidden, None], ("kv",)


def test_generate_subtask_stops_at_eos(monkeypatch):
    monkeypatch.setattr(
        "rlinf.models.embodiment.openpi.tasks.eval.preprocess_observation",
        lambda obs, train: obs,
    )
    fake_llm = _FakeGenLLM()
    model = SimpleNamespace(
        llm=fake_llm,
        _subtask_tokenizer=_subtask_tokenizer(),
        max_subtask_len=4,
        max_token_len=200,
        subtask_temperature=0.0,
        subtask_decode_graph=False,
    )

    def fake_embed_prefix(obs):
        length = 2 + obs.tokenized_prompt.shape[1]
        return (
            torch.zeros(1, length, 4),
            torch.ones(1, length, dtype=torch.bool),
            torch.zeros(1, length, dtype=torch.bool),
        )

    model.embed_prefix = fake_embed_prefix
    model._graph_decode = lambda *args, **kwargs: None
    model._eager_decode = lambda hidden, cache_len, valid_prefix, kv_cache, device: (
        Pi0Eval._eager_decode(model, hidden, cache_len, valid_prefix, kv_cache, device)
    )
    observation = SimpleNamespace(
        state=torch.zeros(1, 32),
        images={},
        image_masks={},
        pcd_xyz=None,
    )
    text = Pi0Eval.generate_subtask(model, observation, "task")
    assert text == ""
    assert fake_llm.calls == 1


def test_classify_subtask_picks_the_class_and_caches_the_prefix(monkeypatch):
    monkeypatch.setattr(
        "rlinf.models.embodiment.openpi.tasks.eval.preprocess_observation",
        lambda obs, train: obs,
    )
    head = SubtaskClassifier(width=4, hidden_dim=2, num_classes=3)
    with torch.no_grad():
        # Constant cue -> a fixed argmax, so the test checks the plumbing only.
        head.out.weight.zero_()
        head.out.bias.copy_(torch.tensor([0.0, 3.0, 0.0]))
    model = SimpleNamespace(
        subtask_classifier=head,
        subtask_classes=["home", "pick", "place"],
        _subtask_tokenizer=object(),
        _last_subtask_prefix=None,
    )
    model.subtask_class_logits = lambda prefix_out, observation: (
        Pi0.subtask_class_logits(model, prefix_out, observation)
    )
    # 2 image tokens + a 4-token prompt whose last two positions are the
    # reserved subtask slots.
    prefix_out = torch.zeros(1, 6, 4)
    model.build_prefix_cache = lambda observation: (
        prefix_out,
        torch.ones(1, 6, dtype=torch.bool),
        ("kv",),
    )
    model._subtask_prefix_cache = lambda observation, prompt, subtask: (
        "prefix",
        subtask,
    )
    observation = SimpleNamespace(
        state=torch.zeros(1, 4),
        tokenized_prompt=torch.zeros(1, 4, dtype=torch.long),
        token_ar_mask=torch.tensor([[0, 0, 1, 1]], dtype=torch.bool),
    )

    text, prefix = Pi0Eval.classify_subtask(model, observation, "task")
    assert text == "pick"
    assert prefix == ("prefix", "pick")
    # valid_len is the first reserved slot, i.e. the real prompt length.
    assert model._last_subtask_prefix[2] == 2
    assert model._last_subtask_prefix[3] == 2


class _RecordingDecodeLLM:
    """Fake LLM that records the positions and masks of every decode step."""

    def __init__(self):
        self.positions = []
        self.masks = []
        self.embedder = SimpleNamespace(decode=self._decode)

    def embed(self, tokens):
        return torch.zeros(tokens.shape[0], tokens.shape[1], 4)

    def _decode(self, hidden):
        logits = torch.zeros(hidden.shape[0], 8)
        logits[:, 3] = 5.0
        return logits

    def __call__(self, embedded, *, positions, mask, kv_cache, return_prefix):
        self.positions.append(positions.clone())
        self.masks.append(mask.clone())
        return [torch.zeros(embedded[0].shape[0], 1, 4), None], kv_cache


def test_eager_subtask_decode_skips_the_padded_prefix():
    llm = _RecordingDecodeLLM()
    model = SimpleNamespace(llm=llm, max_subtask_len=2, subtask_temperature=0.0)

    generated = Pi0Eval._eager_decode(model, torch.zeros(1, 4), 12, 8, ("kv",), "cpu")

    assert len(generated) == 2
    assert [int(position[0, 0]) for position in llm.positions] == [8, 9]
    assert int(llm.masks[0].shape[-1]) == 13
    assert bool(llm.masks[0][..., :8].all())
    assert not bool(llm.masks[0][..., 8:12].any())
    assert bool(llm.masks[0][..., 12])
    # The token generated by the first step lands at index cache_len and must
    # stay visible to the next step.
    assert bool(llm.masks[1][..., 12:].all())


def test_with_subtask_tokens_swaps_the_prompt_layout():
    model = SimpleNamespace(_subtask_tokenizer=_subtask_tokenizer(), max_subtask_len=8)
    observation = Observation(
        images={key: torch.zeros(1, 224, 224, 3) for key in IMAGE_KEYS},
        image_masks={key: torch.ones(1, dtype=torch.bool) for key in IMAGE_KEYS},
        state=torch.zeros(1, 32),
        tokenized_prompt=torch.zeros(1, 64, dtype=torch.long),
        tokenized_prompt_mask=torch.ones(1, 64, dtype=torch.bool),
    )
    updated = Pi0Eval._with_subtask_tokens(model, observation, "task", "pick")
    assert updated.token_ar_mask.shape == (1, 256)
    assert int(updated.token_ar_mask.sum()) > 0
    assert updated.token_loss_mask is None

    cond = Pi0Eval._with_subtask_tokens(
        model, observation, "task", "pick", advantage="positive"
    )
    assert int(cond.token_ar_mask.sum()) > int(updated.token_ar_mask.sum())
