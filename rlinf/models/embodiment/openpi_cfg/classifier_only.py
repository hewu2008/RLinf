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

"""Restore a frozen CFG policy before training its subtask classifier."""

from pathlib import Path

import torch
from omegaconf import DictConfig

from rlinf.utils.logging import get_logger


def load_classifier_only_checkpoint(
    model: torch.nn.Module, cfg: DictConfig, checkpoint_dir: str
) -> None:
    """Restore full policy weights, allowing only a new classifier to be absent.

    LoRA checkpoints use the CFG PaliGemma PEFT layout. Adapters must exist before
    loading, and their scale must match the original CFG training configuration.
    """
    if not cfg.get("is_lora", False) or cfg.get("lora_path") is not None:
        raise ValueError(
            "Classifier-only loading requires is_lora=true and a full CFG "
            "checkpoint in model_path, without a separate lora_path."
        )
    if cfg.get("lora_target_scope") is not None:
        raise ValueError(
            "Classifier-only loading expects the default CFG VLM LoRA scope."
        )
    candidates = [
        Path(checkpoint_dir) / "actor/model_state_dict/full_weights.pt",
        Path(checkpoint_dir) / "model_state_dict/full_weights.pt",
    ]
    checkpoint = next((path for path in candidates if path.is_file()), None)
    if checkpoint is None:
        raise FileNotFoundError(
            f"Expected a full CFG training checkpoint under {checkpoint_dir}."
        )

    from peft import LoraConfig, get_peft_model

    rank = int(cfg.lora_rank)
    lora_config = LoraConfig(
        r=rank,
        lora_alpha=rank,
        lora_dropout=0.0,
        target_modules=[
            "proj",
            "qkv",
            "fc1",
            "fc2",
            "q",
            "kv",
            "fc3",
            "out_proj",
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
            "lm_head",
        ],
        init_lora_weights="gaussian",
    )
    model.paligemma_with_expert.paligemma = get_peft_model(
        model.paligemma_with_expert.paligemma, lora_config
    )
    state_dict = torch.load(
        checkpoint, map_location="cpu", weights_only=True, mmap=True
    )
    expected = model.state_dict()
    missing = set(expected) - set(state_dict)
    unexpected = set(state_dict) - set(expected)
    head_keys = {key for key in expected if key.startswith("subtask_classifier.")}
    shape_mismatches = [
        key
        for key in expected.keys() & state_dict.keys()
        if expected[key].shape != state_dict[key].shape
    ]
    if missing not in (set(), head_keys) or unexpected or shape_mismatches:
        raise ValueError(
            "Classifier-only checkpoint must restore every backbone and LoRA "
            f"tensor; missing={sorted(missing)}, unexpected={sorted(unexpected)}, "
            f"shape_mismatches={sorted(shape_mismatches)}."
        )
    # Preserve checkpoint dtypes, including FP32 adapters, before FSDP wrapping.
    model.load_state_dict(state_dict, strict=False, assign=True)
    model.subtask_classifier.float()
    for name, module in model.named_modules():
        module._to_lora = False
        if ".lora_A." in name or ".lora_B." in name:
            module._fsdp_wrap_name = "classifier_frozen_lora"
    get_logger().info(
        f"Classifier-only checkpoint restored {len(state_dict)} tensors "
        f"({sum('lora_' in key for key in state_dict)} LoRA); "
        f"new classifier tensors: {len(missing)}; source: {checkpoint}"
    )
