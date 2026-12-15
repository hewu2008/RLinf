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
import logging
import os
from typing import TYPE_CHECKING

import torch
from omegaconf import DictConfig

if TYPE_CHECKING:
    from rlinf.models.embodiment.sla.config import SLAConfig


def _apply_vlm_lora(model, rank: int) -> None:
    """Inject LoRA adapters into the VLM language model.

    SigLIP and the VLM base weights stay frozen while the action expert and the
    action/state projections keep training fully. ``inject_adapter_in_model``
    rewrites the Linear layers in place, so the module tree the guidance path
    indexes into is unchanged.
    """
    from peft import LoraConfig, inject_adapter_in_model

    vlm = model.paligemma_with_expert.paligemma
    inject_adapter_in_model(
        LoraConfig(
            r=rank,
            lora_alpha=2 * rank,
            lora_dropout=0.0,
            bias="none",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        ),
        vlm.language_model,
    )
    for name, param in vlm.named_parameters():
        param.requires_grad = "lora_" in name


def _freeze_except_subtask_classifier(model) -> list[str]:
    """Freeze every parameter except the subtask classification head.

    This runs after checkpoint loading and LoRA injection so adapters added by
    either step are frozen too. The optimizer only receives trainable
    parameters, making the classifier head the sole trainable parameter set.

    Args:
        model: CFG policy containing a ``subtask_classifier`` module.

    Returns:
        Names of the parameters left trainable.
    """
    classifier = getattr(model, "subtask_classifier", None)
    if classifier is None:
        raise ValueError(
            "subtask_head_only requires an initialized subtask_classifier."
        )
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in classifier.parameters():
        parameter.requires_grad = True
    trainable = [
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    ]
    invalid = [name for name in trainable if not name.startswith("subtask_classifier.")]
    if invalid or not trainable:
        raise RuntimeError(
            "subtask_head_only must leave only subtask_classifier parameters "
            f"trainable; got {trainable}."
        )
    return trainable


def _sla_config_from_dict(raw) -> "SLAConfig | None":
    """Build an ``SLAConfig`` from a YAML block, or None when absent."""
    from omegaconf import OmegaConf

    from rlinf.models.embodiment.sla.config import SLAConfig

    if raw is None:
        return None
    if isinstance(raw, SLAConfig):
        return raw
    data = (
        OmegaConf.to_container(raw, resolve=True)
        if OmegaConf.is_config(raw)
        else dict(raw)
    )
    return SLAConfig(**data)


def _warn_if_aligner_not_pretrained(checkpoint_keys, source, sla_enabled) -> None:
    """Warn when SLA is on but the checkpoint has no projector weights.

    A base pi0.5 (or subtask-only) checkpoint has no ``align_projector.*``
    tensors, so ``load_state_dict(strict=False)`` silently leaves the projector
    at its random init. That is the intended "post-training only" setup, but the
    user should know the alignment loss is learning from scratch.
    """
    if not sla_enabled:
        return
    # Full-weight checkpoints may store the projector under an FSDP wrapper
    # prefix (e.g. ``model.align_projector.`` or ``_fsdp_wrapped_module.``), so
    # match the substring rather than only the bare prefix.
    if not any("align_projector." in str(key) for key in checkpoint_keys):
        import logging

        logging.getLogger(__name__).warning(
            "SLA is enabled but %s has no 'align_projector.*' weights. The "
            "alignment projector starts from random initialization and is trained "
            "only during this post-training run; it is not warm-started from any "
            "pretrained SLA checkpoint.",
            source,
        )


def get_model(cfg: DictConfig, torch_dtype=None):
    import glob

    import openpi.shared.download as download
    import openpi.transforms as transforms
    import safetensors
    from openpi.training import checkpoints as _checkpoints

    from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config
    from rlinf.models.embodiment.openpi_cfg.openpi_cfg_action_model import (
        OpenPi0Config,
        OpenPi0ForCFGActionPrediction,
    )

    config_name = getattr(cfg.openpi, "config_name", None)
    actor_train_config = get_openpi_config(config_name)
    actor_model_config = actor_train_config.model
    actor_model_config = OpenPi0Config(**actor_model_config.__dict__)
    override_config_kwargs = cfg.openpi
    if override_config_kwargs is not None:
        for key, val in override_config_kwargs.items():
            actor_model_config.__dict__[key] = val
    if actor_model_config.subtask_head_only:
        actor_train_config = get_openpi_config(
            config_name,
            model_path=str(cfg.model_path),
            data_kwargs=cfg.get("openpi_data"),
        )
    sla_config = _sla_config_from_dict(actor_model_config.__dict__.get("sla"))
    actor_model_config.__dict__["sla"] = sla_config
    checkpoint_dir = download.maybe_download(str(cfg.model_path))

    full_weights_path = os.path.join(
        checkpoint_dir, "model_state_dict", "full_weights.pt"
    )
    actor_full_weights_path = os.path.join(
        checkpoint_dir, "actor", "model_state_dict", "full_weights.pt"
    )

    sla_enabled = sla_config is not None and sla_config.enabled
    if sla_enabled:
        from rlinf.models.embodiment.openpi_cfg.openpi_cfg_sla_model import (
            OpenPi0ForCFGSLA,
        )

        model: OpenPi0ForCFGActionPrediction = OpenPi0ForCFGSLA(actor_model_config)
    else:
        model = OpenPi0ForCFGActionPrediction(actor_model_config)
    if actor_model_config.train_expert_only:
        model.freeze_vlm()

    if actor_model_config.subtask_head_only:
        from .classifier_only import load_classifier_only_checkpoint

        load_classifier_only_checkpoint(model, cfg, checkpoint_dir)
    elif os.path.exists(full_weights_path):
        model_state_dict = torch.load(full_weights_path, map_location="cpu")
        model.load_state_dict(model_state_dict, strict=False)
        _warn_if_aligner_not_pretrained(
            model_state_dict.keys(), full_weights_path, sla_enabled
        )
    elif os.path.exists(actor_full_weights_path):
        model_state_dict = torch.load(actor_full_weights_path, map_location="cpu")
        model.load_state_dict(model_state_dict, strict=False)
        _warn_if_aligner_not_pretrained(
            model_state_dict.keys(), actor_full_weights_path, sla_enabled
        )
    else:
        weight_paths = sorted(glob.glob(os.path.join(checkpoint_dir, "*.safetensors")))
        if not weight_paths:
            weight_paths = [os.path.join(checkpoint_dir, "model.safetensors")]
        loaded_keys: set[str] = set()
        for weight_path in weight_paths:
            safetensors.torch.load_model(model, weight_path, strict=False)
            with safetensors.safe_open(weight_path, framework="pt") as handle:
                loaded_keys.update(handle.keys())
        _warn_if_aligner_not_pretrained(loaded_keys, checkpoint_dir, sla_enabled)

    if cfg.get("is_lora", False) and not actor_model_config.subtask_head_only:
        _apply_vlm_lora(model, int(cfg.get("lora_rank") or 32))

    if not actor_model_config.subtask_head_only:
        model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
    if (
        model.subtask_classifier is not None
        and not actor_model_config.subtask_head_only
    ):
        # FSDP1 flattens the parameters of one wrap unit into a single tensor
        # and requires one dtype. The head is not a wrap unit of its own, so it
        # has to follow the backbone precision it shares a unit with.
        model.subtask_classifier.to(dtype=torch.bfloat16)
    if getattr(model, "align_projector", None) is not None:
        # Same FSDP1 dtype-uniformity reason as the subtask head; the cosine loss
        # itself is computed in fp32.
        model.align_projector.to(dtype=torch.bfloat16)
    if actor_model_config.subtask_head_only:
        if sla_enabled:
            raise ValueError(
                "subtask_head_only cannot be combined with an SLA alignment loss."
            )
        trainable_names = _freeze_except_subtask_classifier(model)
        logging.getLogger(__name__).info(
            "subtask_head_only enabled; trainable parameters: %s",
            ", ".join(trainable_names),
        )
    data_config = actor_train_config.data.create(
        actor_train_config.assets_dirs, actor_model_config
    )
    if data_config.asset_id is None:
        raise ValueError("Asset id is required to load norm stats.")
    if actor_model_config.subtask_head_only and data_config.norm_stats is not None:
        norm_stats = data_config.norm_stats
    else:
        norm_stats = _checkpoints.load_norm_stats(checkpoint_dir, data_config.asset_id)

    repack_transforms = transforms.Group()
    default_prompt = None
    model.setup_wrappers(
        transforms=[
            *repack_transforms.inputs,
            transforms.InjectDefaultPrompt(default_prompt),
            *data_config.data_transforms.inputs,
            transforms.Normalize(
                norm_stats, use_quantiles=data_config.use_quantile_norm
            ),
            *data_config.model_transforms.inputs,
        ],
        output_transforms=[
            *data_config.model_transforms.outputs,
            transforms.Unnormalize(
                norm_stats, use_quantiles=data_config.use_quantile_norm
            ),
            *data_config.data_transforms.outputs,
            *repack_transforms.outputs,
        ],
    )

    return model
