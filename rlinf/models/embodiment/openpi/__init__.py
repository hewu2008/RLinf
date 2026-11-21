# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

from typing import Any

from rlinf.config import torch_dtype_from_precision
from rlinf.models.embodiment.openpi.checkpoint import (
    FULL_WEIGHTS_CANDIDATES,
    load_base_safetensors,
    load_full_weights,
    resolve_full_weights,
    resolve_model_safetensors,
)
from rlinf.models.embodiment.openpi.modules.utils import (
    set_attention_backend,
    set_torch_compile,
)
from rlinf.models.embodiment.openpi.rlt_config import build_rlt_config
from rlinf.utils.logging import get_logger

logger = get_logger()


def get_model(cfg: Any, torch_dtype: Any = None) -> Any:
    """Build an OpenPI PyTorch Pi0/Pi0.5 model from ``actor.model`` config.

    ``cfg.model_path`` may point at either a new-format base checkpoint
    containing ``model.safetensors`` or ``model.safetensors.index.json``, or an
    RLinf FSDP SFT checkpoint containing ``full_weights.pt``. Model shape comes
    from YAML; no checkpoint ``config.json`` is read.
    ``cfg.openpi.task`` selects ``Pi0`` (SFT) or a
    task subclass; omitted ``task`` defaults to SFT.

    ``cfg.precision`` controls parameter storage. ``cfg.openpi.embed_dtype``
    controls backbone activations and defaults to the parameter precision.
    """
    import pathlib

    from omegaconf import OmegaConf

    from rlinf.models.embodiment.openpi.pi0 import Pi0
    from rlinf.models.embodiment.openpi.pi0_config import Pi0Config

    model_cfg = cfg.openpi
    set_torch_compile(bool(OmegaConf.select(model_cfg, "torch_compile", default=True)))
    # Attention kernel for the Gemma layers, see ``modules.gemma.Attention``.
    set_attention_backend(
        str(OmegaConf.select(model_cfg, "attn_backend", default="eager"))
    )
    # Existing Pi0.5 templates predate the explicit switch, so preserve their
    # behavior by default. Pi0 templates set this field to False explicitly.
    pi05 = bool(OmegaConf.select(cfg, "pi05", default=True))
    target_dtype = (
        torch_dtype
        if torch_dtype is not None
        else torch_dtype_from_precision(cfg.precision)
    )
    embed_precision = OmegaConf.select(model_cfg, "embed_dtype", default=None)
    embed_dtype = (
        target_dtype
        if embed_precision is None
        else torch_dtype_from_precision(embed_precision)
    )

    model_path = pathlib.Path(cfg.model_path).expanduser()
    safetensors_path = resolve_model_safetensors(model_path)
    full_weights_path = resolve_full_weights(model_path)
    if safetensors_path is None and full_weights_path is None:
        raise FileNotFoundError(
            "openpi checkpoint not found. Expected either "
            f"{model_path}/model.safetensors, "
            f"{model_path}/model.safetensors.index.json, or one of "
            f"{[str(model_path / rel) for rel in FULL_WEIGHTS_CANDIDATES]}."
        )
    if full_weights_path is not None and safetensors_path is not None:
        logger.warning(
            "openpi: both %s and %s exist; loading full_weights (RLinf "
            "resume) and ignoring the safetensors checkpoint. Remove the "
            "leftover file if that is not what you intended.",
            full_weights_path,
            safetensors_path,
        )

    action_horizon, action_chunk = _resolve_action_horizon_and_chunk(cfg, model_cfg)
    action_env_dim = int(
        OmegaConf.select(model_cfg, "action_env_dim", default=cfg.action_dim)
    )
    num_steps = OmegaConf.select(model_cfg, "num_steps", default=None)
    num_steps = int(num_steps) if num_steps is not None else int(cfg.num_steps)
    cfgrl_guidance_scale = OmegaConf.select(
        model_cfg, "cfgrl_guidance_scale", default=None
    )
    cfgrl_guidance_scale = (
        0.0 if cfgrl_guidance_scale is None else float(cfgrl_guidance_scale)
    )

    pi0_kwargs = {
        "pi05": pi05,
        "action_horizon": action_horizon,
        "action_dim": int(model_cfg.model_action_dim),
        "paligemma_variant": str(model_cfg.paligemma_variant),
        "action_expert_variant": str(model_cfg.action_expert_variant),
        "dtype": _pi0_dtype_name(embed_dtype),
        "pcd": False,
    }
    discrete_state_input = OmegaConf.select(
        model_cfg, "discrete_state_input", default=None
    )
    if discrete_state_input is not None:
        pi0_kwargs["discrete_state_input"] = bool(discrete_state_input)
    max_token_len = OmegaConf.select(model_cfg, "max_token_len", default=None)
    if max_token_len is not None:
        pi0_kwargs["max_token_len"] = int(max_token_len)

    for key in (
        "train_subtask_prediction",
        "sample_subtask_prediction",
        "subtask_classification",
    ):
        value = OmegaConf.select(model_cfg, key, default=None)
        if value is not None:
            pi0_kwargs[key] = bool(value)
    value = OmegaConf.select(model_cfg, "subtask_decode_graph", default=None)
    if value is not None:
        pi0_kwargs["subtask_decode_graph"] = bool(value)
    for key, cast in (
        ("subtask_loss_weight", float),
        ("max_subtask_len", int),
        ("num_subtask_classes", int),
        ("subtask_class_hidden_dim", int),
        ("subtask_conf_threshold", float),
        ("subtask_switch_patience", int),
        ("subtask_force_switch", int),
    ):
        value = OmegaConf.select(model_cfg, key, default=None)
        if value is not None:
            pi0_kwargs[key] = cast(value)
    subtask_mode = OmegaConf.select(model_cfg, "subtask_mode", default=None)
    if subtask_mode is not None:
        pi0_kwargs["subtask_mode"] = str(subtask_mode)
    subtask_classes = _resolve_subtask_classes(model_cfg)

    pi0_config = Pi0Config(**pi0_kwargs)
    sla_raw = OmegaConf.select(model_cfg, "sla", default=None)
    if sla_raw is not None:
        from rlinf.models.embodiment.sla.config import SLAConfig

        sla_data = OmegaConf.to_container(sla_raw, resolve=True)
        pi0_config.sla = SLAConfig(**sla_data)
    rlt_cfg = build_rlt_config(model_cfg)
    runtime = {
        "num_steps": num_steps,
        "action_env_dim": action_env_dim,
        "action_chunk": action_chunk,
    }

    task = OmegaConf.select(model_cfg, "task", default="sft")
    task = str(task).lower() if task is not None else "sft"
    if task == "eval" and pi0_config.subtask_classification:
        mode = pi0_config.subtask_mode
        if mode in (None, "auto", "classifier") and subtask_classes is None:
            raise ValueError(
                "subtask_classification needs the class table to turn a predicted "
                "class id back into the subtask text: set "
                "openpi.subtask_classes_path to the dataset's meta/subtasks.jsonl "
                "or list the texts in openpi.subtask_classes."
            )

    if task == "sft":
        model = Pi0(
            pi0_config,
            num_steps=num_steps,
            action_env_dim=action_env_dim,
            action_chunk=action_chunk,
            rlt_cfg=rlt_cfg,
            subtask_classes=subtask_classes,
        )
    elif task == "eval":
        from rlinf.models.embodiment.openpi.tasks.eval import Pi0Eval

        config_name = _require_config_name(model_cfg, task)
        model = Pi0Eval(
            pi0_config,
            **runtime,
            config_name=config_name,
            state_indices=OmegaConf.select(model_cfg, "state_indices", default=None),
            rlt_cfg=rlt_cfg,
            subtask_classes=subtask_classes,
            rtc_enabled=bool(OmegaConf.select(model_cfg, "rtc_enabled", default=False)),
            rtc_guidance_mode=str(
                OmegaConf.select(model_cfg, "rtc_guidance_mode", default="approx")
            ),
            rtc_guidance_clip=float(
                OmegaConf.select(model_cfg, "rtc_guidance_clip", default=5.0)
            ),
            rtc_guidance_steps=OmegaConf.select(
                model_cfg, "rtc_guidance_steps", default=None
            ),
            cfgrl_guidance_scale=cfgrl_guidance_scale,
            guidance_type=str(
                OmegaConf.select(model_cfg, "guidance_type", default="positive")
            ),
        )
        _install_transforms(model, cfg, config_name)
    elif task == "rl":
        from rlinf.models.embodiment.openpi.tasks.rl import Pi0RL, Pi0RLConfig

        config_name = _require_config_name(model_cfg, task)
        noise_logvar = OmegaConf.select(
            model_cfg, "noise_logvar_range", default=[0.08, 0.16]
        )
        rl_cfg = Pi0RLConfig(
            add_value_head=bool(OmegaConf.select(cfg, "add_value_head", default=False)),
            noise_method=str(
                OmegaConf.select(model_cfg, "noise_method", default="flow_ode")
            ),
            noise_level=float(OmegaConf.select(model_cfg, "noise_level", default=0.0)),
            noise_logvar_range=tuple(float(x) for x in noise_logvar),
            joint_logprob=bool(
                OmegaConf.select(model_cfg, "joint_logprob", default=False)
            ),
            ignore_last=bool(OmegaConf.select(model_cfg, "ignore_last", default=False)),
            value_after_vlm=bool(
                OmegaConf.select(model_cfg, "value_after_vlm", default=False)
            ),
            value_vlm_mode=str(
                OmegaConf.select(model_cfg, "value_vlm_mode", default="mean_token")
            ),
            detach_critic_input=bool(
                OmegaConf.select(model_cfg, "detach_critic_input", default=False)
            ),
            chunk_critic_input=bool(
                OmegaConf.select(model_cfg, "chunk_critic_input", default=False)
            ),
            train_expert_only=bool(
                OmegaConf.select(model_cfg, "train_expert_only", default=False)
            ),
            is_nft=bool(OmegaConf.select(model_cfg, "is_nft", default=False)),
            config_name=config_name,
        )
        model = Pi0RL(
            pi0_config,
            **runtime,
            rl_cfg=rl_cfg,
            config_name=config_name,
            state_indices=OmegaConf.select(model_cfg, "state_indices", default=None),
        )
        _install_transforms(model, cfg, config_name)
    elif task == "dagger":
        from rlinf.models.embodiment.openpi.tasks.dagger import Pi0DAgger

        config_name = _require_config_name(model_cfg, task)
        model = Pi0DAgger(
            pi0_config,
            **runtime,
            config_name=config_name,
            state_indices=OmegaConf.select(model_cfg, "state_indices", default=None),
        )
        _install_transforms(model, cfg, config_name)
    elif task == "dsrl":
        from rlinf.models.embodiment.openpi.tasks.dsrl import (
            Pi0DSRL,
            Pi0DSRLConfig,
        )

        config_name = _require_config_name(model_cfg, task)
        train_expert_only = OmegaConf.select(
            model_cfg, "train_expert_only", default=None
        )
        if train_expert_only is not None and not bool(train_expert_only):
            logger.warning(
                "openpi.train_expert_only=False is ignored for task=dsrl; "
                "the Pi0 decoder is always frozen."
            )
        hidden = OmegaConf.select(
            model_cfg, "dsrl_hidden_dims", default=[128, 128, 128]
        )
        dsrl_cfg = Pi0DSRLConfig(
            state_dim=int(OmegaConf.select(model_cfg, "dsrl_state_dim", default=8)),
            action_noise_dim=int(
                OmegaConf.select(model_cfg, "dsrl_action_noise_dim", default=32)
            ),
            num_q_heads=int(
                OmegaConf.select(model_cfg, "dsrl_num_q_heads", default=10)
            ),
            image_latent_dim=int(
                OmegaConf.select(model_cfg, "dsrl_image_latent_dim", default=64)
            ),
            state_latent_dim=int(
                OmegaConf.select(model_cfg, "dsrl_state_latent_dim", default=64)
            ),
            hidden_dims=tuple(int(x) for x in hidden),
        )
        model = Pi0DSRL(
            pi0_config,
            **runtime,
            config_name=config_name,
            state_indices=OmegaConf.select(model_cfg, "state_indices", default=None),
            dsrl_cfg=dsrl_cfg,
        )
        _install_transforms(model, cfg, config_name)
    else:
        raise ValueError(
            f"actor.model.openpi.task={task!r} is not supported; "
            "use 'eval', 'sft', 'rl', 'dagger', or 'dsrl'."
        )

    if full_weights_path is not None:
        load_full_weights(
            model,
            full_weights_path,
            expect_rlt=task in ("sft", "eval")
            and bool(OmegaConf.select(model_cfg, "use_rlt", default=False)),
        )
    elif safetensors_path is not None:
        load_base_safetensors(model, safetensors_path)

    _freeze_after_load(model, task)
    _apply_openpi_param_dtypes(model, target_dtype)

    n_params = sum(param.numel() for param in model.parameters())
    source = full_weights_path if full_weights_path is not None else safetensors_path
    logger.info(
        "openpi[%s]: loaded %s (%.2fB params) from %s precision=%s "
        "num_steps=%s action_horizon=%s action_chunk=%s cfgrl_guidance_scale=%s",
        task,
        pi0_config,
        n_params / 1e9,
        source,
        cfg.precision,
        num_steps,
        action_horizon,
        action_chunk,
        cfgrl_guidance_scale,
    )
    return model


def _freeze_after_load(model, task: str) -> None:
    """Freeze after weights load so ``requires_grad`` is the post-load truth."""
    if task == "rl" and getattr(model, "rl_cfg", None) is not None:
        if model.rl_cfg.train_expert_only:
            frozen = model.freeze_vlm()
            logger.info(
                "openpi[rl]: train_expert_only=True; froze %d parameter "
                "tensors (SigLIP + gemma expert-0) after weight load",
                frozen,
            )
        return
    if task == "dsrl":
        frozen = model.freeze_vlm(freeze_action_expert=True)
        logger.info(
            "openpi[dsrl]: froze %d Pi0 parameter tensors after weight "
            "load; SAC heads remain trainable",
            frozen,
        )


def _apply_openpi_param_dtypes(model, target_dtype) -> None:
    """Apply OpenPI's selective mixed precision after checkpoint load.

    YAML ``precision: null`` (OpenPI default) and ``bf16`` both mean: Gemma /
    SigLIP weights in bf16, RMSNorm + vision stem + action/value heads in fp32.
    A global ``model.to(bf16)`` would also cast those fp32 islands and is the
    source of higher PPO KL versus OpenPI. ``fp32`` keeps the whole net in
    fp32 (SFT).
    """
    import torch

    if target_dtype is None or target_dtype == torch.bfloat16:
        model.to_bfloat16_for_selected_params("bfloat16")
        head_dtype = torch.bfloat16
    elif target_dtype == torch.float32:
        model.to_bfloat16_for_selected_params("float32")
        head_dtype = torch.float32
    else:
        model.to(target_dtype)
        head_dtype = target_dtype

    # FSDP1 flattens the parameters of one wrap unit into a single tensor and
    # requires one dtype. The subtask classification head is not a wrap unit of
    # its own, so it follows the backbone it shares a unit with.
    head = getattr(model, "subtask_classifier", None)
    if head is not None:
        head.to(dtype=head_dtype)

    align_projector = getattr(model, "align_projector", None)
    if align_projector is not None:
        align_projector.to(dtype=head_dtype)

    sample_keys = (
        "img.stem.weight",
        "img.pos_embedding",
        "llm.layers.0.pre_attention_norms.0.scale",
        "llm.layers.0.attn.q_proj.0.weight",
        "action_out_proj.weight",
        "state_proj.weight",
        "value_head.mlp.0.weight",
        "subtask_classifier.out.weight",
    )
    named = dict(model.named_parameters())
    parts = [f"{key}={named[key].dtype}" for key in sample_keys if key in named]
    if parts:
        logger.info("openpi param dtypes: %s", ", ".join(parts))


def _pi0_dtype_name(target_dtype) -> str:
    """Map a torch dtype onto ``Pi0Config.dtype`` (embed dtype)."""
    import torch

    if target_dtype is None or target_dtype == torch.bfloat16:
        return "bfloat16"
    if target_dtype == torch.float32:
        return "float32"
    if target_dtype == torch.float16:
        return "float16"
    raise ValueError(
        f"Unsupported openpi dtype {target_dtype!r}; "
        "expected float32, float16, or bfloat16."
    )


def _resolve_action_horizon_and_chunk(cfg, model_cfg) -> tuple[int, int]:
    """Split model horizon from the env-executed chunk.

    ``num_action_chunks`` / ``openpi.action_chunk`` is the env interface.
    The network horizon is ``openpi.action_horizon`` when set, otherwise the
    official OpenPI ``TrainConfig`` for ``config_name``, otherwise
    ``num_action_chunks``.
    """
    from omegaconf import OmegaConf

    chunk = OmegaConf.select(model_cfg, "action_chunk", default=None)
    action_chunk = int(chunk) if chunk is not None else int(cfg.num_action_chunks)

    yaml_horizon = OmegaConf.select(model_cfg, "action_horizon", default=None)
    if yaml_horizon is not None:
        return int(yaml_horizon), action_chunk

    config_name = str(OmegaConf.select(model_cfg, "config_name", default="") or "")
    if config_name:
        from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config

        official_horizon = int(
            get_openpi_config(
                config_name,
                model_path=cfg.model_path,
                data_kwargs=_resolve_data_kwargs(cfg),
            ).model.action_horizon
        )
        return official_horizon, action_chunk

    return int(cfg.num_action_chunks), action_chunk


def _require_config_name(model_cfg, task: str) -> str:
    from omegaconf import OmegaConf

    config_name = str(OmegaConf.select(model_cfg, "config_name", default=""))
    if not config_name:
        raise ValueError(
            f"actor.model.openpi.config_name is required for task={task!r} "
            "(it selects the upstream openpi TrainConfig)."
        )
    return config_name


def _resolve_subtask_classes(model_cfg) -> list[str] | None:
    """Resolve the class-id -> subtask text table of the classification head.

    Accepts either an inline ``openpi.subtask_classes`` list (class id = list
    position) or ``openpi.subtask_classes_path`` pointing at the dataset's
    ``meta/subtasks.jsonl``. The ids have to be contiguous because they are the
    classifier's output indices, and their count is cross-checked against
    ``num_subtask_classes`` so a stale table cannot silently shift labels.

    Args:
        model_cfg: ``actor.model`` config node.

    Returns:
        Subtask texts ordered by class id, or ``None`` when no table is set.
    """
    from omegaconf import OmegaConf

    inline = OmegaConf.select(model_cfg, "subtask_classes", default=None)
    path = OmegaConf.select(model_cfg, "subtask_classes_path", default=None)
    if inline is not None and path is not None:
        raise ValueError(
            "set only one of openpi.subtask_classes and "
            "openpi.subtask_classes_path; both are configured."
        )
    if inline is not None:
        texts = [str(text) for text in inline]
        table = dict(enumerate(texts))
    elif path is not None:
        from rlinf.models.embodiment.openpi.transforms.subtask import (
            load_subtask_table,
        )

        table = load_subtask_table(path)
    else:
        return None

    indices = sorted(table)
    if indices != list(range(len(indices))):
        raise ValueError(
            f"the subtask class table needs contiguous indices 0..K-1; got {indices}."
        )
    configured = OmegaConf.select(model_cfg, "num_subtask_classes", default=None)
    if configured is not None and int(configured) != len(indices):
        raise ValueError(
            f"actor.model.openpi.num_subtask_classes={int(configured)} but the "
            f"class table has {len(indices)} entries."
        )
    texts = [table[index] for index in indices]
    logger.info(
        "openpi: loaded %d subtask classes: %s",
        len(texts),
        "; ".join(f"{index}={text}" for index, text in enumerate(texts)),
    )
    return texts


def _subtask_stage_enabled(cfg) -> bool:
    """Whether serving runs a subtask stage, and so needs its tokenizer."""
    from omegaconf import OmegaConf

    if bool(OmegaConf.select(cfg, "openpi.sample_subtask_prediction", default=False)):
        return True
    if bool(OmegaConf.select(cfg, "openpi.subtask_classification", default=False)):
        return True
    mode = OmegaConf.select(cfg, "openpi.subtask_mode", default=None)
    return mode is not None and str(mode) in ("auto", "classifier", "generate")


def _resolve_data_kwargs(cfg):
    from omegaconf import OmegaConf

    data_kwargs = OmegaConf.select(cfg, "openpi_data", default=None)
    if data_kwargs is not None:
        data_kwargs = OmegaConf.to_container(data_kwargs, resolve=True)
    else:
        data_kwargs = {}
    if _subtask_stage_enabled(cfg):
        # The serving pipeline needs the subtask tokenizer installed so the
        # action branch can be conditioned on the predicted text.
        data_kwargs.setdefault("subtask_prediction", True)
    return data_kwargs or None


def _install_transforms(model, cfg, config_name: str):
    from rlinf.models.embodiment.openpi.transforms.pipeline import (
        build_openpi_transforms,
    )

    input_transforms, output_transforms = build_openpi_transforms(
        cfg.model_path, config_name, data_kwargs=_resolve_data_kwargs(cfg)
    )
    model.setup_transforms(input_transforms, output_transforms)
    return model
