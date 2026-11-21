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

"""FSDP CFG Worker for Classifier-Free Guidance training.

Extends FSDPSftWorker with pre-computed advantage labels and
CfgMixtureDataset for weighted sampling across datasets.
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils._pytree import tree_map

from rlinf.data.datasets.recap.cfg_model import (
    AdvantagePreservingDataset,
    CFGDataLoaderImpl,
    CfgMixtureDataset,
    TokenizePromptWithGuidance,
)
from rlinf.data.datasets.recap.utils import (
    cast_image_features,
)
from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager
from rlinf.models.embodiment.openpi.transforms.subtask import (
    SubtaskPaligemmaTokenizer,
    TokenizePi05SubtaskGuidanceInputs,
)
from rlinf.scheduler import Cluster, Worker
from rlinf.utils.distributed import all_reduce_dict
from rlinf.utils.metric_utils import append_to_dict
from rlinf.utils.placement import HybridComponentPlacement
from rlinf.utils.pytree import register_pytree_dataclasses
from rlinf.workers.sft.fsdp_sft_worker import FSDPSftWorker

# Suppress libdav1d/ffmpeg verbose logging
try:
    import av

    av.logging.set_level(av.logging.FATAL)
except ImportError:
    pass


class FSDPCfgWorker(FSDPSftWorker):
    """FSDP worker for CFG (Classifier-Free Guidance) training.

    Extends FSDPSftWorker to load datasets with pre-computed advantages,
    use CfgMixtureDataset for weighted sampling, and pass advantage
    labels to model.forward for guidance selection.
    """

    def __init__(self, cfg: DictConfig):
        Worker.__init__(self)
        FSDPModelManager.__init__(self, cfg.actor, self._world_size, self._rank)

        self.cfg = cfg
        Worker.torch_platform.set_device(int(os.environ.get("LOCAL_RANK", 0)))
        self.device = Worker.torch_platform.current_device()

        self._component_placement = HybridComponentPlacement(cfg, Cluster())

        self.global_batch_size = self.cfg.actor.global_batch_size
        self.micro_batch_size = self.cfg.actor.micro_batch_size
        self.eval_batch_size = self.cfg.actor.get("eval_batch_size", 1)

        assert (
            self.global_batch_size % (self.micro_batch_size * self._world_size) == 0
        ), "global_batch_size is not divisible by micro_batch_size * world_size"
        self.gradient_accumulation = (
            self.global_batch_size // self.micro_batch_size // self._world_size
        )

        self.data_loader, self.data_config = self.build_dataloader()
        self.data_iter = iter(self.data_loader)
        self.eval_data_loader = None

        self.global_step = 0
        self._data_epoch = 0
        self._data_iter_offset = 0
        self._sla_injector = None
        self._sla_injector_built = False

    def _get_sla_injector(self):
        """Lazily build the SLA feature injector on first training use.

        The frozen target model is several gigabytes; deferring it keeps the
        FSDP setup peak and eval-only runs from paying for weights they do not
        need.
        """
        if not self._sla_injector_built:
            self._sla_injector = self._build_sla_injector()
            self._sla_injector_built = True
        return self._sla_injector

    def _build_sla_injector(self):
        """Build the SLA feature injector when the config enables alignment."""
        sla = OmegaConf.select(self.cfg.actor.model, "openpi.sla", default=None)
        if sla is None or not bool(OmegaConf.select(sla, "enabled", default=False)):
            return None
        from rlinf.models.embodiment.sla.config import SLAConfig
        from rlinf.models.embodiment.sla.injector import SlaBatchInjector

        sla_config = SLAConfig(**OmegaConf.to_container(sla, resolve=True))
        return SlaBatchInjector(sla_config, device=self.device)

    @staticmethod
    def _load_advantages_lookup(
        data_path: str,
        advantage_tag: str | None = None,
    ) -> dict[tuple[int, int], bool]:
        """Load advantage lookup from meta/advantages_{tag}.parquet or meta/advantages.parquet.

        Args:
            data_path: Path to LeRobot dataset.
            advantage_tag: Advantage tag name. If None, loads meta/advantages.parquet.

        Returns:
            Dict mapping (episode_index, frame_index) -> bool.
        """
        import pandas as pd

        if advantage_tag:
            meta_path = Path(data_path) / "meta" / f"advantages_{advantage_tag}.parquet"
        else:
            meta_path = Path(data_path) / "meta" / "advantages.parquet"

        if not meta_path.exists():
            raise FileNotFoundError(
                f"Advantage file not found: {meta_path}. "
                f"Run compute_advantages.py first."
            )

        adv_df = pd.read_parquet(meta_path)

        lookup = dict(
            zip(
                zip(
                    adv_df["episode_index"].values.astype(int).tolist(),
                    adv_df["frame_index"].values.astype(int).tolist(),
                ),
                adv_df["advantage"].values.astype(bool).tolist(),
            )
        )
        return lookup

    def build_dataloader(self):
        """Build CFG dataloader with advantage-weighted sampling across datasets."""
        try:  # lerobot >= 0.2 layout
            import lerobot.datasets.lerobot_dataset as lerobot_dataset
        except ModuleNotFoundError:  # lerobot < 0.2
            import lerobot.common.datasets.lerobot_dataset as lerobot_dataset
        import openpi.training.data_loader as openpi_data_loader
        import openpi.transforms as transforms

        from rlinf.data.storage.lerobot import resolve_lerobot_dataset_root
        from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config

        data_cfg = self.cfg.get("data", {})
        openpi_cfg = self.cfg.actor.model.openpi
        advantage_tag = data_cfg.get("advantage_tag", None)

        datasets_config = data_cfg.get("train_data_paths", [])
        if not datasets_config:
            raise ValueError(
                "At least one dataset must be provided in data.train_data_paths. "
                "Each dataset should have 'dataset_path' and optionally 'episodes' and 'weight' fields."
            )

        first_path = datasets_config[0]["dataset_path"]
        train_subtask = bool(
            OmegaConf.select(
                self.cfg.actor.model.openpi,
                "train_subtask_prediction",
                default=False,
            )
        )
        data_kwargs = OmegaConf.select(
            self.cfg.actor.model, "openpi_data", default=None
        )
        if data_kwargs is not None:
            data_kwargs = OmegaConf.to_container(data_kwargs, resolve=True)
        config = get_openpi_config(
            openpi_cfg.config_name,
            model_path=self.cfg.actor.model.model_path,
            batch_size=self.cfg.actor.micro_batch_size * self._world_size,
            repo_id=first_path,
            data_kwargs=data_kwargs,
        )
        if train_subtask:
            config = self._with_subtask_labels(config, first_path)
        data_config = config.data.create(config.assets_dirs, config.model)

        model_transforms = self._build_model_transforms(data_config, train_subtask)
        # ``create_base_config`` only looks under its default assets dir, so a
        # pinned ``openpi_data.norm_stats_path`` has to be applied here for the
        # training Normalize transform to see it.
        from rlinf.models.embodiment.openpi.transforms.pipeline import (
            norm_stats_path_from_data_kwargs,
            select_openpi_norm_stats,
        )

        norm_stats_path = norm_stats_path_from_data_kwargs(data_kwargs)
        norm_stats = select_openpi_norm_stats(
            data_config.norm_stats,
            norm_stats_path=norm_stats_path,
        )
        if not norm_stats:
            self.log_warning(
                "No norm stats loaded; actions/states train unnormalized. Set "
                "actor.model.openpi_data.norm_stats_path."
            )
        else:
            self.log_info(
                f"Loaded norm stats for {sorted(norm_stats)} from {norm_stats_path}"
            )

        datasets_with_weights = []
        for ds_config in datasets_config:
            data_path = ds_config["dataset_path"]
            dataset_root = resolve_lerobot_dataset_root(data_path)
            episodes = ds_config.get("episodes")
            weight = ds_config.get("weight", 1.0)

            dataset_meta = lerobot_dataset.LeRobotDatasetMetadata(
                data_path, root=dataset_root
            )
            base_dataset = lerobot_dataset.LeRobotDataset(
                data_path,
                root=dataset_root,
                episodes=episodes,
                delta_timestamps={
                    key: [
                        t / dataset_meta.fps for t in range(config.model.action_horizon)
                    ]
                    for key in data_config.action_sequence_keys
                },
            )

            base_dataset.hf_dataset = cast_image_features(base_dataset.hf_dataset)

            if episodes is not None:
                self._fix_episode_data_index(base_dataset, episodes)

            if data_config.prompt_from_task:
                base_dataset = openpi_data_loader.TransformedDataset(
                    base_dataset,
                    [transforms.PromptFromLeRobotTask(dataset_meta.tasks)],
                )

            # RepackTransform strips all keys except OpenPI required ones,
            # so AdvantagePreservingDataset is needed to restore the advantage field.
            transforms_list = [
                *data_config.repack_transforms.inputs,
                *data_config.data_transforms.inputs,
                transforms.Normalize(
                    norm_stats, use_quantiles=data_config.use_quantile_norm
                ),
                *model_transforms,
            ]
            transformed_dataset = openpi_data_loader.TransformedDataset(
                base_dataset, transforms_list
            )

            advantages_lookup = self._load_advantages_lookup(data_path, advantage_tag)
            if self._rank == 0:
                adv_filename = (
                    f"advantages_{advantage_tag}.parquet"
                    if advantage_tag
                    else "advantages.parquet"
                )
                self.log_info(
                    f"Loaded advantages from "
                    f"meta/{adv_filename} ({len(advantages_lookup)} entries)"
                )

            final_dataset = AdvantagePreservingDataset(
                base_dataset=base_dataset,
                transformed_dataset=transformed_dataset,
                advantages_lookup=advantages_lookup,
            )

            datasets_with_weights.append((final_dataset, weight))

            if self._rank == 0:
                self.log_info(
                    f"Loaded dataset: {data_path} "
                    f"({len(final_dataset)} samples, weight={weight})"
                )

        combined_dataset = CfgMixtureDataset(
            datasets=datasets_with_weights,
            mode="train",
            balance_dataset_weights=data_cfg.get("balance_dataset_weights", True),
            seed=data_cfg.get("seed", 42),
        )

        torch_data_loader = self._create_torch_dataloader(
            combined_dataset, config, openpi_data_loader
        )

        data_loader = CFGDataLoaderImpl(data_config, torch_data_loader)
        return data_loader, data_loader.data_config()

    def _with_subtask_labels(self, config: Any, dataset_path: str) -> Any:
        """Attach the per-frame subtask mapping to the OpenPI data config."""
        from rlinf.data.storage.lerobot import resolve_lerobot_dataset_root
        from rlinf.models.embodiment.openpi.transforms.subtask import load_subtasks

        if not hasattr(config.data, "subtask_prediction"):
            raise ValueError(
                "actor.model.openpi.train_subtask_prediction is set but "
                f"{type(config.data).__name__} has no 'subtask_prediction' field."
            )
        subtasks = load_subtasks(resolve_lerobot_dataset_root(dataset_path))
        if not subtasks:
            self.log_warning(
                "train_subtask_prediction is enabled but no meta/subtasks.jsonl "
                f"was found under {dataset_path}; frames train on the plain pi0.5 "
                "prompt and the subtask loss stays zero."
            )
        max_subtask_len = int(
            OmegaConf.select(self.cfg.actor.model.openpi, "max_subtask_len", default=20)
        )
        self._validate_subtask_classes(subtasks, dataset_path)
        return dataclasses.replace(
            config,
            data=dataclasses.replace(
                config.data,
                subtask_prediction=True,
                subtasks=subtasks,
                max_subtask_len=max_subtask_len,
            ),
        )

    def _validate_subtask_classes(
        self, subtasks: dict[int, str], dataset_path: str
    ) -> None:
        """Check the class table the subtask classification head trains against.

        ``subtask_index`` is the class id, so the mapping has to be ``0..K-1``
        and ``K`` has to match ``num_subtask_classes``. A mismatch would train
        the head on shifted labels without any visible error, hence the hard
        failure instead of a warning.
        """
        openpi_cfg = self.cfg.actor.model.openpi
        if not bool(
            OmegaConf.select(openpi_cfg, "subtask_classification", default=False)
        ):
            return
        configured = int(OmegaConf.select(openpi_cfg, "num_subtask_classes", default=0))
        indices = sorted(subtasks)
        if indices != list(range(len(indices))):
            raise ValueError(
                "subtask_classification needs contiguous subtask indices 0..K-1 "
                f"from {dataset_path}/meta/subtasks.jsonl; got {indices}."
            )
        if configured != len(indices):
            raise ValueError(
                f"actor.model.openpi.num_subtask_classes={configured} but "
                f"{dataset_path}/meta/subtasks.jsonl has {len(indices)} classes."
            )
        if self._rank == 0:
            table = "; ".join(f"{index}={subtasks[index]}" for index in indices)
            self.log_info(f"[subtask] class table ({len(indices)} classes): {table}")

    def _build_model_transforms(
        self, data_config: Any, train_subtask: bool = False
    ) -> list:
        """Replace the prompt tokenizer with its guidance variant.

        When subtask prediction is on, the data config already uses
        ``TokenizePi05SubtaskInputs``; its guidance counterpart keeps the same
        subtask layout on all three prompts so the CFG branches can be stacked.
        """
        tokenizer = None
        for t in data_config.model_transforms.inputs:
            if hasattr(t, "tokenizer"):
                tokenizer = t.tokenizer
                break

        if tokenizer is None:
            raise ValueError("Cannot find tokenizer in model_transforms")

        model_transforms = []
        for t in data_config.model_transforms.inputs:
            name = type(t).__name__
            if name == "TokenizePi05SubtaskInputs":
                if not isinstance(tokenizer, SubtaskPaligemmaTokenizer):
                    raise ValueError(
                        "Subtask tokenization requires SubtaskPaligemmaTokenizer; "
                        f"got {type(tokenizer).__name__}."
                    )
                model_transforms.append(
                    TokenizePi05SubtaskGuidanceInputs(
                        tokenizer=tokenizer,
                        discrete_state_input=getattr(t, "discrete_state_input", False),
                        max_subtask_len=getattr(t, "max_subtask_len", 20),
                    )
                )
            elif name == "TokenizePrompt":
                if train_subtask:
                    raise ValueError(
                        "actor.model.train_subtask_prediction is enabled but the "
                        "data config still emits TokenizePrompt; the Zerith data "
                        "config did not apply the subtask transform."
                    )
                model_transforms.append(
                    TokenizePromptWithGuidance(
                        tokenizer=tokenizer,
                        discrete_state_input=getattr(t, "discrete_state_input", False),
                    )
                )
            else:
                model_transforms.append(t)

        return model_transforms

    def _fix_episode_data_index(self, dataset: Any, episodes: list) -> None:
        """Fix LeRobotDataset episode_data_index when using specific episodes.

        LeRobotDataset has a bug where episode_data_index doesn't match the
        original episode indices when filtering by episodes. This fixes that.

        Dataset format v3.0 (lerobot >= 0.4) dropped ``episode_data_index``
        along with the bug, so there is nothing to patch there.
        """
        if getattr(dataset, "episode_data_index", None) is None:
            return

        ep_idx_mapping = {ep: i for i, ep in enumerate(sorted(episodes))}
        max_ep_idx = max(episodes) + 1

        old_from = dataset.episode_data_index["from"]
        old_to = dataset.episode_data_index["to"]

        new_from = torch.full((max_ep_idx,), -1, dtype=old_from.dtype)
        new_to = torch.full((max_ep_idx,), -1, dtype=old_to.dtype)

        for orig_ep, new_idx in ep_idx_mapping.items():
            new_from[orig_ep] = old_from[new_idx]
            new_to[orig_ep] = old_to[new_idx]

        dataset.episode_data_index["from"] = new_from
        dataset.episode_data_index["to"] = new_to

    def _create_torch_dataloader(
        self,
        dataset: Any,
        config: Any,
        openpi_data_loader: Any,
        shuffle: bool = True,
    ) -> Any:
        """Create PyTorch DataLoader with distributed sampler."""
        batch_size = config.batch_size
        sampler = None

        if torch.distributed.is_initialized():
            sampler = torch.utils.data.distributed.DistributedSampler(
                dataset,
                num_replicas=self._world_size,
                rank=self._rank,
                shuffle=shuffle,
                drop_last=True,
            )
            local_batch_size = batch_size // self._world_size
        else:
            local_batch_size = batch_size

        # Use data config overrides if available, otherwise fall back to OpenPI defaults.
        data_cfg = self.cfg.get("data", {})
        num_workers = int(data_cfg.get("num_workers", config.num_workers))
        return torch.utils.data.DataLoader(
            dataset,
            batch_size=local_batch_size,
            shuffle=(sampler is None and shuffle),
            sampler=sampler,
            drop_last=True,
            num_workers=num_workers,
            pin_memory=True,
            prefetch_factor=4 if num_workers > 0 else None,
            persistent_workers=num_workers > 0,
        )

    def run_training(self):
        """Run one training step with advantage-based CFG guidance."""
        with self.worker_timer():
            if self.cfg.actor.get("enable_offload", False):
                with self.device_lock:
                    self.load_param_and_grad(self.device)
                    self.load_optimizer(self.device)

            self.model.train()

            assert (
                self.cfg.actor.global_batch_size
                % (self.cfg.actor.micro_batch_size * self._world_size)
                == 0
            ), "global_batch_size is not divisible by micro_batch_size * world_size"

            self.gradient_accumulation = (
                self.cfg.actor.global_batch_size
                // self.cfg.actor.micro_batch_size
                // self._world_size
            )

            metrics = {}
            avg_loss = 0.0

            for idx in range(self.gradient_accumulation):
                backward_ctx = self.before_micro_batch(
                    self.model,
                    is_last_micro_batch=(idx + 1) == self.gradient_accumulation,
                )

                try:
                    observation, actions, advantage = next(self.data_iter)
                except StopIteration:
                    self._data_epoch = getattr(self, "_data_epoch", 0) + 1
                    self._current_epoch = self._data_epoch
                    self._data_iter_offset = 0
                    self.data_loader.set_epoch(self._data_epoch)
                    self.data_iter = iter(self.data_loader)
                    observation, actions, advantage = next(self.data_iter)
                self._data_iter_offset += 1

                register_pytree_dataclasses(observation)
                align_targets = align_mask = None
                sla_injector = self._get_sla_injector()
                if sla_injector is not None:
                    align_targets, align_mask = sla_injector.inject(
                        observation.images, observation.image_masks
                    )
                observation = tree_map(
                    lambda x: (
                        torch.as_tensor(x)
                        .contiguous()
                        .to(self.device, non_blocking=True)
                    ),
                    observation,
                )
                actions = actions.to(torch.float32).to(self.device, non_blocking=True)
                advantage = advantage.to(self.device, non_blocking=True)

                model_data = {
                    "observation": observation,
                    "actions": actions,
                    "advantage": advantage,
                }
                if align_targets is not None:
                    model_data["align_targets"] = align_targets.to(
                        self.device, non_blocking=True
                    )
                    model_data["align_mask"] = align_mask.to(
                        self.device, non_blocking=True
                    )

                with self.amp_context:
                    loss, metrics_data = self.model(data=model_data)
                    loss = loss.mean()

                loss = loss / self.gradient_accumulation
                avg_loss += loss.detach().item()
                with backward_ctx:
                    self.grad_scaler.scale(loss).backward()

                if metrics_data is not None:
                    append_to_dict(metrics, metrics_data)

            grad_norm, lr_list = self.optimizer_step()
            self.optimizer.zero_grad(set_to_none=True)

            lr_value = (
                lr_list[0] if len(lr_list) > 0 else self.optimizer.param_groups[0]["lr"]
            )
            grad_norm_value = (
                float(grad_norm) if isinstance(grad_norm, torch.Tensor) else grad_norm
            )
            append_to_dict(
                metrics,
                {
                    "loss": avg_loss,
                    "learning_rate": lr_value,
                    "grad_norm": grad_norm_value,
                },
            )

            self.lr_scheduler.step()

            count_keys = {
                "conditional_count",
                "unconditional_count",
                "positive_label_count",
                "negative_label_count",
                "positive_conditional_count",
                "positive_unconditional_count",
                "negative_conditional_count",
                "negative_unconditional_count",
            }
            loss_sum_keys = {
                "conditional_loss_sum",
                "unconditional_loss_sum",
                "positive_conditional_loss_sum",
                "positive_unconditional_loss_sum",
                "negative_conditional_loss_sum",
                "negative_unconditional_loss_sum",
            }
            special_keys = count_keys | loss_sum_keys
            has_cfg_metrics = any(k in metrics for k in special_keys)

            if has_cfg_metrics:
                sum_m = {k: np.sum(v) for k, v in metrics.items() if k in special_keys}
                mean_m = {
                    k: np.mean(v) for k, v in metrics.items() if k not in special_keys
                }
                sum_m = all_reduce_dict(sum_m, op=torch.distributed.ReduceOp.SUM)
                mean_m = all_reduce_dict(mean_m, op=torch.distributed.ReduceOp.AVG)

                total = sum_m.get("conditional_count", 0) + sum_m.get(
                    "unconditional_count", 0
                )
                if total > 0:
                    mean_m["conditional_ratio"] = (
                        sum_m.get("conditional_count", 0) / total
                    )
                    mean_m["unconditional_ratio"] = (
                        sum_m.get("unconditional_count", 0) / total
                    )
                    mean_m["positive_label_ratio"] = (
                        sum_m.get("positive_label_count", 0) / total
                    )
                    mean_m["negative_label_ratio"] = (
                        sum_m.get("negative_label_count", 0) / total
                    )
                    mean_m["positive_conditional_ratio"] = (
                        sum_m.get("positive_conditional_count", 0) / total
                    )
                    mean_m["positive_unconditional_ratio"] = (
                        sum_m.get("positive_unconditional_count", 0) / total
                    )
                    mean_m["negative_conditional_ratio"] = (
                        sum_m.get("negative_conditional_count", 0) / total
                    )
                    mean_m["negative_unconditional_ratio"] = (
                        sum_m.get("negative_unconditional_count", 0) / total
                    )

                positive_total = sum_m.get("positive_label_count", 0)
                if positive_total > 0:
                    mean_m["positive_effective_conditional_ratio"] = (
                        sum_m.get("positive_conditional_count", 0) / positive_total
                    )
                    mean_m["positive_effective_unconditional_ratio"] = (
                        sum_m.get("positive_unconditional_count", 0) / positive_total
                    )

                negative_total = sum_m.get("negative_label_count", 0)
                if negative_total > 0:
                    mean_m["negative_effective_conditional_ratio"] = (
                        sum_m.get("negative_conditional_count", 0) / negative_total
                    )
                    mean_m["negative_effective_unconditional_ratio"] = (
                        sum_m.get("negative_unconditional_count", 0) / negative_total
                    )

                loss_map = {
                    "conditional_loss": (
                        "conditional_loss_sum",
                        "conditional_count",
                    ),
                    "unconditional_loss": (
                        "unconditional_loss_sum",
                        "unconditional_count",
                    ),
                    "positive_conditional_loss": (
                        "positive_conditional_loss_sum",
                        "positive_conditional_count",
                    ),
                    "positive_unconditional_loss": (
                        "positive_unconditional_loss_sum",
                        "positive_unconditional_count",
                    ),
                    "negative_conditional_loss": (
                        "negative_conditional_loss_sum",
                        "negative_conditional_count",
                    ),
                    "negative_unconditional_loss": (
                        "negative_unconditional_loss_sum",
                        "negative_unconditional_count",
                    ),
                }
                for metric_name, (loss_key, count_key) in loss_map.items():
                    count = sum_m.get(count_key, 0)
                    if count > 0:
                        mean_m[metric_name] = sum_m.get(loss_key, 0) / count

                train_metrics = mean_m
            else:
                train_metrics = all_reduce_dict(
                    {k: np.mean(v) for k, v in metrics.items()},
                    op=torch.distributed.ReduceOp.AVG,
                )

            self._log_subtask_metrics(train_metrics)
            return train_metrics

    def set_global_step(self, global_step):
        self.global_step = global_step

        if hasattr(self.model, "set_global_step"):
            self.model.set_global_step(global_step)

        loader_len = len(self.data_loader)
        if loader_len == 0:
            return

        grad_accum = (
            self.cfg.actor.global_batch_size
            // self.cfg.actor.micro_batch_size
            // self._world_size
        )
        steps_per_epoch = max(1, loader_len // grad_accum)
        new_epoch = global_step // steps_per_epoch

        current_epoch = getattr(self, "_current_epoch", -1)
        if current_epoch != new_epoch:
            self._current_epoch = new_epoch
            self._data_epoch = new_epoch
            self._data_iter_offset = 0
            self.data_loader.set_epoch(new_epoch)
            self.data_iter = iter(self.data_loader)
