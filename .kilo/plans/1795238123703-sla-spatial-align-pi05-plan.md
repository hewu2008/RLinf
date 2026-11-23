# SLA（Spatial-Language-Action 对齐训练）移植到 RLinf pi0.5 管线 — 实施规划

## 1. 背景与方法本质

SLA 工程（`/data/4T-1/zhangrui/Spatial-Forcing/SLA`）在 pi0/pi0.5 flow-matching 训练之上附加一个**空间对齐损失**（对应论文 "Scaling Spatial-Language-Action Model via Continual Pre-training" / Spatial Forcing）：

```
loss = action_loss(flow-matching MSE) + align_loss_coeff * align_loss
```

- `align_loss`：取 PaliGemma（expert-0）第 `vla_layers_align` 层 Block 残差输出的**图像 token 段**，经 `AlignProjector`（`[LayerNorm] → fc1 → GELU → fc2`）投影，与冻结的 VGGT/OmniVGGT 第 `vggt_layers_align` 层特征（经 bilinear `custom_pooling` 重采样到 VLA token 网格）做 **masked cosine 对齐**（逐 token `1 − cos`，按 `align_mask` 加权，mask 计数下取均值）。
- 对齐目标由 **PyTorch 版 VGGT**（冻结、eval、no_grad、bf16 autocast）计算——SLA 的 JAX 训练里这一步本来就是 torch 实现（`TorchAlignFeatureExtractor` + `AsyncAlignFeatureWorker`），可直接复用。
- 接入点：RECAP Step 4 CFG 训练（`OpenPi0ForCFGActionPrediction` + `FSDPCfgWorker`，wheel `rlinf-openpi==0.1.1`）与普通 pi05 SFT（`rlinf/models/embodiment/openpi/pi0.py` + `FSDPVlaSftWorker`）。
- 推理路径完全不变（对齐只是训练正则）；CFG 的 guidance 采样、subtask 头、RTC 均不受影响。

## 2. 已确认的决策（用户拍板）

| 决策点 | 结论 |
|---|---|
| 接入范围 | Step 4 CFG 训练 + 普通 SFT 管线（`rlinf/models/embodiment/openpi/pi0.py`）两处 |
| 对齐目标模型 | OmniVGGT 为默认（权重本地已有 `checkpoints/omnivggt/OmniVGGT.safetensors`）；`align_target_model: auto/vggt/omnivggt` 选择逻辑一并移植 |
| 目标特征计算 | 在线异步（复刻 `AsyncAlignFeatureWorker`：先 submit 下一 batch 再取当前）；管线细节（多卡分片、dlpack 等）可简化，**数学实质必须对齐** |
| JAX vs SLA-PT 语义差异 | **以 JAX 版为准**：开启对齐时 VLA 输入关闭 RandomCrop/Rotate（保留 ColorJitter，`sf_align=True`）；`AlignProjector` 用 JAX 结构（fc1/GELU/fc2 + 可选 sigmoid-gate 跨层混合，不是 PT 版 embedding+softmax）；hidden 捕获为第 i 个 Block 残差输出（0-indexed，负数 = depth+i，gemma_2b depth=18） |
| wheel 限制 | 不动 `rlinf-openpi==0.1.1`；所有新代码放 `rlinf/models/embodiment/sla/` |
| VGGT 依赖 | 从 SLA `src/vggt`、`src/omnivggt` vendor 拷贝进 RLinf 仓库 |
| 配置开关 | YAML 开关保证默认路径与当前 pi05 实现逐位一致；`sla.enabled: false` 时代码路径与现状完全相同 |

## 3. 新文件布局

```
rlinf/models/embodiment/sla/
├── __init__.py
├── config.py            # SLAConfig dataclass（见 §6 默认值）
├── align_projector.py    # AlignProjector（JAX 语义的 PT 实现）
├── target_extractor.py   # OmniVGGT/VGGT 冻结特征提取器（TorchAlignFeatureExtractor 的移植）
├── align_provider.py     # AsyncAlignFeatureWorker 模式：submit/result，align mask 构造
├── dual_expert_forward.py# 仅当 wheel 不支持 output_hidden_states 时启用（见 T3 风险）
├── vggt/                 # vendor 自 SLA src/vggt（含 heads/utils.py 的 custom_pooling 等）
└── omnivggt/             # vendor 自 SLA src/omnivggt
examples/offline_rl/config/cfg_rl_openpi_sla.yaml   # Step 4 示例配置（SLA 开启）
tests/unit_tests/test_sla_align.py                  # 新组件单测（CPU 可跑）
```

改动（非新建）：`rlinf/models/embodiment/openpi_cfg/openpi_cfg_action_model.py`、`rlinf/models/embodiment/openpi_cfg/__init__.py`、`rlinf/models/embodiment/openpi/pi0.py`、`rlinf/models/embodiment/openpi/modules/gemma.py`、`rlinf/models/embodiment/openpi/modules/model.py`、`rlinf/models/embodiment/openpi/__init__.py`（openpi get_model）、`rlinf/workers/sft/fsdp_cfg_worker.py`、`rlinf/workers/sft/fsdp_vla_sft_worker.py`、`rlinf/config.py`（validate）、CI filter、docs EN/ZH。

## 4. 对齐复现的数学规格（JAX 基准）

实现时逐条对照 SLA 源码：`src/openpi/models/pi0_align.py`、`src/openpi/models/projectors.py`、`src/openpi/training/align_utils.py`、`src/openpi/models/model.py::preprocess_observation(sf_align=...)`、`src/openpi/models/gemma.py::HiddenCaptureSpec`。

1. **hidden 捕获**：expert-0、第 `i` 层 Block 的残差输出（post-FFN residual，pre-final-norm；scan 内 `layer_index == capture_spec.layer_index` 一次捕获），截取前 `image_token_count` 个 token（224/14=16 → 每图 256 token）。`vla_layers_align` 支持负数（depth + v）。
2. **AlignProjector（JAX 结构）**：
   - `use_vlm_norm=true`：先 `LayerNorm(llm_dim)`（llm_dim=2048）
   - `fc1: llm_dim → 2*vggt_dim`（2*1024=2048）→ GELU → `fc2: 2D → 2D`
   - `vla_adapt_layers_align`（默认 false）：`llm_emb = Σ_l projected_l * sigmoid(vla_gate_l)`，vla_gate 为每层 Linear
   - `vggt_adapt_layers_align`（默认 false）：`target = Σ_l target_l * sigmoid(vggt_gate_l)`
   - `iSF_zscore`（默认 false）：target 沿 spatial 维 zscore（eps=1e-6）
   - 双方 cast fp32，L2 normalize（`max(norm, 1e-6)`），逐 token `1 − dot`，`Σ(per_token * mask) / max(mask_sum, 1)` 后 batch mean
   - 初始化：xavier uniform（同 SLA PT 版）；与骨干共用 actor 优化器，无独立参数组（同 subtask_classifier 先例）
3. **VGGT 目标特征**：图像从 observation 原始值 `[-1,1] → [0,1]`（空图→全 1，pad 区→1.0），`preprocess_images_from_openpi` resize 到 518；OmniVGGT aggregator（`enable_camera/point/depth=False`，默认 `use_camera_params=false`）输出取第 `vggt_layers_align` 层（默认 -1 → 第 24 层；adapt 时全层），去掉 `patch_start_idx` 前缀（camera/register token），`custom_pooling`（bilinear、`use_vggt_pe=true`：先加 ratio 0.1 的 UV sincos pos embed 再 interpolate）重采样到 `reference_tokens = 每图 256`。存 bf16。
4. **align_mask**：`image_masks` 按每图 256 token repeat_interleave；`ignore_img_padding_area=true` 时再 & 上「resize-with-pad 几何的 padding 区下采样到 16×16 的 mask」（RLinf 侧无 `image_padding_mask` 字段，由提取器按输入图宽高比用与 `resize_with_pad` 相同的居中 pad 几何直接推得——pad 偏移是确定性的，见 `rlinf/models/embodiment/openpi/modules/model.py::resize_with_pad_torch` 的 `pad_h0/pad_w0` 公式）。
5. **VLA 预处理（关键差异）**：`sla.enabled` 时训练态图像增强跳过 RandomCrop/Rotate、保留 ColorJitter（JAX `sf_align=True` 语义）；VGGT 拿到的则是完全未增强的原始图。`wrist` 相机本来就不做几何增强，行为不变。
6. **总损失**：`total = flow_loss + align_loss_coeff * align_loss`（CFG 路径上再按现状叠加 subtask 损失）。`align_loss_coeff` 默认 0.5。

与 SLA PT 移植版的三处已知差异（**不**跟随，写入代码注释与文档）：PT 版保留几何增强并用 `img_wo_aug` 喂 VGGT；PT 版 adapt-layers 用 embedding+softmax 混合；PT 版 hidden 索引为 HF `output_hidden_states` 语义（存在 off-by-one）。

## 5. 任务清单（按序执行）

### T1 vendor VGGT/OmniVGGT
- 拷贝 SLA `src/vggt`、`src/omnivggt` 到 `rlinf/models/embodiment/sla/`（保留 Meta license 头），删去 `viz.py`、egg-info、`__pycache__`、无用 heads（track/dpt/camera/point 若 omnivggt 不依赖则保留最小集，先保留完整包避免 import 断链）。
- 每个 Python 文件补 Apache-2.0 头？**不**——vendor 代码保留原始 Meta license 头（与 `tests/robot_mocks` 的先例区分：那是自写 fake）。Ruff `CPY001` 对 vendor 文件用 `noxqa`/文件级排除（在 pyproject ruff 配置加 per-file ignore）。
- 检查依赖：einops（RLinf 已有）、其余按需加入 `requirements/embodied/models/sla.txt`，并在 `install.sh` 的 `install_openpi_model` 尾部按现有模式追加（遵循 install-check skill）。
- OmniVGGT 权重不入库；路径由配置指定（当前用 `/data/4T-1/zhangrui/Spatial-Forcing/SLA/checkpoints/omnivggt`）。

### T2 SLA 核心模块（纯函数，先行可测）
- `config.py`：`SLAConfig` dataclass + 校验（层索引范围、pooling_func 白名单、target_model 枚举、`infer_target_model` auto 推断）。
- `align_projector.py`：§4.2 规格。
- `target_extractor.py`：§4.3/4.4 规格；设备参数化（默认当前训练卡，`align_feature_batch_size` 分块）；输入为已到 CPU 的 observation pytree。
- `align_provider.py`：单线程 `submit(obs) / result() -> (targets, mask)`（复刻 `AsyncAlignFeatureWorker`）；首版允许同步退化。
- 单测见 T7。

### T3 hidden 捕获
- **先验证**：在目标 venv 里 `inspect.signature` wheel 的 `PaliGemmaWithExpertModel.forward`。SLA 的 `src/openpi` 与 `rlinf-openpi` 同源（同样的 transformers_replace 拷贝流程、adarms 支持），wheel 很可能已带 `output_hidden_states`。
  - 已带：直接用，但须核对层语义——HF `output_hidden_states` 收集的是每层输入 + 最终输出（即 hidden_states[i] = 第 i 层**输入**），而 JAX 捕获是第 i 层**输出**；换算 `block_out_i = hidden_states[i+1]`，最终层输出 = 最后一个元素。写单测固定该映射。
  - 未带：`dual_expert_forward.py` 逐字 vendor wheel 的双 expert 前向循环（只引用 `paligemma_with_expert` 的子模块与权重，不复制权重），插入捕获点；CFG 模型 SLA 分支改调它。**禁止**用 forward hook（wheel 的 fused 循环绕过 `GemmaDecoderLayer.forward`，hook 不触发）。
- **SFT 侧（in-tree gemma.Module）**：`gemma.Module.forward` 增加可选 `hidden_capture` 参数（dataclass `HiddenCaptureSpec(expert_index, layer_index, token_count)`，语义同 JAX：第 i 层 Block 残差输出、负数=depth+i、截前 token_count 个），默认 None 时零开销；`Pi0._flow_forward` 透传。
- `modules/model.py::preprocess_observation` 增加 `sf_align: bool = False` 参数：True 时跳过 crop/rotate，保留 ColorJitter；默认 False 行为不变。

### T4 模型接入（两处）
**共同**：`OpenPi0Config` / `Pi0Config` 增加 `sla: SLAConfig | None = None`；YAML 未配置时为 None，forward 路径与现状逐位一致。
- **CFG 侧**：新建 `OpenPi0ForCFGSLA(OpenPi0ForCFGActionPrediction)` 子类：
  - `_preprocess_observation` 覆写：sla 时禁几何增强（T3 的 sf_align 语义；若 wheel preprocessing 不支持开关，则 vendor 该函数进 sla 包并加开关）。
  - `_compute_flow_losses` 覆写：启用 T3 捕获（`token_count = 每图 256 × 图数`，从 prefix 结构算出 img_len），额外返回捕获 hidden。
  - `forward`：data dict 新增 `align_targets`、`align_mask` 键（由 worker 注入）；`total = flow + coeff * align`；metrics 增加 `align_loss`、`action_loss`。
  - `__init__` 创建 `self.align_projector`；`_no_split_names` 追加 `"align_projector"`（FSDP dtype 一致性，同 subtask_classifier 先例）；`openpi_cfg/__init__.py::get_model` 按 `cfg.openpi.sla.enabled` 选择类，projector dtype 跟随骨干 bf16。
- **SFT 侧（pi0.py）**：`sft_forward` 增加 sla 分支：`compute_loss_terms` 复用 `_flow_forward(return_prefix=True)` 改为携带 hidden capture；`sla.enabled` 时 `preprocess_observation(..., sf_align=True)`；损失聚合 `loss/vla_loss/align_loss` dict 返回（现有 dict 返回机制已支持）；`_no_split_modules` 不变，`align_projector` 加入 `_no_split_names`。`openpi/__init__.py::get_model`（openpi 的 get_model）同样按配置选择。

### T5 Worker 接入
- `FSDPCfgWorker`：
  - `__init__`/`init_worker`：`sla.enabled` 时构建 `AlignProvider`（每 rank 一个，置于本 rank 的训练卡，eval/no_grad；`vggt_weight_path` 加载 safetensors）。
  - `run_training`：取到 `(observation, actions, advantage)` 后、`tree_map` 搬 device **前**，`provider.submit(observation)`（CPU 侧），并实现「先 submit 下一 micro-batch、再取当前 targets」的 train_align.py 交错模式（StopIteration 重迭代逻辑保持现状）；targets 以 bf16 搬到 device，注入 `data={"observation":..., "actions":..., "advantage":..., "align_targets":..., "align_mask":...}`。首版可同步（submit 后立即 result），异步为后续优化——用户已确认管线节奏可不同步。
  - metrics：`align_loss`、`action_loss` 走现有 `append_to_dict` + all_reduce 聚合（非 count/sum 类，进 mean 组）。
- `FSDPVlaSftWorker.get_train_model_output`：sla 时同样在 forward 前注入 targets（batch 结构为 openpi sft dataloader 输出；provider 从 batch 的 observation 提取原始图）。
- checkpoint：`align_projector.*` 随现有 `save_checkpoint` 的 model state dict 走；旧 ckpt `load_state_dict(strict=False)` 兼容（先例：subtask_classifier）。

### T6 配置文件与校验
- 新建 `examples/offline_rl/config/cfg_rl_openpi_sla.yaml`：以 `cfg_rl_openpi.yaml` 为底，仅追加 `actor.model.openpi.sla` 块（默认值见 §6）+ 注释说明权重路径与开关语义。
- 现有 `cfg_rl_openpi.yaml` 与 SFT 示例**不加**任何 sla 键（默认关闭）。
- `rlinf/config.py::validate_cfg`：sla.enabled 时校验 `vggt_weight_path` 非空且文件存在、层索引合法、`align_target_model` 枚举、`align_loss_coeff > 0`。
- 不新增 SupportedModel：开关在同一 `model_type`（cfg_model / openpi）内分流，保证「一个 YAML 开关切换 pi05 ↔ pi05+SLA」。

### T7 单测（`tests/unit_tests/test_sla_align.py`，全 CPU）
- AlignProjector：与手写参考（LayerNorm→fc→GELU→fc→zscore→cos）逐步对值；mask 归一化（全 mask、空 mask、部分 mask）；adapt-layers sigmoid-gate 路径；fp32 精度断言。
- align mask 几何：给定 (480,640) 输入，断言 padding 区下采样 mask 与 `resize_with_pad` 公式一致。
- hidden 捕获映射：tiny 随机权重 `gemma.Module`（2 层）上断言捕获张量 == 手动逐层前向的第 i 层残差输出；负索引。
- 开关回归：`sla=None` 时 `sft_forward`/CFG `forward` 的返回结构与数值路径和现状一致（不含 align 键）。
- `infer_target_model` auto 推断。
- OmniVGGT 前向不入单测（vendor 第三方 + 需权重，归 e2e）；提取器用注入 fake aggregator 测 pooling/分块/mask 逻辑。
- 运行：`pytest tests/unit_tests/test_sla_align.py`；`pre-commit run --all-files`。

### T8 文档（EN + ZH 同步改）
- `docs/source-en/rst_source/examples/embodied/recap.rst` 与 ZH 版：Step 4 后新增 "SLA 空间对齐训练（可选）" 小节——原理（§1 两段）、配置块、开关说明（关闭=原 pi05）、与 SLA 工程的语义基准（JAX 版）及三处 PT 差异注明、权重下载路径。
- 遵循 `docs/STYLE_GUIDE.md`；用 `refine-docs`/`docs-check` skill 自查；`sphinx-build` 双语言零新告警。

### T9 CI / 仓库规则收尾
- `.github/workflows/ci-tests.yml`：新增 `.py` 归入覆盖 openpi/cfg 单测的 filter。
- 每个新目录 `__init__.py`；RLinf 自写文件 Apache 头；vendor 文件 ruff per-file-ignores；`install-check` skill 过一遍 `requirements/embodied/models/sla.txt` 与 install.sh 追加。

## 6. SLA 配置默认值（对齐 SLA `train_libero_plus.py`）

```yaml
actor:
  model:
    openpi:
      sla:
        enabled: true                    # 总开关；false/缺省 = 原版 pi05
        align_target_model: "omnivggt"  # auto|vggt|omnivggt
        vggt_weight_path: /data/4T-1/zhangrui/Spatial-Forcing/SLA/checkpoints/omnivggt
        vggt_dim: 1024
        align_loss_coeff: 0.5
        vla_layers_align: 12            # gemma_2b depth=18；负数 = 18+i
        vla_adapt_layers_align: false
        vggt_layers_align: -1           # VGGT 24 层
        vggt_adapt_layers_align: false
        pooling_func: "bilinear"
        use_vggt_pe: true
        use_vlm_norm: true
        iSF_zscore: false
        ignore_img_padding_area: true
        align_feature_batch_size: 16     # VGGT 分块，防 OOM
```

## 7. 风险与对策

| 风险 | 对策 |
|---|---|
| wheel 是否支持 `output_hidden_states` 未知（本机无 venv 可查） | T3 第一步即验证；两分支实现均已规划，vendored 前向循环只引用子模块不复制权重 |
| HF hidden_states 语义（层输入）vs JAX（层输出）off-by-one | 单测固定 `block_out_i = hidden_states[i+1]` 映射；注释注明 |
| wheel preprocessing 无几何增强开关 | 覆写 `_preprocess_observation`，vendor 加 `sf_align` 开关；SFT 侧 in-tree 直接加参数 |
| align_targets 显存/内存（B×S×1024 bf16） | bf16 存储 + `align_feature_batch_size` 分块；micro_batch_size 级别约为 16×768×1024×2B ≈ 25MB，可接受 |
| FSDP dtype 均匀性（projector fp32 vs 骨干 bf16） | `align_projector` 入 `_no_split_names`；cosine 计算强制 fp32 |
| vendor 代码触发 ruff CPY001 | per-file-ignores，保留 Meta 原始 license 头 |
| 旧 checkpoint / 现有配置回归 | `sla` 缺省为 None，代码路径不变；strict=False 加载先例（subtask_classifier）；开关回归单测 |

## 8. 验证计划

1. 单测（T7）+ `pre-commit run --all-files`。
2. 烟雾训练：`cfg_rl_openpi_sla.yaml` 跑若干 step（本地 part_sorting 数据），观察 `train/actor/loss`、新增 `align_loss`（应从 ~1 起步单调下降）、`action_loss` 与关闭 SLA 的基线同量级。
3. 等价性检查：`sla.enabled: false` 时与 main 同 config 对跑 1 step，loss 逐位一致（同 seed）。
4. 有条件时：小规模 e2e（LIBERO-10 Task 0 RECAP 流程）成功率对比，曲线进 PR 描述。

## 9. 范围外（明确不做）

- 从 SLA_base（JAX Orbax 权重）热启动 pi05 主干——CFG Step 4 继续用 pi05_base_pytorch，projector 从零训练。
- SLA 的 `save_SF_feature` / `load_SF_offline` 离线特征存取（用户已选在线）。
- `use_camera_params`（OmniVGGT 相机参数分支）——留接口，默认 false 不实现路径也移植但无测试。
- 推理侧任何改动（SLA 不改推理）。
