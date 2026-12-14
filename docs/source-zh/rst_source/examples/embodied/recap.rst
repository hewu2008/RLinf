RECAP：基于离线优势估计的策略优化
==========================================

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/recap.png
   :align: center
   :width: 80%

   The RECAP offline pipeline.

使用 **RECAP（RL with Experience and Corrections via Advantage-conditioned Policies）** 在离线数据上优化策略。RECAP 不需要在线环境交互：先离线计算 return、训练 value model、估计 advantage，再通过 **Classifier-Free Guidance（CFG）训练** 优化策略，适合真实机器人等难以大规模在线采样的场景。

概览
----------------------------------------

离线提升 π₀.₅ 策略（无需新采样）：用价值模型为已有数据打分，再以无分类器引导（CFG）进行优化。

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 算法
      :text-align: center

      RECAP (CFG)

   .. grid-item-card:: 模型
      :text-align: center

      π₀.₅

   .. grid-item-card:: 环境 / 数据
      :text-align: center

      LeRobot 数据集

   .. grid-item-card:: 训练
      :text-align: center

      离线 · 4 阶段

| **你将完成：** 计算回报 → SFT 价值模型 → 计算优势 → CFG 训练策略 → 评测。
| **前置条件：** :doc:`安装 </rst_source/start/installation>` · SigLIP2 + Gemma3 + π₀.₅ 检查点 · LeRobot 格式数据集（见下文步骤）。

流程
----------------------------------------

RECAP 包含四个顺序执行的阶段：

.. code-block:: text

   ┌──────────────────────┐     ┌──────────────────────┐     ┌────────────────────────┐     ┌──────────────────────┐
   │  Step 1              │     │  Step 2              │     │  Step 3                │     │  Step 4              │
   │  Compute Returns     │────▶│  Value Model SFT     │────▶│  Compute Advantages    │────▶│  CFG Training        │
   └──────────────────────┘     └──────────────────────┘     └────────────────────────┘     └──────────────────────┘

**核心思路**

1. **Compute Returns**：对数据集中的每条轨迹，按 :math:`G_t = r_t + \gamma \cdot G_{t+1}` 逆序计算折扣回报，生成 sidecar 文件而不修改原始数据。

2. **Value Model SFT**：训练一个价值模型（基于 VLM backbone + Value Head），使其从观察（图像 + 语言指令）预测归一化回报。

3. **Compute Advantages**：利用训练好的价值模型，按 :math:`A_t = \text{normalize}(r_{t:t+N}) + \gamma^N \cdot V(o_{t+N}) - V(o_t)` 计算每个时间步的优势，并根据分位数阈值将样本标记为正/负。

4. **CFG Training**：使用优势标签训练策略模型——正样本（高优势）作为条件输入，负样本（低优势）作为无条件输入，实现 classifier-free guidance 策略优化。

RECAP 工作原理
----------------------------------------

**RECAP 核心组件**

1. **回报计算（Return Computation）**

   - 对 SFT 数据集（全部成功轨迹）：每步奖励 :math:`r_t = -1`，终止步 :math:`r_T = 0`
   - 对 rollout 数据集（含失败轨迹）：失败轨迹终止步 :math:`r_T = r_{\text{fail}}`\ （如 :math:`-300`\ ）
   - 折扣因子 :math:`\gamma` 默认为 :math:`1.0`\ （无折扣）

2. **价值模型（Value Model）**

   - 基于 SigLIP2 视觉编码器 + Gemma3 语言模型 + 可学习 Critic Expert
   - 采用分布式价值预测（Categorical Value Distribution），默认 201 个 bin
   - 输出范围 :math:`[-1, 0]`\ （归一化后的回报空间）

3. **优势估计（Advantage Estimation）**

   - N 步前瞻优势：:math:`A_t = \text{normalize}(r_{t:t+N}) + \gamma^N \cdot V(o_{t+N}) - V(o_t)`
   - 分位数阈值：top :math:`X\%` 的样本标记为正样本（默认 :math:`X = 30`）
   - 支持多 GPU 分布式推理

4. **Classifier-Free Guidance（CFG）训练**

   - 基于 OpenPI (pi0.5) 策略模型
   - ``positive_only_conditional`` 模式：仅正样本作为条件输入，负样本一律无条件
   - 正样本以 ``unconditional_prob`` 概率随机转为无条件（默认 :math:`0.1`），实现 dropout 正则化
   - 推理时通过 ``cfgrl_guidance_scale`` 控制引导强度

安装
----------------------------------------

1. 克隆 RLinf 仓库
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: bash

   # 为提高国内下载速度，可以使用：
   # git clone https://gh-proxy.com/github.com/RLinf/RLinf.git
   git clone https://github.com/RLinf/RLinf.git
   cd RLinf

2. 安装依赖
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**方式一：Docker 镜像**

.. code:: bash

   docker run -it --rm --gpus all \
      --shm-size 20g \
      --network host \
      --name rlinf \
      -v .:/workspace/RLinf \
      rlinf/rlinf:agentic-rlinf0.4-maniskill_libero
      # 为提高国内下载速度，可以使用：
      # infinigence-ai-registry.cn-beijing.cr.aliyuncs.com/rlinf/rlinf:agentic-rlinf0.4-maniskill_libero

进入容器后，切换到 OpenPI 虚拟环境：

.. code:: bash

   source switch_env openpi

**方式二：自建环境**

.. code:: bash

   # 为提高国内依赖安装速度，可以添加`--use-mirror`到下面的install.sh命令

   bash requirements/install.sh embodied --model openpi --env maniskill_libero
   source .venv/bin/activate


下载模型
----------------------------------------

RECAP 流程需要以下预训练模型：

- **SigLIP2-so400m**：视觉编码器，用于 Step 2 价值模型训练
- **Gemma3-270M**：语言模型，用于 Step 2 价值模型训练
- **pi0.5 base (PyTorch)**：策略模型，用于 Step 4 CFG 训练。请参考 `openpi <https://github.com/Physical-Intelligence/openpi>`_ 获取模型权重并转换为 PyTorch 格式

**Step 2 所需模型下载**

.. code:: bash

   # 下载模型（选择任一方法）
   # 方法 1: 使用 git clone
   git lfs install
   git clone https://huggingface.co/google/siglip2-so400m-patch14-224
   git clone https://huggingface.co/google/gemma-3-270m

   # 方法 2: 使用 huggingface-hub
   # 为提升国内下载速度，可以设置：
   # export HF_ENDPOINT=https://hf-mirror.com
   pip install huggingface-hub
   hf download google/siglip2-so400m-patch14-224 --local-dir siglip2-so400m-patch14-224
   hf download google/gemma-3-270m --local-dir gemma-3-270m

下载完成后，请在配置文件中正确指定模型路径：

.. code:: yaml

   # Step 2 价值模型配置
   actor:
     model:
       siglip_path: /path/to/siglip2-so400m-patch14-224
       gemma3_path: /path/to/gemma-3-270m
       tokenizer_path: /path/to/gemma-3-270m

   # Step 4 策略模型配置
   actor:
     model:
       model_path: /path/to/pi05_base_pytorch


数据准备
----------------------------------------

RECAP 流程使用 LeRobot 格式的数据集。数据集分为两类：

- **SFT 数据集**：来自人类演示或已训练策略的成功轨迹
- **Rollout 数据集**：在线交互采集的轨迹，包含成功和失败

数据集配置示例：

.. code:: yaml

   data:
     train_data_paths:
       - dataset_path: /path/to/sft_dataset
         type: sft                # 全部成功轨迹
         weight: 1.0
       - dataset_path: /path/to/rollout_dataset
         type: rollout            # 含失败轨迹
         weight: 1.0

.. note::

   ``train_data_paths`` 是一个列表。如果需要混合多个数据集，可以继续新增 item；如果只想使用单个数据集训练，也可以只保留一个 item。
   所有 step 中的 ``train_data_paths`` 应保持一致，确保回报、价值和优势的计算基于同一批数据。

Pipeline Tag 机制
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

RECAP 通过 **tag** 实现各步骤之间的数据传递和版本管理：

- **returns_tag**：Step 1 生成，Step 2 和 Step 3 读取。请确保 Step 1 的 ``data.tag``、Step 2 的 ``data.tag`` 和 Step 3 的 ``advantage.returns_tag`` 保持一致。
- **advantage_tag**：Step 3 生成，Step 4 读取。请确保 Step 3 的 ``advantage.tag`` 和 Step 4 的 ``data.advantage_tag`` 保持一致。

.. list-table:: **Tag 在各步骤中的流转**
   :header-rows: 1

   * - Step
     - 配置字段
     - 说明
   * - 1
     - ``data.tag``
     - 写入 ``meta/returns_{tag}.parquet``
   * - 2
     - ``data.tag``
     - 读取 ``meta/returns_{tag}.parquet``
   * - 3
     - ``advantage.returns_tag``
     - 读取 ``meta/returns_{tag}.parquet``
   * - 3
     - ``advantage.tag``
     - 写入 ``meta/advantages_{tag}.parquet``
   * - 4
     - ``data.advantage_tag``
     - 读取 ``meta/advantages_{tag}.parquet``


Step 1：计算回报（Compute Returns）
----------------------------------------

本步骤对数据集中每条轨迹逆序计算折扣累积回报，结果以 sidecar 文件形式保存，不修改原始数据。

**配置文件**

配置文件位于 ``examples/offline_rl/config/recap_compute_returns.yaml``：

.. code:: yaml

   data:
     train_data_paths:
       - dataset_path: /path/to/sft_dataset
         type: sft
       - dataset_path: /path/to/rollout_dataset
         type: rollout

     gamma: 1.0              # 折扣因子
     failure_reward: -300.0   # 失败轨迹终止奖励
     tag: "fail300"           # 输出文件标签
     num_workers: 128         # 并行处理线程数

**关键参数**

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - 参数
     - 默认值
     - 说明
   * - ``data.gamma``
     - ``1.0``
     - 折扣因子。:math:`1.0` 表示无折扣，即简单累加未来奖励
   * - ``data.failure_reward``
     - ``-300.0``
     - 失败轨迹终止步的惩罚值。值越大（绝对值），成功/失败的回报区分度越高
   * - ``data.tag``
     - ``null``
     - 输出文件标签，生成 ``meta/returns_{tag}.parquet``
   * - ``data.num_workers``
     - ``128``
     - 并行处理 parquet 文件的线程数

**启动命令**

.. code:: bash

   bash examples/offline_rl/advantage_labeling/recap/process/run_compute_returns.sh recap_compute_returns

**输出文件**

- ``meta/returns_{tag}.parquet``：每行包含 ``episode_index``、``frame_index``、``return``、``reward``、``prompt``
- ``meta/stats.json``：更新回报统计信息（均值、标准差、最小值、最大值）

**验证方法**

.. code:: bash

   python3 -c "
   import json
   stats = json.load(open('/path/to/dataset/meta/stats.json'))
   assert 'return' in stats
   print('return stats:', stats['return'])
   "


Step 2：训练价值模型（Value Model SFT）
-------------------------------------------

使用 Step 1 计算的回报作为监督信号，训练价值模型学习从观察（图像 + 语言指令）预测归一化回报。

**模型架构**

价值模型由三部分组成：

- **视觉编码器**：SigLIP2-so400m（1152 维）—— 处理 RGB 图像输入
- **语言模型**：Gemma3-270M（640 维）—— 处理语言指令
- **Critic Expert**：可学习专家头，将多模态表征映射到价值预测

输出为分类分布（Categorical Value Distribution），覆盖 :math:`[-1, 0]` 区间的 201 个 bin。

**配置文件**

配置文件位于 ``examples/offline_rl/config/recap_value_model_sft.yaml``，核心字段如下：

.. code:: yaml

   data:
     train_data_paths:
       - dataset_path: /path/to/sft_dataset
         type: sft
         weight: 1.0
         robot_type: "libero"
         model_type: "pi05"
     tag: "fail300"                     # 对应 Step 1 的 tag
     action_horizon: 10
     normalize_to_minus_one_zero: true  # 归一化到 [-1, 0]

     eval_data_paths:                   # 可选，推荐配置
       - dataset_path: /path/to/eval_dataset
         max_samples: 10000
         robot_type: "libero"
         model_type: "pi05"

   actor:
     micro_batch_size: 32
     global_batch_size: 256
     model:
       freeze_vlm: false         # 是否冻结 VLM backbone
       value_dropout: 0.0        # Value Head dropout
     optim:
       lr: 5.0e-5               # VLM backbone 学习率
       value_lr: 1.0e-4          # Value Head 学习率
       weight_decay: 1.0e-10
       lr_warmup_steps: 500

   runner:
     max_epochs: 30000
     save_interval: 3000         # checkpoint 保存间隔

**关键参数**

.. list-table::
   :header-rows: 1
   :widths: 35 15 50

   * - 参数
     - 默认值
     - 说明
   * - ``data.tag``
     - ``null``
     - 与 Step 1 相同的 tag，用于读取对应的 ``returns_{tag}.parquet``
   * - ``data.normalize_to_minus_one_zero``
     - ``true``
     - 归一化模式。``true``：映射到 :math:`[-1, 0]`；``false``：映射到 :math:`[0, 1]`
   * - ``actor.model.freeze_vlm``
     - ``false``
     - 冻结视觉编码器。设为 ``true`` 时需同时设置 ``actor.fsdp_config.use_orig_params: True``
   * - ``actor.model.value_dropout``
     - ``0.0``
     - Value Head 前的 dropout 率
   * - ``actor.optim.lr``
     - ``5.0e-5``
     - VLM backbone 学习率
   * - ``actor.optim.value_lr``
     - ``1.0e-4``
     - Value Head 学习率

**启动命令**

训练脚本会自动初始化 Ray 集群：

.. code:: bash

   bash examples/offline_rl/advantage_labeling/recap/run_value_sft.sh recap_value_model_sft

**输出**

- 模型 checkpoint 保存在 ``logs/value_sft/{config_name}-{timestamp}/value_sft/checkpoints/``
- TensorBoard 日志

**关键监控指标**

- ``train/actor/loss``：价值模型的总训练损失
- ``train/actor/grad_norm``：梯度范数
- ``eval/spearman_correlation``：Spearman 相关系数，衡量预测值与真实回报的排序一致性

.. note::

   训练完成后，需要记录 checkpoint 路径用于 Step 3。Checkpoint 位于：

   .. code-block:: text

      logs/value_sft/{config_name}-{timestamp}/value_sft/checkpoints/global_step_{N}/actor/model_state_dict


Step 3：计算优势（Compute Advantages）
-------------------------------------------

使用 Step 2 训练好的价值模型，对数据集中每个时间步计算优势值，并根据分位数阈值将样本标记为正/负。

**优势计算公式**

.. math::

   A_t = \text{normalize}\left(\sum_{k=0}^{N-1} \gamma^k r_{t+k}\right) + \gamma^N \cdot V(o_{t+N}) - V(o_t)

其中 :math:`N` 为前瞻步数（``advantage_lookahead_step``），:math:`\gamma` 为折扣因子。

**配置文件**

配置文件位于 ``examples/offline_rl/config/recap_compute_advantages.yaml``：

.. code:: yaml

   advantage:
     value_checkpoint: /path/to/value_checkpoint
     positive_quantile: 0.3      # top 30% 标记为正样本
     tag: "fail300_N10_ckpt18000_q30"
     returns_tag: "fail300"       # 对应 Step 1 的 tag
     batch_size: 1024

   data:
     train_data_paths:
       - dataset_path: /path/to/sft_dataset
         robot_type: "libero"
         type: "sft"
         weight: 1.0
     advantage_lookahead_step: 10   # N 步前瞻
     gamma: 1.0

**关键参数**

.. list-table::
   :header-rows: 1
   :widths: 35 15 50

   * - 参数
     - 默认值
     - 说明
   * - ``advantage.value_checkpoint``
     - 必填
     - Step 2 训练好的价值模型 checkpoint 路径
   * - ``advantage.positive_quantile``
     - ``0.3``
     - 正样本比例。:math:`0.3` 表示优势值 top 30% 的样本标记为正
   * - ``data.advantage_lookahead_step``
     - ``10``
     - 前瞻步数 :math:`N`，即考虑未来多少步的奖励
   * - ``advantage.returns_tag``
     - ``null``
     - 读取 Step 1 生成的回报文件标签
   * - ``advantage.tag``
     - ``null``
     - 输出优势文件标签，生成 ``meta/advantages_{tag}.parquet``

**启动命令**

支持多 GPU 分布式推理：

.. code:: bash

   bash examples/offline_rl/advantage_labeling/recap/process/run_compute_advantages.sh recap_compute_advantages

**输出文件**

- ``meta/advantages_{tag}.parquet``：包含 ``advantage``\ （布尔）、``advantage_continuous``\ （浮点）等列
- 更新 ``mixture_config.yaml``：记录全局阈值和归一化统计

**验证方法**

.. code:: bash

   python3 -c "
   import pandas as pd
   df = pd.read_parquet('/path/to/dataset/meta/advantages_fail300_N10_ckpt18000_q30.parquet')
   print(f'samples={len(df)}, columns={list(df.columns)}')
   print(df[['advantage_continuous']].describe())
   "


Step 4：CFG Training
----------------------------------------

使用 Step 3 计算的优势标签，对 OpenPI 策略模型进行 classifier-free guidance 训练。

**训练机制**

- **正样本**\ （``advantage=True``\ ）：作为条件输入传入模型
- **负样本**\ （``advantage=False``\ ）：作为无条件输入传入模型
- 当 ``positive_only_conditional`` 开启时，正样本以 ``unconditional_prob`` 概率随机 dropout 为无条件，实现正则化
- 推理时通过引导尺度 ``cfgrl_guidance_scale`` 放大正负样本之间的差异，引导模型生成高优势动作

**配置文件**

配置文件位于 ``examples/offline_rl/config/cfg_rl_openpi.yaml``：

.. code:: yaml

   data:
     advantage_tag: "fail300_N10_ckpt18000_q30"   # 对应 Step 3 的 advantage.tag
     balance_dataset_weights: true
     train_data_paths:
       - dataset_path: /path/to/sft_dataset
         type: sft
         weight: 1.0
       - dataset_path: /path/to/rollout_dataset
         type: rollout
         weight: 1.0

   actor:
     micro_batch_size: 32
     global_batch_size: 512
     model:
       model_path: /path/to/pi05_base_pytorch
       openpi:
         config_name: "pi05_libero"
         positive_only_conditional: true
         unconditional_prob: 0.1
         cfgrl_guidance_scale: 1.0
     optim:
       lr: 1.0e-5
       lr_scheduler: cosine
       lr_warmup_steps: 5000
       total_training_steps: 30000

**关键参数**

.. list-table::
   :header-rows: 1
   :widths: 40 15 45

   * - 参数
     - 默认值
     - 说明
   * - ``data.advantage_tag``
     - ``null``
     - 对应 Step 3 的 ``advantage.tag``，用于读取优势标签
   * - ``actor.model.openpi.positive_only_conditional``
     - ``true``
     - 仅正样本做条件输入。``false`` 时正负样本均做条件输入
   * - ``actor.model.openpi.unconditional_prob``
     - ``0.1``
     - 样本 dropout 为无条件的概率。``positive_only_conditional`` 开启时仅作用于正样本，否则作用于所有样本
   * - ``actor.model.openpi.cfgrl_guidance_scale``
     - ``1.0``
     - 推理时的引导尺度。越大越偏向高优势动作
   * - ``actor.model.openpi.config_name``
     - ``pi05_libero``
     - 数据变换配置。LIBERO 用 ``pi05_libero``，Franka 用 ``pi05_maniskill_sim_real_co_training``
   * - ``data.balance_dataset_weights``
     - ``true``
     - 按数据集大小平衡采样权重

**启动命令**

.. code:: bash

   bash examples/offline_rl/policy_optimization/cfg_rl/run_cfg_rl.sh cfg_rl_openpi

**关键监控指标**

- ``train/actor/loss``：策略训练损失
- ``train/actor/grad_norm``：梯度范数

SLA 空间对齐训练（可选）
----------------------------------------

Step 4 可以在 flow-matching 损失之上可选地叠加 Spatial Forcing 论文中的 SLA 空间对齐损失。
策略在训练时还要把自己的图像 token 特征对齐到一个冻结的 VGGT/OmniVGGT 特征提取器上，从而增强
空间 grounding，而推理路径完全不变。

总损失变为 ``flow_loss + align_loss_coeff * align_loss``（若开启 subtask，再叠加对应损失）。
对齐损失取 expert-0 第 ``vla_layers_align`` 层的前缀图像 token，与冻结目标模型第 ``vggt_layers_align``
层特征（经 bilinear 重采样到 VLA token 网格）做 masked cosine 对齐。它只是训练期正则，CFG guidance
采样、subtask 头与 RTC 均不受影响。

**开启方式**：在 ``actor.model.openpi`` 下增加 ``sla`` 块（或直接使用随仓库提供的
``examples/offline_rl/config/cfg_rl_openpi_sla.yaml``）：

.. code:: yaml

   actor:
     model:
       openpi:
         sla:
           enabled: true
           align_target_model: "omnivggt"   # auto|vggt|omnivggt
           vggt_weight_path: /path/to/omnivggt   # 目录内含 OmniVGGT.safetensors
           vggt_dim: 1024
           align_loss_coeff: 0.5
           vla_layers_align: 12             # gemma_2b 共 18 层；负数从末尾计
           vla_adapt_layers_align: false
           vggt_layers_align: -1            # OmniVGGT 共 24 层
           vggt_adapt_layers_align: false
           pooling_func: "bilinear"
           use_vggt_pe: true
           use_vlm_norm: true
           iSF_zscore: false
           ignore_img_padding_area: true
           align_feature_batch_size: 16

``enabled: false`` 或删除该块时，训练路径与原版 pi0.5 完全一致：不构建 projector、不捕获 hidden、
worker 也不运行提取器。开启对齐时，VLA 输入图像跳过随机裁剪与旋转增强（颜色抖动保留），使空间
布局与冻结目标一致。

冻结权重不随 RLinf 提供。请下载 OmniVGGT checkpoint（或 VGGT ``model.pt``），并把
``vggt_weight_path`` 指向该目录。冻结模型始终以 eval 模式在本 rank 训练卡上 ``no_grad`` 运行；
``align_feature_batch_size`` 对其分块以限制显存占用。

训练日志会在现有 ``loss`` 之外新增 ``align_loss``（通常从约 1 起步并下降）与 ``action_loss``。

.. note::

   数值语义以 SLA 的 JAX 参考实现为准。SLA 自带的 PyTorch 移植版有三处差异，本实现**不**跟随：
   它保留几何增强并给提取器喂未增强副本；adapt-layers 用 embedding + softmax 混合；
   hidden 索引采用 ``output_hidden_states``（层输入）而非 Block 残差输出。

可视化优势分布
----------------------------------------

Step 3 完成后，可以使用 ``examples/offline_rl/advantage_labeling/recap/process/visualize_advantage_dataset.py`` 对优势分布进行可视化分析，
包括优势直方图、价值预测分布、逐 episode 正样本率等统计图，以及带优势标注的 episode 回放视频。

**基本用法**

生成分布图和 episode 视频：

.. code:: bash

   python examples/offline_rl/advantage_labeling/recap/process/visualize_advantage_dataset.py \
       --dataset /path/to/your/dataset \
       --output outputs/advantage_viz \
       --tag "fail300_N10_ckpt18000_q30" \
       --num-episodes 10

仅生成分布图（不生成视频）：

.. code:: bash

   python examples/offline_rl/advantage_labeling/recap/process/visualize_advantage_dataset.py \
       --dataset /path/to/your/dataset \
       --output outputs/advantage_viz \
       --tag "fail300_N10_ckpt18000_q30" \
       --no-video

指定 episode 可视化：

.. code:: bash

   python examples/offline_rl/advantage_labeling/recap/process/visualize_advantage_dataset.py \
       --dataset /path/to/your/dataset \
       --output outputs/advantage_viz \
       --tag "fail300_N10_ckpt18000_q30" \
       --episodes 0 5 10 20

**关键参数**

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - 参数
     - 默认值
     - 说明
   * - ``--dataset``
     - 必填
     - LeRobot 数据集路径
   * - ``--output``
     - ``outputs/advantage_viz``
     - 输出目录
   * - ``--tag``
     - ``null``
     - 优势文件标签，读取 ``meta/advantages_{tag}.parquet``
   * - ``--num-episodes``
     - ``10``
     - 可视化的 episode 数量（``0`` 表示全部）
   * - ``--episodes``
     - ``null``
     - 指定要可视化的 episode 索引列表
   * - ``--no-video``
     - ``false``
     - 跳过视频生成，仅输出静态图
   * - ``--threshold``
     - 自动检测
     - 优势阈值。未设置时自动从 ``mixture_config.yaml`` 或数据中推断

**输出内容**

- ``advantage_distribution.png``：6 子图的综合统计面板（优势直方图、价值分布、散点图、逐 episode 正样本率、逐 episode 优势均值、统计摘要）
- ``episode_{N}_summary.png``：每个 episode 的关键帧 + 价值/优势时序图（高于阈值的帧用绿色边框标注）
- ``episode_{N}.mp4``：带优势标注的逐帧回放视频

Subtask 预测训练（可选）
----------------------------------------

在长时任务（如多零件抓取与放置）中，"当前应使用哪只手、抓取哪个物体、放入哪个 bin"
通常由语言描述决定。pi0.5 的 subtask 阶段让 VLM 先预测当前子任务文本，动作专家再以该文本为条件，
可以把这类信息从"靠视觉推断"变成"显式条件"。本实现训练 token 级子任务交叉熵，并可选地在同一批
帧上额外训练一个分类头。

**数据要求**

- 数据集目录下存在 ``meta/subtasks.jsonl``，每行一个 ``{"subtask_index", "subtask"}`` 记录；
- 逐帧 parquet 中存在 ``subtask_index`` 列，``-1`` 表示该帧无标注（其子任务损失为 0）。

**训练机制**

- prompt 布局为 ``Task: <task>, State: <state>;\nSubtask: <subtask>;\nAction: ``；
- 只有子任务 token（含 EOS）计入交叉熵，其余 prefix token 仅参与注意力；
- 子任务 token 采用因果注意力，prefix 保持双向注意力；
- CFG 的 advantage 段位于 ``Subtask:`` 之后、``Action:`` 之前，子任务 token 看不到 advantage：
  子任务由任务与状态决定，动作再由子任务与 advantage 共同决定；
- 子任务标签只作为条件输入，与 advantage 的正负路由相互独立。

**配置**

.. code:: yaml

   actor:
     model:
       openpi:
         train_subtask_prediction: true
         subtask_loss_weight: 1.0     # 子任务交叉熵相对动作损失的权重
         max_subtask_len: 20          # 监督/生成子任务的最大 token 数
         subtask_classification: true # 在同一批帧上训练分类头
         num_subtask_classes: 13      # meta/subtasks.jsonl 的行数
         subtask_class_loss_weight: 0.1

开启后，训练日志会额外输出 ``subtask_loss``；CFG 训练还会输出 ``subtask_token_accuracy``。
若数据集缺少 ``subtasks.jsonl``，所有帧会回退到普通 pi0.5 prompt，子任务损失恒为 0。

**分类头**

自回归生成子任务需要每个 token 一次前向。``subtask_classification`` 额外训练一个
``LayerNorm -> Linear -> GELU -> Linear`` 读出头，读取 ``Subtask: `` 之后的 cue token 的 prefix
隐状态（训练布局与推理布局下，它都是第一个生成 token 读的那个位置），直接预测类别 id。其交叉熵
以 ``subtask_class_loss_weight`` 加到动作损失上，``-1`` 帧与 token 级损失一样被忽略；token 级损失
同时继续训练，所以一次训练可同时支持两种推理方式。

类别 id 就是 ``meta/subtasks.jsonl`` 的 ``subtask_index``，因此它必须是
``0..num_subtask_classes-1``；不一致时训练直接报错，而不是静默错标。分类头是策略的一部分：与骨干
共用同一个 actor 优化器和学习率，没有单独的优化器参数组。CFG-RL 示例已默认开启
（``examples/offline_rl/config/cfg_rl_openpi.yaml``）。训练日志新增 ``subtask_class_loss`` 与
``subtask_class_accuracy``。

如果需要给已有动作 checkpoint 新增并从零训练分类头，可设置 ``subtask_head_only: true``。
模型会先加载 checkpoint 和 LoRA 结构，再冻结除 6 个 ``subtask_classifier.*`` 张量外的全部参数；
返回的损失只包含分类交叉熵，因此动作损失和 token 级子任务损失不会更新任何参数。如果原
checkpoint 中没有分类头，新分类头会随机初始化。示例配置见
``examples/offline_rl/config/cfg_rl_openpi_classifier_only.yaml``。

.. note::

   开启子任务后 prompt 布局发生变化（新增 ``Subtask: ...`` 段），位置编码整体平移，
   已有 SFT checkpoint 不能无缝续训，应从 base 权重重新训练。

**推理**

推理由 ``subtask_mode`` 选择子任务阶段：

- ``classifier``：一次 prefix 前向加分类头，再用预测出的类别文本作为动作分支的条件，不再逐 token 解码；
- ``generate``：从 ``Task/State/\nSubtask: `` 前缀自回归生成子任务文本，再按训练布局重新编码；
- ``off``：不启用子任务阶段，直接用普通 prompt 采样；``auto`` 或不填时优先使用分类头，没有分类头时
  回退到生成。

两种方式得到的文本都交给原有的去噪采样，RTC 与 CFG 引导保持不变。服务端配置：

.. code:: yaml

   openpi:
     subtask_mode: classifier
     subtask_classification: true
     num_subtask_classes: 13
     subtask_classes_path: <dataset>/meta/subtasks.jsonl   # 类别 id -> 文本
     sample_subtask_prediction: true
     subtask_temperature: 0.0       # 0 为贪心解码
     max_subtask_len: 20

分类头需要类别表才能把预测的 id 换回 prompt 文本：``subtask_classes_path`` 可指向 jsonl 文件、
其所在目录或数据集根目录，也可以直接在 ``subtask_classes`` 里按顺序列举文本。头的权重就是普通的
``subtask_classifier.*`` 张量，会随 checkpoint 一起经过 LoRA 合并进入部署目录。

子任务生成依赖当前观测，每个推理请求都会重新生成。生成循环本身不能整体进入 CUDA Graph，
但每个解码步可以单独捕获（``subtask_decode_graph``）：单步从约 15 ms 降到 6 ms，20 步生成
（含图像前缀）约 155 ms。动作分支复用生成阶段的前缀 KV cache，只续接子任务文本与 Action
段，动作请求约 135 ms，因此端到端约 291 ms（20 步上界）；典型 12 步约 230 ms。前缀复用
把一次较长前缀的 attention 拆成两段，与完整重算存在约 1.8e-2 的 bf16 动作差异；需要逐位
一致时不要开启前缀复用。

从 ZERITH 权重热启动
----------------------------------------

ZERITH 训练保存的是 Orbax JAX 参数。``scripts/run_convert_zerith_jax_to_cfg.sh`` 把一个 step
目录转成本训练可加载的 checkpoint（入口是
``python -m rlinf.utils.ckpt_convertor.convert_pi05_jax_to_cfg``）：把 JAX 的 Gemma LoRA
适配器合并回基础权重（RLinf 会在稠密权重上重新注入自己的适配器）、带上 ``subtask_classifier``
分类头，并把 ``norm_stats.json`` 放到配置解析的 asset id 目录下。

.. code:: bash

   bash scripts/run_convert_zerith_jax_to_cfg.sh <jax-step-dir> <out-dir> zerith

然后把训练配置指向它：

.. code:: yaml

   actor:
     model:
       model_path: <out-dir>
       is_lora: true                    # 在合并后的基础权重上重新训适配器
       openpi_data:
         norm_stats_path: <out-dir>/zerith/norm_stats.json
       openpi:
         subtask_classification: true
         num_subtask_classes: 13

``params/`` 缺失、头的宽度或类别数与配置不一致、输出目录已存在（用 ``--overwrite`` 覆盖）时，
转换器会直接报错而不是写出一个不完整的 checkpoint。动作专家的 ``lm_head`` 既不在 JAX 权重中、
也不被策略使用，因此写成全 0。

运行
----------------------------------------

按照上面的 RECAP 阶段依次计算 return、训练价值模型、计算 advantage，并训练 CFG policy。

可视化与结果
----------------------------------------

指标含义见 :doc:`训练指标 <../../reference/metrics>`。


**TensorBoard 日志**

.. code:: bash

   tensorboard --logdir ./logs --port 6006

RECAP 流程会在 ``logs/`` 目录下生成两个子目录：

- ``logs/value_sft/``：价值模型训练日志（Step 2）
- ``logs/cfg_sft/``：CFG 策略训练日志（Step 4）

**训练日志工具集成**

.. code:: yaml

   runner:
     logger:
       log_path: "../results"
       project_name: rlinf
       experiment_name: "recap_experiment"
       logger_backends: ["tensorboard"]   # 也支持 wandb, swanlab

数据集
----------------------------------------

我们在 `LIBERO-10 <https://github.com/Lifelong-Robot-Learning/LIBERO>`_ 基准（Task 0）上提供了可复现的实验，演示完整的 RECAP 流程。

- **SFT 数据**：LIBERO-10 的专家演示数据（成功轨迹）
- **Rollout 数据**：few-shot π\ :sub:`0.5` 策略在 Task 0 上采集的 4,096 条轨迹，包含成功和失败的 episode
- **Eval 数据**：同样由 few-shot π\ :sub:`0.5` 策略采集的验证集，用于 Step 2 监控价值模型是否过拟合

.. note::

   本页有意使用初始成功率适中的 few-shot π\ :sub:`0.5` 策略，以便在紧凑的
   Task 0 示例中观察 RECAP 的离线提升。下方 baseline 仅对应该可复现实验设置，
   不代表 π\ :sub:`0.5` SFT 在完整 LIBERO benchmark 上的通用表现。

数据集可从 `此处 <https://huggingface.co/datasets/RLinf/RECAP-Libero10-Task0-48succ-Data/tree/main>`_ 下载。



RECAP 实验结果
----------------------------------------

在 LIBERO-10 Task 0 上执行一轮 RECAP 迭代后，成功率从 **48.8%**\ （本页设置下的 few-shot SFT baseline）提升至 **66.5%**\ （RECAP），绝对提升 **17.7%**。

.. raw:: html

   <div style="display: flex; justify-content: center; margin: 20px 0;">
     <div style="flex: 0.5; text-align: center;">
       <img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/recap_libero10_task0.png" style="width: 100%;"/>
       <p><em>LIBERO-10 Task 0 上的 RECAP 实验结果</em></p>
     </div>
   </div>

高级用法
----------------------------------------

优势阈值重标
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

如果需要修改分位数阈值（如从 30% 调整为 20%），无需重新运行完整的 Step 3。
可以使用 ``relabel_advantages.py`` 仅重标阈值：

.. code:: bash

   cd examples/offline_rl/advantage_labeling/recap/process
   python relabel_advantages.py \
       --dataset_paths /path/to/sft_dataset /path/to/rollout_dataset \
       --source_tag "fail300_N10_ckpt18000_q30" \
       --new_tag "fail300_N10_ckpt18000_q20" \
       --positive_quantile 0.2

也可以使用 ``--dataset_root`` 指定包含多个数据集的根目录，配合 ``--advantage_lookahead_step`` 重算优势：

.. code:: bash

   python relabel_advantages.py \
       --dataset_root /path/to/dataset_root \
       --advantage_lookahead_step 20 \
       --positive_quantile 0.3

该脚本会读取已有的连续优势值（``advantage_continuous``），仅更新阈值和布尔标签，避免重复的 GPU 推理。

迭代优化
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

RECAP 支持迭代优化：使用 Step 4 训练的策略模型采集新数据，然后从 Step 1 重新开始。
每一轮可以使用不同的 tag 来区分不同迭代的结果：

.. code-block:: text

   Iter 1: tag="fail300"          → 训练 Value Model → tag="fail300_N10_ckpt18000_q30"     → CFG Training
   Iter 2: tag="fail300_iter2"    → 训练 Value Model → tag="fail300_iter2_N10_ckpt6000_q20" → CFG Training

文件结构
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: text

   examples/offline_rl/
   ├── config/                                  # 共享生产配置
   │   ├── recap_compute_returns.yaml           # Step 1
   │   ├── recap_value_model_sft.yaml           # Step 2
   │   ├── recap_compute_advantages.yaml        # Step 3
   │   ├── cfg_rl_openpi.yaml                   # Step 4
   │   └── model/
   │       └── recap_value_model.yaml           # 价值模型架构默认配置
   ├── advantage_labeling/
   │   └── recap/
   │       ├── train_value.py                    # Step 2: 训练价值模型
   │       ├── run_value_sft.sh                  # Step 2 启动脚本
   │       └── process/
   │           ├── compute_returns.py            # Step 1：回报逻辑 + Hydra 入口
   │           ├── compute_advantages.py         # Step 3：优势逻辑 + Hydra 入口
   │           ├── relabel_advantages.py         # 阈值重标（CPU）
   │           ├── visualize_advantage_dataset.py    # 优势可视化
   │           ├── run_compute_returns.sh        # Step 1 启动脚本
   │           └── run_compute_advantages.sh     # Step 3 启动脚本
   └── policy_optimization/
       └── cfg_rl/
           ├── train_cfg.py                      # Step 4: CFG 策略训练
           └── run_cfg_rl.sh                     # Step 4 启动脚本

   rlinf/
   ├── models/embodiment/value_model/recap/     # 价值评论器、配置、checkpoint 工具
   ├── data/datasets/recap/                     # value_dataset.py、cfg_model.py 等
   └── algorithms/offline/process/              # 共享、模型无关（RECAP + STEAM）
       ├── advantage.py                          # 分位数阈值 + 布尔标签
       ├── distributed.py                        # 分片推理辅助
       └── mixture_config.py                     # meta/mixture_config.yaml tag I/O
