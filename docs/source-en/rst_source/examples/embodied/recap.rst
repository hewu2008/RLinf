RECAP: Offline Advantage-Based Policy Optimization
=====================================================

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/recap.png
   :align: center
   :width: 80%

   The RECAP offline pipeline.

Run the **RECAP (RL with Experience and Corrections via Advantage-conditioned Policies)** pipeline in RLinf.
RECAP is an offline policy optimization method that requires no online environment interaction. It computes returns from existing datasets,
trains a value model, estimates advantages, and finally uses **Classifier-Free Guidance (CFG) training** to optimize the policy.

This pipeline is especially suited for real-robot scenarios where large-scale online sampling is impractical.

Overview
--------

Improve a π₀.₅ policy offline (no new rollouts) by scoring existing data with a value model and steering with classifier-free guidance.

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Algorithm
      :text-align: center

      RECAP (CFG)

   .. grid-item-card:: Models
      :text-align: center

      π₀.₅

   .. grid-item-card:: Environments / Data
      :text-align: center

      LeRobot datasets

   .. grid-item-card:: Training
      :text-align: center

      Offline · 4 stages

| **You'll do:** compute returns → SFT a value model → compute advantages → CFG-train the policy → evaluate.
| **Prerequisites:** :doc:`Installation </rst_source/start/installation>` · SigLIP2 + Gemma3 + π₀.₅ checkpoints · LeRobot-format datasets (steps below).

Pipeline
--------

RECAP consists of four sequential stages:

.. code-block:: text

   ┌──────────────────────┐     ┌──────────────────────┐     ┌────────────────────────┐     ┌──────────────────────┐
   │  Step 1              │     │  Step 2              │     │  Step 3                │     │  Step 4              │
   │  Compute Returns     │────▶│  Value Model SFT     │────▶│  Compute Advantages    │────▶│  CFG Training        │
   │                      │     │                      │     │                        │     │                      │
   │  Compute discounted  │     │  Train a value model │     │  Compute per-timestep  │     │  Train the policy    │
   │  returns for each    │     │  to predict returns  │     │  advantages using the  │     │  with classifier-    │
   │  trajectory          │     │  from observations   │     │  trained value model   │     │  free guidance       │
   └──────────────────────┘     └──────────────────────┘     └────────────────────────┘     └──────────────────────┘

**Core Idea**

1. **Compute Returns**: For each trajectory, compute discounted returns in reverse using :math:`G_t = r_t + \gamma \cdot G_{t+1}`, generating sidecar files without modifying the original data.

2. **Value Model SFT**: Train a value model (VLM backbone + Value Head) to predict normalized returns from observations (images + language instructions).

3. **Compute Advantages**: Use the trained value model to compute per-timestep advantages via :math:`A_t = \text{normalize}(r_{t:t+N}) + \gamma^N \cdot V(o_{t+N}) - V(o_t)`, then label samples as positive/negative based on a quantile threshold.

4. **CFG Training**: Train the policy model using advantage labels — positive (high-advantage) samples serve as conditional inputs and negative (low-advantage) samples as unconditional inputs, enabling classifier-free guidance for policy optimization.

How RECAP Works
---------------

**RECAP Core Components**

1. **Return Computation**

   - For SFT datasets (all successful trajectories): per-step reward :math:`r_t = -1`, terminal step :math:`r_T = 0`
   - For rollout datasets (containing failures): failed trajectory terminal step :math:`r_T = r_{\text{fail}}` (e.g., :math:`-300`)
   - Discount factor :math:`\gamma` defaults to :math:`1.0` (undiscounted)

2. **Value Model**

   - Based on SigLIP2 vision encoder + Gemma3 language model + learnable Critic Expert
   - Uses Categorical Value Distribution with 201 bins by default
   - Output range :math:`[-1, 0]` (normalized return space)

3. **Advantage Estimation**

   - N-step lookahead advantage: :math:`A_t = \text{normalize}(r_{t:t+N}) + \gamma^N \cdot V(o_{t+N}) - V(o_t)`
   - Quantile threshold: top :math:`X\%` of samples labeled as positive (default :math:`X = 30`)
   - Supports multi-GPU distributed inference

4. **Classifier-Free Guidance (CFG) Training**

   - Based on the OpenPI (pi0.5) policy model
   - ``positive_only_conditional`` mode: only positive samples serve as conditional inputs; negative samples are always unconditional
   - Positive samples are randomly dropped to unconditional with probability ``unconditional_prob`` (default :math:`0.1`) for dropout regularization
   - At inference time, ``cfgrl_guidance_scale`` controls the guidance strength

Installation
------------

1. Clone RLinf Repository
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: bash

   # For mainland China users, you can use the following for better download speed:
   # git clone https://gh-proxy.com/github.com/RLinf/RLinf.git
   git clone https://github.com/RLinf/RLinf.git
   cd RLinf

2. Install Dependencies
~~~~~~~~~~~~~~~~~~~~~~~~~~

**Option 1: Docker Image**

.. code:: bash

   docker run -it --rm --gpus all \
      --shm-size 20g \
      --network host \
      --name rlinf \
      -v .:/workspace/RLinf \
      rlinf/rlinf:agentic-rlinf0.4-maniskill_libero
      # For mainland China users, you can use the following for better download speed:
      # infinigence-ai-registry.cn-beijing.cr.aliyuncs.com/rlinf/rlinf:agentic-rlinf0.4-maniskill_libero

Please switch to the OpenPI virtual environment via the built-in ``switch_env`` utility:

.. code:: bash

   source switch_env openpi

**Option 2: Custom Environment**

.. code:: bash

   # For mainland China users, you can add the `--use-mirror` flag to the install.sh command for better download speed.

   bash requirements/install.sh embodied --model openpi --env maniskill_libero
   source .venv/bin/activate


Download the Model
------------------

The RECAP pipeline requires the following pretrained models:

- **SigLIP2-so400m**: Vision encoder for Step 2 value model training
- **Gemma3-270M**: Language model for Step 2 value model training
- **pi0.5 base (PyTorch)**: Policy model for Step 4 CFG training. Refer to `openpi <https://github.com/Physical-Intelligence/openpi>`_ for obtaining model weights and converting to PyTorch format

**Models for Step 2**

.. code:: bash

   # Download models (choose either method)
   # Method 1: Using git clone
   git lfs install
   git clone https://huggingface.co/google/siglip2-so400m-patch14-224
   git clone https://huggingface.co/google/gemma-3-270m

   # Method 2: Using huggingface-hub
   # For mainland China users, you can use the following for better download speed:
   # export HF_ENDPOINT=https://hf-mirror.com
   pip install huggingface-hub
   hf download google/siglip2-so400m-patch14-224 --local-dir siglip2-so400m-patch14-224
   hf download google/gemma-3-270m --local-dir gemma-3-270m

After downloading, make sure to correctly specify the model paths in the configuration files:

.. code:: yaml

   # Step 2 value model configuration
   actor:
     model:
       siglip_path: /path/to/siglip2-so400m-patch14-224
       gemma3_path: /path/to/gemma-3-270m
       tokenizer_path: /path/to/gemma-3-270m

   # Step 4 policy model configuration
   actor:
     model:
       model_path: /path/to/pi05_base_pytorch


Data Preparation
-------------------

RECAP uses datasets in the LeRobot format. Datasets are categorized into two types:

- **SFT datasets**: Successful trajectories from human demonstrations or trained policies
- **Rollout datasets**: Trajectories collected from online interaction, containing both successes and failures

Example dataset configuration:

.. code:: yaml

   data:
     train_data_paths:
       - dataset_path: /path/to/sft_dataset
         type: sft                # all successful trajectories
         weight: 1.0
       - dataset_path: /path/to/rollout_dataset
         type: rollout            # contains failures
         weight: 1.0

.. note::

   ``train_data_paths`` is a list. If you want to mix multiple datasets, you can add more items; if you want to train with only one dataset, you can also keep just a single item.
   The ``train_data_paths`` should remain consistent across all steps to ensure returns, values, and advantages are computed on the same data.

Pipeline Tag System
~~~~~~~~~~~~~~~~~~~~~~~

RECAP uses **tags** for data passing and version management across steps:

- **returns_tag**: Generated by Step 1, read by Steps 2 and 3. Ensure that Step 1's ``data.tag``, Step 2's ``data.tag``, and Step 3's ``advantage.returns_tag`` are consistent.
- **advantage_tag**: Generated by Step 3, read by Step 4. Ensure that Step 3's ``advantage.tag`` and Step 4's ``data.advantage_tag`` are consistent.

.. list-table:: **Tag Flow Across Pipeline Steps**
   :header-rows: 1

   * - Step
     - Config Field
     - Description
   * - 1
     - ``data.tag``
     - Writes ``meta/returns_{tag}.parquet``
   * - 2
     - ``data.tag``
     - Reads ``meta/returns_{tag}.parquet``
   * - 3
     - ``advantage.returns_tag``
     - Reads ``meta/returns_{tag}.parquet``
   * - 3
     - ``advantage.tag``
     - Writes ``meta/advantages_{tag}.parquet``
   * - 4
     - ``data.advantage_tag``
     - Reads ``meta/advantages_{tag}.parquet``


Step 1: Compute Returns
---------------------------

This step computes discounted cumulative returns for each trajectory in reverse order. Results are saved as sidecar files without modifying the original data.

**Configuration**

The configuration file is located at ``examples/offline_rl/config/recap_compute_returns.yaml``:

.. code:: yaml

   data:
     train_data_paths:
       - dataset_path: /path/to/sft_dataset
         type: sft
       - dataset_path: /path/to/rollout_dataset
         type: rollout

     gamma: 1.0              # discount factor
     failure_reward: -300.0   # terminal reward for failed trajectories
     tag: "fail300"           # output file tag
     num_workers: 128         # parallel processing threads

**Key Parameters**

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - Parameter
     - Default
     - Description
   * - ``data.gamma``
     - ``1.0``
     - Discount factor. :math:`1.0` means undiscounted (simple sum of future rewards)
   * - ``data.failure_reward``
     - ``-300.0``
     - Penalty for failed trajectory terminal steps. Larger magnitude increases separation between success and failure returns
   * - ``data.tag``
     - ``null``
     - Output file tag, generates ``meta/returns_{tag}.parquet``
   * - ``data.num_workers``
     - ``128``
     - Number of threads for parallel parquet file processing

**Launch Command**

.. code:: bash

   bash examples/offline_rl/advantage_labeling/recap/process/run_compute_returns.sh recap_compute_returns

**Output Files**

- ``meta/returns_{tag}.parquet``: Each row contains ``episode_index``, ``frame_index``, ``return``, ``reward``, ``prompt``
- ``meta/stats.json``: Updated with return statistics (mean, std, min, max)

**Verification**

.. code:: bash

   python3 -c "
   import json
   stats = json.load(open('/path/to/dataset/meta/stats.json'))
   assert 'return' in stats
   print('return stats:', stats['return'])
   "


Step 2: Value Model SFT
---------------------------

Using the returns computed in Step 1 as supervision signals, train a value model to predict normalized returns from observations (images + language instructions).

**Model Architecture**

The value model consists of three components:

- **Vision Encoder**: SigLIP2-so400m (1152-dim) — processes RGB image inputs
- **Language Model**: Gemma3-270M (640-dim) — processes language instructions
- **Critic Expert**: Learnable expert head that maps multimodal representations to value predictions

The output is a Categorical Value Distribution over 201 bins spanning :math:`[-1, 0]`.

**Configuration**

The configuration file is located at ``examples/offline_rl/config/recap_value_model_sft.yaml``. Key fields:

.. code:: yaml

   data:
     train_data_paths:
       - dataset_path: /path/to/sft_dataset
         type: sft
         weight: 1.0
         robot_type: "libero"
         model_type: "pi05"
     tag: "fail300"                     # must match Step 1 tag
     action_horizon: 10
     normalize_to_minus_one_zero: true  # normalize to [-1, 0]

     eval_data_paths:                   # optional, recommended
       - dataset_path: /path/to/eval_dataset
         max_samples: 10000
         robot_type: "libero"
         model_type: "pi05"

   actor:
     micro_batch_size: 32
     global_batch_size: 256
     model:
       freeze_vlm: false         # whether to freeze VLM backbone
       value_dropout: 0.0        # Value Head dropout
     optim:
       lr: 5.0e-5               # VLM backbone learning rate
       value_lr: 1.0e-4          # Value Head learning rate
       weight_decay: 1.0e-10
       lr_warmup_steps: 500

   runner:
     max_epochs: 30000
     save_interval: 3000         # checkpoint save interval

**Key Parameters**

.. list-table::
   :header-rows: 1
   :widths: 35 15 50

   * - Parameter
     - Default
     - Description
   * - ``data.tag``
     - ``null``
     - Same tag as Step 1, used to read the corresponding ``returns_{tag}.parquet``
   * - ``data.normalize_to_minus_one_zero``
     - ``true``
     - Normalization mode. ``true``: map to :math:`[-1, 0]`; ``false``: map to :math:`[0, 1]`
   * - ``actor.model.freeze_vlm``
     - ``false``
     - Freeze the vision encoder. When ``true``, also set ``actor.fsdp_config.use_orig_params: True``
   * - ``actor.model.value_dropout``
     - ``0.0``
     - Dropout rate before the Value Head
   * - ``actor.optim.lr``
     - ``5.0e-5``
     - VLM backbone learning rate
   * - ``actor.optim.value_lr``
     - ``1.0e-4``
     - Value Head learning rate

**Launch Command**

The training script automatically initializes the Ray cluster:

.. code:: bash

   bash examples/offline_rl/advantage_labeling/recap/run_value_sft.sh recap_value_model_sft

**Output**

- Model checkpoints saved at ``logs/value_sft/{config_name}-{timestamp}/value_sft/checkpoints/``
- TensorBoard logs

**Key Metrics**

- ``train/actor/loss``: Total value model training loss
- ``train/actor/grad_norm``: Gradient norm
- ``eval/spearman_correlation``: Spearman correlation coefficient measuring rank consistency between predictions and true returns

.. note::

   After training, note the checkpoint path for Step 3. Checkpoints are located at:

   .. code-block:: text

      logs/value_sft/{config_name}-{timestamp}/value_sft/checkpoints/global_step_{N}/actor/model_state_dict


Step 3: Compute Advantages
-----------------------------

Using the value model trained in Step 2, compute per-timestep advantage values for the dataset and label samples as positive/negative based on a quantile threshold.

**Advantage Formula**

.. math::

   A_t = \text{normalize}\left(\sum_{k=0}^{N-1} \gamma^k r_{t+k}\right) + \gamma^N \cdot V(o_{t+N}) - V(o_t)

where :math:`N` is the lookahead steps (``advantage_lookahead_step``) and :math:`\gamma` is the discount factor.

**Configuration**

The configuration file is located at ``examples/offline_rl/config/recap_compute_advantages.yaml``:

.. code:: yaml

   advantage:
     value_checkpoint: /path/to/value_checkpoint
     positive_quantile: 0.3      # top 30% labeled as positive
     tag: "fail300_N10_ckpt18000_q30"
     returns_tag: "fail300"       # must match Step 1 tag
     batch_size: 1024

   data:
     train_data_paths:
       - dataset_path: /path/to/sft_dataset
         robot_type: "libero"
         type: "sft"
         weight: 1.0
     advantage_lookahead_step: 10   # N-step lookahead
     gamma: 1.0

**Key Parameters**

.. list-table::
   :header-rows: 1
   :widths: 35 15 50

   * - Parameter
     - Default
     - Description
   * - ``advantage.value_checkpoint``
     - required
     - Path to the value model checkpoint from Step 2
   * - ``advantage.positive_quantile``
     - ``0.3``
     - Positive sample ratio. :math:`0.3` means the top 30% by advantage value are labeled as positive
   * - ``data.advantage_lookahead_step``
     - ``10``
     - Lookahead steps :math:`N`, i.e., how many future steps of rewards to consider
   * - ``advantage.returns_tag``
     - ``null``
     - Tag for reading the return file generated by Step 1
   * - ``advantage.tag``
     - ``null``
     - Output advantage file tag, generates ``meta/advantages_{tag}.parquet``

**Launch Command**

Supports multi-GPU distributed inference:

.. code:: bash

   bash examples/offline_rl/advantage_labeling/recap/process/run_compute_advantages.sh recap_compute_advantages

**Output Files**

- ``meta/advantages_{tag}.parquet``: Contains ``advantage`` (boolean), ``advantage_continuous`` (float), and other columns
- Updated ``mixture_config.yaml``: Records global threshold and normalization statistics

**Verification**

.. code:: bash

   python3 -c "
   import pandas as pd
   df = pd.read_parquet('/path/to/dataset/meta/advantages_fail300_N10_ckpt18000_q30.parquet')
   print(f'samples={len(df)}, columns={list(df.columns)}')
   print(df[['advantage_continuous']].describe())
   "


Step 4: CFG Training
-----------------------

Using the advantage labels from Step 3, train the OpenPI policy model with classifier-free guidance.

**Training Mechanism**

- **Positive samples** (``advantage=True``): Serve as conditional inputs
- **Negative samples** (``advantage=False``): Always serve as unconditional inputs
- When ``positive_only_conditional`` is enabled, positive samples are randomly dropped to unconditional with probability ``unconditional_prob`` for regularization
- At inference time, the guidance scale ``cfgrl_guidance_scale`` amplifies the difference between conditional and unconditional predictions, steering the model toward high-advantage actions

**Configuration**

The configuration file is located at ``examples/offline_rl/config/cfg_rl_openpi.yaml``:

.. code:: yaml

   data:
     advantage_tag: "fail300_N10_ckpt18000_q30"   # must match Step 3 advantage.tag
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

**Key Parameters**

.. list-table::
   :header-rows: 1
   :widths: 40 15 45

   * - Parameter
     - Default
     - Description
   * - ``data.advantage_tag``
     - ``null``
     - Matches Step 3's ``advantage.tag`` for reading advantage labels
   * - ``actor.model.openpi.positive_only_conditional``
     - ``true``
     - Only positive samples serve as conditional inputs. When ``false``, both positive and negative samples are conditional
   * - ``actor.model.openpi.unconditional_prob``
     - ``0.1``
     - Probability of dropping samples to unconditional. When ``positive_only_conditional`` is enabled, applies only to positive samples; otherwise applies to all samples
   * - ``actor.model.openpi.cfgrl_guidance_scale``
     - ``1.0``
     - Guidance scale at inference. Higher values favor high-advantage actions more strongly
   * - ``actor.model.openpi.config_name``
     - ``pi05_libero``
     - Data transform config. Use ``pi05_libero`` for LIBERO, ``pi05_maniskill_sim_real_co_training`` for Franka
   * - ``data.balance_dataset_weights``
     - ``true``
     - Balance sampling weights by dataset size

**Launch Command**

.. code:: bash

   bash examples/offline_rl/policy_optimization/cfg_rl/run_cfg_rl.sh cfg_rl_openpi

**Key Metrics**

- ``train/actor/loss``: Policy training loss
- ``train/actor/grad_norm``: Gradient norm


SLA Spatial Alignment (Optional)
------------------------------------------

Step 4 can optionally add the SLA spatial alignment loss from *Spatial Forcing*
on top of the flow-matching loss. The policy then also learns to match its
image-token features against a frozen VGGT/OmniVGGT feature extractor, which
improves spatial grounding without changing inference.

The total loss becomes ``flow_loss + align_loss_coeff * align_loss`` (plus the
subtask terms if enabled). The alignment loss takes expert-0's image tokens at
``vla_layers_align`` and compares them, by masked cosine similarity, with the
frozen target's ``vggt_layers_align`` features pooled onto the VLA token grid.
It is a training-only regularizer; guidance sampling, the subtask heads, and RTC
are untouched.

**Enable it** by adding an ``sla`` block to ``actor.model.openpi`` (or by using
the ready-made ``examples/offline_rl/config/cfg_rl_openpi_sla.yaml``):

.. code:: yaml

   actor:
     model:
       openpi:
         sla:
           enabled: true
           align_target_model: "omnivggt"   # auto|vggt|omnivggt
           vggt_weight_path: /path/to/omnivggt   # holds OmniVGGT.safetensors
           vggt_dim: 1024
           align_loss_coeff: 0.5
           vla_layers_align: 12             # gemma_2b depth is 18; negatives index from the end
           vla_adapt_layers_align: false
           vggt_layers_align: -1            # OmniVGGT has 24 blocks
           vggt_adapt_layers_align: false
           pooling_func: "bilinear"
           use_vggt_pe: true
           use_vlm_norm: true
           iSF_zscore: false
           ignore_img_padding_area: true
           align_feature_batch_size: 16

Setting ``enabled: false`` or removing the block keeps the plain pi0.5 run
unchanged: no projector is built, no hidden states are captured, and the worker
does not run the extractor. When alignment is on, the VLA images skip the random
crop and rotate augmentations (color jitter still applies) so the spatial layout
matches the frozen target.

The frozen weights are not shipped with RLinf. Download an OmniVGGT checkpoint
(or a VGGT ``model.pt``) and point ``vggt_weight_path`` at the directory. The
frozen model always runs in eval mode under ``no_grad`` on the training rank's
device; ``align_feature_batch_size`` chunks it to bound activation memory.

Training logs add ``align_loss`` (it typically starts near 1 and falls) and
``action_loss`` next to the existing ``loss``.

.. note::

   The numerics follow the SLA JAX reference. The SLA PyTorch port differs in
   three places that this implementation does **not** copy: it keeps geometric
   augmentation and feeds the extractor an unaugmented copy, it mixes adapt
   layers with an embedding + softmax, and it reads ``output_hidden_states``
   (layer inputs) instead of block residual outputs.


Visualize Advantages
-------------------------

After Step 3, use ``examples/offline_rl/advantage_labeling/recap/process/visualize_advantage_dataset.py`` to analyze the advantage distribution,
including advantage histograms, value prediction distributions, per-episode positive rates, and episode replay videos with advantage annotations.

**Basic Usage**

Generate distribution plots and episode videos:

.. code:: bash

   python examples/offline_rl/advantage_labeling/recap/process/visualize_advantage_dataset.py \
       --dataset /path/to/your/dataset \
       --output outputs/advantage_viz \
       --tag "fail300_N10_ckpt18000_q30" \
       --num-episodes 10

Distribution plot only (no videos):

.. code:: bash

   python examples/offline_rl/advantage_labeling/recap/process/visualize_advantage_dataset.py \
       --dataset /path/to/your/dataset \
       --output outputs/advantage_viz \
       --tag "fail300_N10_ckpt18000_q30" \
       --no-video

Visualize specific episodes:

.. code:: bash

   python examples/offline_rl/advantage_labeling/recap/process/visualize_advantage_dataset.py \
       --dataset /path/to/your/dataset \
       --output outputs/advantage_viz \
       --tag "fail300_N10_ckpt18000_q30" \
       --episodes 0 5 10 20

**Key Parameters**

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - Parameter
     - Default
     - Description
   * - ``--dataset``
     - required
     - Path to LeRobot dataset
   * - ``--output``
     - ``outputs/advantage_viz``
     - Output directory
   * - ``--tag``
     - ``null``
     - Advantage file tag, reads ``meta/advantages_{tag}.parquet``
   * - ``--num-episodes``
     - ``10``
     - Number of episodes to visualize (``0`` for all)
   * - ``--episodes``
     - ``null``
     - Specific episode indices to visualize
   * - ``--no-video``
     - ``false``
     - Skip video generation, output static plots only
   * - ``--threshold``
     - auto-detected
     - Advantage threshold. When not set, automatically inferred from ``mixture_config.yaml`` or data

**Output Contents**

- ``advantage_distribution.png``: 6-subplot comprehensive statistics panel (advantage histogram, value distribution, scatter plot, per-episode positive rate, per-episode advantage mean, statistics summary)
- ``episode_{N}_summary.png``: Key frames + value/advantage time series for each episode (frames above threshold highlighted with green border)
- ``episode_{N}.mp4``: Per-frame replay video with advantage annotations

Subtask Prediction Training (Optional)
--------------------------------------

Long-horizon tasks such as sorting several parts depend on language to decide which arm to use,
which object to pick, and which bin to drop it in. The pi0.5 subtask stage lets the VLM predict the
current subtask as text and conditions the action expert on it, turning that decision from a visual
inference into an explicit input. This implementation trains a token-level subtask cross-entropy,
and can optionally train a classification head on the same frames.

**Data requirements**

- ``meta/subtasks.jsonl`` under the dataset root, one ``{"subtask_index", "subtask"}`` record per line;
- a per-frame ``subtask_index`` column in the parquet files; ``-1`` marks an unannotated frame whose
  subtask loss is zero.

**Training mechanics**

- the prompt layout is ``Task: <task>, State: <state>;\nSubtask: <subtask>;\nAction: ``;
- only the subtask tokens (including their EOS) carry the cross-entropy; the rest is prefix;
- subtask tokens attend causally while the prefix stays bidirectional;
- the CFG advantage segment sits after ``Subtask:`` and before ``Action:``, so the subtask tokens
  cannot attend to it: the subtask depends on the task and state, the action on the subtask and the
  advantage;
- the subtask label is an input condition and is orthogonal to the advantage routing used by CFG.

**Configuration**

.. code:: yaml

   actor:
     model:
       openpi:
         train_subtask_prediction: true
         subtask_loss_weight: 1.0     # weight of the subtask CE against the action loss
         max_subtask_len: 20          # cap on the supervised and generated subtask length
         subtask_classification: true # classification head on the same frames
         num_subtask_classes: 13      # rows of meta/subtasks.jsonl
         subtask_class_loss_weight: 0.1

Training logs then add ``subtask_loss``; CFG training also reports ``subtask_token_accuracy``.
A dataset without ``subtasks.jsonl`` falls back to the plain pi0.5 prompt on every frame, so the
subtask loss stays zero.

**Classification head**

Decoding the subtask costs one forward per token. ``subtask_classification`` additionally trains a
``LayerNorm -> Linear -> GELU -> Linear`` head that reads the prefix hidden state at the ``Subtask: ``
cue token (the same token the first generated token reads from in both the training and the serving
layout) and predicts a class id. Its cross-entropy is added to the action loss with
``subtask_class_loss_weight``, ``-1`` frames are ignored exactly like the token-level loss, and the
token-level loss keeps training alongside it, so one run serves both serving stages.

The class ids are the ``subtask_index`` values of ``meta/subtasks.jsonl``, which therefore has to be
``0..num_subtask_classes-1``; a mismatch fails the run instead of shifting labels. The head is a
regular part of the policy: it shares the actor optimizer and learning rate with the backbone and
has no separate parameter group. The CFG-RL example enables it by default
(``examples/offline_rl/config/cfg_rl_openpi.yaml``). Training logs add ``subtask_class_loss`` and
``subtask_class_accuracy``.

To add and train only the head on an existing action checkpoint, set ``subtask_head_only: true``.
The model loads the checkpoint and its LoRA structure first, then freezes every parameter except
the six ``subtask_classifier.*`` tensors. The returned loss is only the class cross-entropy, so
action and token-level subtask losses do not update any weights in this mode. If the checkpoint
does not contain a classifier head, the new head starts from random initialization. See
``examples/offline_rl/config/cfg_rl_openpi_classifier_only.yaml``.

.. note::

   Enabling the subtask stage changes the prompt layout (a ``Subtask: ...`` segment is inserted),
   which shifts every position id. An existing SFT checkpoint cannot resume seamlessly; restart
   from the base weights.

**Inference**

Serving has three modes, selected by ``subtask_mode``:

- ``classifier``: one prefix forward plus the classification head, then the predicted class text
  conditions the action branch. No per-token decode.
- ``generate``: generate the subtask from the ``Task/State/\nSubtask: `` prefix, then re-encode the
  generated text in the training layout.
- ``off``: sample from the plain prompt without a subtask stage. ``auto`` (or no value) prefers the
  classifier and falls back to generation.

Either way the existing denoiser consumes the resulting text unchanged (RTC and CFG guidance are
unaffected). Server configuration:

.. code:: yaml

   openpi:
     subtask_mode: classifier
     subtask_classification: true
     num_subtask_classes: 13
     subtask_classes_path: <dataset>/meta/subtasks.jsonl   # class id -> text
     sample_subtask_prediction: true
     subtask_temperature: 0.0       # 0.0 is greedy decoding
     max_subtask_len: 20

The classifier needs the class table to turn a predicted id back into the prompt text; point
``subtask_classes_path`` at the jsonl file, its directory, or the dataset root, or list the texts in
``subtask_classes``. The head weights are ordinary ``subtask_classifier.*`` tensors, so they follow
the checkpoint through the LoRA merge into the deploy directory.

Subtask generation depends on the current observation and is regenerated on every request. The
full loop cannot enter a CUDA graph, but each decode step can (`subtask_decode_graph`): about
15 ms down to 6 ms per token, so a 20-step generation (including the image prefix) takes about
155 ms. The action branch reuses the generation prefix KV cache and only encodes the subtask text
and the action cue, taking about 135 ms; end to end is therefore about 291 ms at the 20-step
bound, and about 230 ms for a typical 12-step subtask. Reusing the prefix splits one long prefix
attention into two passes, which differs from a full rebuild by about 1.8e-2 in bf16 actions;
disable prefix reuse when bit-exact replay is required.

Warm-Starting From a ZERITH Checkpoint
--------------------------------------

The ZERITH runs save Orbax JAX params. ``scripts/run_convert_zerith_jax_to_cfg.sh``
(``python -m rlinf.utils.ckpt_convertor.convert_pi05_jax_to_cfg``) turns one step directory
into a checkpoint this training starts from: it folds the JAX Gemma LoRA adapters into the base
weights, because RLinf injects its own adapters on top of a dense base, carries the
``subtask_classifier`` head over, and stages ``norm_stats.json`` under the asset id the config
resolves.

.. code:: bash

   bash scripts/run_convert_zerith_jax_to_cfg.sh <jax-step-dir> <out-dir> zerith

Then point the training config at it:

.. code:: yaml

   actor:
     model:
       model_path: <out-dir>
       is_lora: true                    # fresh adapters on the merged base
       openpi_data:
         norm_stats_path: <out-dir>/zerith/norm_stats.json
       openpi:
         subtask_classification: true
         num_subtask_classes: 13

The converter fails instead of writing a partial checkpoint when ``params/`` is missing, when
the head width or class count disagrees with the config, or when the output already exists
(``--overwrite`` replaces it). The action expert's ``lm_head`` is neither stored by JAX nor used
by the policy, so it is written as zeros.

Run It
------

Follow the numbered RECAP stages above to generate returns, train the value model, compute advantages, and train the CFG policy.

Visualization and Results
-------------------------

For metric definitions, see :doc:`Training metrics <../../reference/metrics>`.


**TensorBoard Logging**

.. code:: bash

   tensorboard --logdir ./logs --port 6006

The RECAP pipeline generates two subdirectories under ``logs/``:

- ``logs/value_sft/``: Value model training logs (Step 2)
- ``logs/cfg_sft/``: CFG policy training logs (Step 4)

**Train Log Tool Integration**

.. code:: yaml

   runner:
     logger:
       log_path: "../results"
       project_name: rlinf
       experiment_name: "recap_experiment"
       logger_backends: ["tensorboard"]   # also supports wandb, swanlab


Dataset
---------

We provide a reproduced experiment on the `LIBERO-10 <https://github.com/Lifelong-Robot-Learning/LIBERO>`_ benchmark (Task 0) to demonstrate the RECAP pipeline.

- **SFT data**: Expert demonstration data from LIBERO-10 (successful trajectories)
- **Rollout data**: 4,096 trajectories collected by a few-shot π\ :sub:`0.5` policy on Task 0, containing both successful and failed episodes
- **Eval data**: A held-out set collected by the same few-shot π\ :sub:`0.5` policy, used in Step 2 to monitor value model overfitting

.. note::

   This tutorial intentionally uses a few-shot π\ :sub:`0.5` policy with a moderate
   initial success rate so that RECAP's offline improvement can be observed in a
   compact Task 0 example. The baseline below is scoped to this reproduced setup;
   it is not intended to represent the general π\ :sub:`0.5` SFT performance on
   the full LIBERO benchmark.

The dataset is available `here <https://huggingface.co/datasets/RLinf/RECAP-Libero10-Task0-48succ-Data/tree/main>`_.



RECAP Results
--------------

After one iteration of the RECAP pipeline on LIBERO-10 Task 0, the success rate improves from **48.8%** (the few-shot SFT baseline in this tutorial setup) to **66.5%** (RECAP), an absolute improvement of **17.7%**.

.. raw:: html

   <div style="display: flex; justify-content: center; margin: 20px 0;">
     <div style="flex: 0.5; text-align: center;">
       <img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/recap_libero10_task0.png" style="width: 100%;"/>
       <p><em>RECAP results on LIBERO-10 Task 0</em></p>
     </div>
   </div>

Advanced Usage
-----------------

Threshold Relabeling
~~~~~~~~~~~~~~~~~~~~~~~

To adjust the quantile threshold (e.g., from 30% to 20%) without rerunning the full Step 3,
use ``relabel_advantages.py`` for threshold-only relabeling:

.. code:: bash

   cd examples/offline_rl/advantage_labeling/recap/process
   python relabel_advantages.py \
       --dataset_paths /path/to/sft_dataset /path/to/rollout_dataset \
       --source_tag "fail300_N10_ckpt18000_q30" \
       --new_tag "fail300_N10_ckpt18000_q20" \
       --positive_quantile 0.2

You can also use ``--dataset_root`` to specify a root directory containing multiple datasets, with ``--advantage_lookahead_step`` to recompute advantages:

.. code:: bash

   python relabel_advantages.py \
       --dataset_root /path/to/dataset_root \
       --advantage_lookahead_step 20 \
       --positive_quantile 0.3

This script reads existing continuous advantage values (``advantage_continuous``), updates only the threshold and boolean labels, avoiding redundant GPU inference.

Iterative Optimization
~~~~~~~~~~~~~~~~~~~~~~~~~

RECAP supports iterative optimization: use the policy trained in Step 4 to collect new data, then restart from Step 1.
Use different tags for each iteration to track results:

.. code-block:: text

   Iter 1: tag="fail300"          → Train Value Model → tag="fail300_N10_ckpt18000_q30"     → CFG Training
   Iter 2: tag="fail300_iter2"    → Train Value Model → tag="fail300_iter2_N10_ckpt6000_q20" → CFG Training

File Structure
~~~~~~~~~~~~~~~~~

.. code-block:: text

   examples/offline_rl/
   ├── config/                                  # shared production configs
   │   ├── recap_compute_returns.yaml           # Step 1
   │   ├── recap_value_model_sft.yaml           # Step 2
   │   ├── recap_compute_advantages.yaml        # Step 3
   │   ├── cfg_rl_openpi.yaml                   # Step 4
   │   └── model/
   │       └── recap_value_model.yaml           # value model architecture defaults
   ├── advantage_labeling/
   │   └── recap/
   │       ├── train_value.py                    # Step 2: value model training
   │       ├── run_value_sft.sh                  # Step 2 launch script
   │       └── process/
   │           ├── compute_returns.py            # Step 1: returns logic + Hydra entry
   │           ├── compute_advantages.py         # Step 3: advantage logic + Hydra entry
   │           ├── relabel_advantages.py         # threshold relabeling (CPU)
   │           ├── visualize_advantage_dataset.py    # advantage visualization
   │           ├── run_compute_returns.sh        # Step 1 launch script
   │           └── run_compute_advantages.sh     # Step 3 launch script
   └── policy_optimization/
       └── cfg_rl/
           ├── train_cfg.py                      # Step 4: CFG policy training
           └── run_cfg_rl.sh                     # Step 4 launch script

   rlinf/
   ├── models/embodiment/value_model/recap/     # value critic, config, checkpoint utils
   ├── data/datasets/recap/                     # value_dataset.py, cfg_model.py, ...
   └── algorithms/offline/process/              # shared, model-agnostic (RECAP + STEAM)
       ├── advantage.py                          # quantile threshold + boolean label
       ├── distributed.py                        # sharded-inference helpers
       └── mixture_config.py                     # meta/mixture_config.yaml tag I/O
