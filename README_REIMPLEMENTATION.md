# MatterChat training-code completion / reimplementation

This directory starts from the uploaded public `MatterChat_code.zip` and adds the
missing pieces needed to run a two-stage MatterChat-style training pipeline from
the released `Material_data_postprocess1_out_correct_train.pkl`.

## Scope and reproducibility claim

This is a **high-fidelity reimplementation**, not a claim that the missing source
files were recovered byte-for-byte.

What is directly constrained by the released code / paper:

- frozen CHGNet structural encoder in the released implementation;
- Q-Former initialized from `bert-base-uncased`;
- 32 learnable query tokens;
- Stage 1 has graph-text contrastive, graph-grounded text-generation, and
  graph-text matching objectives;
- Stage 2 attaches the Q-Former bridge to frozen Mistral-7B through `llm_proj`;
- Stage 2 covers 3 descriptive + 9 property tasks;
- published question/answer paraphrase template families;
- paper-reported optimizer, batch-size, gradient-accumulation, epoch and
  checkpoint cadence settings.

What the public release does **not** uniquely specify:

- exact Stage-1 descriptive sentence wording;
- exact Stage-1 hard-negative code / distributed-gather implementation;
- how paraphrases were assigned to individual material/task pairs;
- exact Stage-1 warmup step count;
- author-internal `train_stage2_Q.json`, `train_stage2_A.json`,
  `material_task_mapping_no_vasp.pkl` byte layout;
- original `MT_dataset_stage_1.py` / `MT_dataset_stage_2.py` source.

Those choices are explicitly marked in code/config.

## Added files

```text
material_dataset/
  templates.py
  MT_dataset_stage_1.py
  MT_dataset_stage_2.py

Model/
  material_Q_former_stage1.py
  material_Q_Former_LLM_complete_train.py
  checkpoint_utils.py

training_code/
  train_matterchat_stage1.py
  train_matterchat_stage2_reimpl.py

util_com/
  optimizer_custom.py

config/
  train_stage1.yaml
  train_stage2.yaml

tools/
  inspect_matterchat_pkl.py
  build_stage2_legacy_files.py
```

The original public files are retained unchanged.

## Data expected

At minimum:

```text
Material_data_postprocess1_out_correct_train.pkl
Material_data_postprocess1_out_correct_val.pkl   # evaluation, not required to train
```

A material record is expected to contain:

```text
structure
reduced_formula
space_group
crystal_system
is_metal
direct_bandgap
stable
exp_observe
is_magnetic
magnetic_order
bandgap
formation_energy
energy_above_hull
```

The Stage-2 dataset generates Q/A online from those fields, so the missing
`train_stage2_Q.json`, `train_stage2_A.json`, and
`material_task_mapping_no_vasp.pkl` are not required.

## Inspect data / generated Q&A

```bash
python tools/inspect_matterchat_pkl.py \
  /path/to/Material_data_postprocess1_out_correct_train.pkl \
  --n 2
```

## Optional: regenerate stand-in legacy files

If you want files with the same *names* referenced by the released
`train_matterchat.py`:

```bash
python tools/build_stage2_legacy_files.py \
  --train_pkl /path/to/Material_data_postprocess1_out_correct_train.pkl \
  --out_dir /path/to/reconstructed_stage2_data
```

This creates:

```text
train_stage2_Q.json
train_stage2_A.json
material_task_mapping_no_vasp.pkl
```

These are reconstructed formats understood by the supplied dataset class; they
are not claimed to match the unreleased author serialization.

## Stage 1

Edit `config/train_stage1.yaml`, especially `data_path`, `output_dir`, devices,
and nodes.

```bash
python training_code/train_matterchat_stage1.py \
  --config config/train_stage1.yaml
```

Logical pipeline:

```text
MPtrj relaxed structure
  -> frozen released CHGNet atom embeddings (64 d)
  -> Q-Former (32 query tokens)
  -> graph-text contrastive loss
   + graph-text matching loss with hard negatives
   + graph-grounded Q-Former language-model loss
  -> Stage-1 bridge checkpoint
```

The default Stage-1 text is a deterministic combined description containing
reduced formula, space group, and crystal system.  Exact author Stage-1 sentence
construction was not released.

### Stage-1 defaults

The config follows paper-reported values where available:

```text
optimizer        AdamW
lr               2e-4
weight decay     0.05
batch size       32
grad accumulation 5
epochs            25
checkpoint        every 2000 train steps
precision         mixed precision
```

`max_txt_len=64`, contrastive temperature `0.07`, and `warmup_steps=5000` are
reconstruction/configuration choices and can be changed.

## Stage 2

Edit `config/train_stage2.yaml`:

```yaml
data_path: /path/to/Material_data_postprocess1_out_correct_train.pkl
llm_model_path: /path/to/Mistral-7B-Instruct-v0.3
stage1_ckpt: /path/to/stage1/last.ckpt
```

Then:

```bash
python training_code/train_matterchat_stage2_reimpl.py \
  --config config/train_stage2.yaml
```

Pipeline:

```text
structure
  -> frozen CHGNet
  -> Stage-1-pretrained Q-Former / query tokens
  -> newly initialized llm_proj
  -> frozen Mistral-7B-Instruct-v0.3
  -> answer-token cross entropy
```

The loader creates exactly one logical Q/A example per `material x task`, i.e.
12 examples per material.  The default template assignment is deterministic via
SHA1(`seed|mp_id|task`).  This is a reconstruction choice motivated by the
released fixed-template design and practical dataset size; the author did not
publish the exact mapping.

### Published 12 tasks

```text
reduced_formula
space_group
crystal_system
is_metal
direct_bandgap
stable
exp_observe
is_magnetic
magnetic_order
bandgap
formation_energy
energy_above_hull
```

### Stage-2 defaults

```text
optimizer        AdamW
lr               2e-4
warmup target    1e-4 (via init_lr)
min lr           1e-5
weight decay     0.05
batch size       8
grad accumulation 16
epochs            20
checkpoint        every 300 train steps + every epoch
```

The final paper reports distributed training with 4 A100 GPUs/node across 8
nodes; the YAML defaults to 4 GPUs on one node so it can be edited locally.

## Checkpoint transfer from Stage 1 to Stage 2

`Model/checkpoint_utils.py` transfers only the compatible Stage-1 bridge pieces:

```text
query_tokens
Qformer.*
```

The Stage-2 `llm_proj` remains newly initialized.  The frozen CHGNet and Mistral
weights are loaded from their pretrained sources.

## Compatibility with released inference

The Stage-2 Lightning wrapper keeps trainable model weights under `model.*`, as
in the released training/inference wrapper.  The architecture/state-dict names
inside Q-Former / `llm_proj` / LLM remain aligned with the released model.

Before claiming numerical reproduction, always evaluate a produced checkpoint
with the released `inference_MatterChat_fig5.py` protocol and compare against the
published results.

## 910C / Ascend note

The added Stage-2 training wrapper removes the most obvious CUDA-only autocast
assumption from the forward path.  However, this package does **not** claim full
Ascend support for PyTorch Lightning itself.  On 910C you still need a compatible
`torch`/`torch_npu`/CANN stack and may need to replace Lightning's accelerator
launcher with a `torchrun + HCCL` loop.

CHGNet graph conversion / PyTorch ops should be validated on your exact
`torch_npu` version before full-scale training.  First run a small smoke test
with `limit_materials` set to 32-100 in the YAML.

## Recommended smoke tests

Stage 1:

```yaml
limit_materials: 64
batch_size: 4
devices: 1
epochs: 1
```

Stage 2:

```yaml
limit_materials: 32
batch_size: 2
devices: 1
epochs: 1
```

Verify one forward/backward/checkpoint cycle before launching the full dataset.

## W&B、训练日志与 Ascend NPU 状态监控

补全版现在默认同时保留**本地日志**与 **Weights & Biases** 日志，并加入 Ascend NPU 状态采集。

### 1. W&B

`config/train_stage1.yaml` 与 `config/train_stage2.yaml` 中新增：

```yaml
wandb:
  enabled: true
  project: MatterChat-stage1-reimpl   # Stage 2 对应 MatterChat-stage2-reimpl
  name: null
  entity: null
  group: stage1
  tags: [MatterChat, stage1, NPU]
  offline: true
  log_model: false
```

默认 `offline: true`，因此不需要 W&B API Key 即可训练，日志会保存在 `output_dir/logs/` 下。之后可使用：

```bash
wandb sync <wandb-offline-run-directory>
```

如果希望训练过程中实时上传到 W&B：

```bash
wandb login
```

并设置：

```yaml
offline: false
```

训练中的 loss、各 Stage-1 loss 分量、learning rate 以及本进程 NPU memory 指标会同步到 CSV/W&B。

### 2. 本地训练日志

无论是否启用 W&B，都会创建 Lightning CSVLogger：

```text
<output_dir>/logs/csv/version_*/metrics.csv
<output_dir>/logs/csv/version_*/hparams.yaml
```

此外 `TrainingMonitorCallback` 会写：

```text
<output_dir>/logs/train.log
<output_dir>/logs/train_rank0.log
<output_dir>/logs/train_rank1.log
...
<output_dir>/logs/runtime_env_rank0.json
...
```

`train.log` 为 rank 0 的人类可读汇总；`train_rank*.log` 可用于排查 DDP/HCCL 单卡问题。

### 3. NPU 状态

训练 callback 会通过 `torch.npu` 记录：

```text
npu/memory_allocated_gb
npu/memory_reserved_gb
npu/max_memory_allocated_gb
npu/max_memory_reserved_gb
```

这些标量同时进入 CSV 和 W&B。

配置：

```yaml
monitor:
  status_every_n_steps: 10
  npu_smi_enabled: true
  npu_smi_every_n_steps: 50
  npu_smi_global_zero_only: true
  npu_smi_timeout: 15
```

每隔 `npu_smi_every_n_steps`，rank 0 还会保存完整的：

```bash
npu-smi info
```

输出到：

```text
<output_dir>/logs/npu_status_rank0.log
```

该文件可查看所有可见 NPU 的 HBM、功耗、温度、AICore 利用率等 `npu-smi` 原始信息，不依赖特定版本的输出字段解析。

### 4. 推荐启动脚本

为了连 stdout/stderr 都完整保存，并在训练卡住时仍持续采样 NPU 状态，建议不要直接运行 Python，而使用：

```bash
bash scripts/train_stage1.sh config/train_stage1.yaml
```

或：

```bash
bash scripts/train_stage2.sh config/train_stage2.yaml
```

脚本会：

1. 将完整控制台输出保存为 `console_YYYYmmdd_HHMMSS.log`；
2. 后台每 30 秒执行一次 `npu-smi info`；
3. 保存为 `npu_smi_continuous_YYYYmmdd_HHMMSS.log`；
4. 训练退出时自动关闭监控进程。

修改连续 NPU 采样间隔：

```bash
NPU_MONITOR_INTERVAL=10 \
bash scripts/train_stage1.sh config/train_stage1.yaml
```

典型日志目录如下：

```text
checkpoints/matterchat_stage1/
├── *.ckpt
└── logs/
    ├── console_20260904_170000.log
    ├── train.log
    ├── train_rank0.log
    ├── runtime_env_rank0.json
    ├── npu_status_rank0.log
    ├── npu_smi_continuous_20260904_170000.log
    ├── csv/
    │   └── version_0/
    │       ├── metrics.csv
    │       └── hparams.yaml
    └── wandb/
        └── offline-run-...
```

注意：`npu-smi info` 的具体字段由服务器上的 Ascend driver/CANN 版本决定，因此补全代码保存**原始状态快照**而不是依赖脆弱的固定列解析；W&B 中则记录稳定的 `torch.npu` memory 标量。
