#!/usr/bin/env python
"""Reconstructed MatterChat Stage-1 pretraining entrypoint.

Key experimental conventions used here
--------------------------------------
1. One epoch means one pass over the Stage-1 dataset.
2. The target global batch size is 160.
   With 4 NPUs and no gradient accumulation:
       per-device batch size = 160 / 4 = 40
3. Checkpoints are saved every 2000 optimizer steps.
4. Important uncertain/reconstructed hyperparameters are recorded in:
   - W&B / CSV logger hyperparameters
   - <run_dir>/trial_metadata.yaml
   - every Lightning checkpoint under "stage1_trial_metadata"
"""

from __future__ import annotations

import argparse
import math
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

import torch
import torch.distributed as dist
import torch_npu
import torch.multiprocessing as mp

mp.set_sharing_strategy("file_system")

# Must be imported before pytorch_lightning in the current Ascend environment.
from torch_npu.contrib import transfer_to_npu


def _fake_cuda_device_capability(device=None):
    return (0, 0)


torch.cuda.get_device_capability = _fake_cuda_device_capability

if hasattr(torch, "npu"):
    torch.npu.get_device_capability = _fake_cuda_device_capability


import pytorch_lightning as pl
import transformers
import yaml
from pytorch_lightning.callbacks import (
    Callback,
    LearningRateMonitor,
    ModelCheckpoint,
)
from pytorch_lightning.loggers import CSVLogger, WandbLogger
from pytorch_lightning.strategies import DDPStrategy
from lightning_fabric.utilities.distributed import (
    _distributed_is_initialized,
    _init_dist_connection,
)
from lightning_fabric.utilities.seed import reset_seed
from torch.utils.data import DataLoader

from Model.material_Q_former_stage1 import MatterChatStage1
from material_dataset.MT_dataset_stage_1 import (
    MT_Dataset_stage_1,
    Stage1MACEGraphDataset,
    Stage1GraphDataset,
    collate_stage1_graph,
)
from util_com.optimizer_custom import LinearWarmupCosineLRScheduler
from util_com.training_monitor import TrainingMonitorCallback


# ============================================================
# Distributed strategy
# ============================================================

class AscendHCCLDDPStrategy(DDPStrategy):
    """
    PyTorch Lightning 2.6 + torch>=2.3 normally initializes the process group
    with ``device_id=self.root_device``.

    Because this project uses ``accelerator="gpu"`` together with
    ``torch_npu.contrib.transfer_to_npu``, Lightning's root_device is still
    represented as ``cuda:<local_rank>``. Passing that CUDA device into an
    HCCL process group causes the first Lightning barrier to try allocating a
    CUDA tensor and fail with:

        NotImplementedError: aten::empty.memory_format ... CUDA backend

    For Ascend we therefore:
      1. explicitly select the NPU for this local rank;
      2. initialize HCCL WITHOUT Lightning's CUDA device_id;
      3. implement barrier with an HCCL all_reduce on a tiny NPU tensor.

    Model communication (DDP, Stage-1 all_gather, sync_dist logging) still
    uses HCCL normally.
    """

    def setup_distributed(self) -> None:
        reset_seed()
        self.set_world_ranks()

        self._process_group_backend = "hccl"

        # Select the real Ascend device before HCCL initialization.
        torch.npu.set_device(self.local_rank)

        assert self.cluster_environment is not None

        # IMPORTANT:
        # Do NOT pass device_id=self.root_device here.
        # Lightning's root_device is CUDA because accelerator="gpu".
        _init_dist_connection(
            self.cluster_environment,
            self._process_group_backend,
            timeout=self._timeout,
        )

    def barrier(self, *args, **kwargs) -> None:
        if not _distributed_is_initialized():
            return

        torch.npu.set_device(self.local_rank)

        # Avoid ProcessGroupHCCL.barrier() choosing the CUDA device recorded by
        # Lightning. A one-element NPU all_reduce is a valid synchronization
        # point and allocates only a few bytes.
        sync_tensor = torch.ones(
            1,
            dtype=torch.int32,
            device=f"npu:{self.local_rank}",
        )
        dist.all_reduce(
            sync_tensor,
            op=dist.ReduceOp.SUM,
        )


def build_strategy(cfg):
    devices = int(cfg.get("devices", 4))

    if devices <= 1:
        return "auto"

    return AscendHCCLDDPStrategy(
        process_group_backend="hccl",

        # Q-Former contains multiple branches. Keep True for the first
        # reconstruction experiments; change only after confirming all
        # trainable parameters participate in every forward pass.
        find_unused_parameters=cfg.get("find_unused_parameters", True),
    )


# ============================================================
# Trial metadata
# ============================================================

def _safe_float_for_name(x) -> str:
    """Compact filename-safe float string."""
    s = f"{float(x):.6g}"
    return s.replace("-", "m").replace("+", "").replace(".", "p")


def build_run_name(cfg) -> str:
    """
    Use an explicit run_name when provided.
    Otherwise generate a concise name from the most important uncertain
    Stage-1 hyperparameters so multiple trials do not overwrite each other.
    """
    explicit = cfg.get("run_name")
    if explicit:
        return str(explicit)

    temp = _safe_float_for_name(cfg.get("temperature", 0.07))
    emb = int(cfg.get("embed_dim", 256))
    txt = int(cfg.get("max_txt_len", 64))
    warm = int(cfg.get("warmup_steps", 0))
    minlr = _safe_float_for_name(cfg.get("min_lr", 1e-5))
    seed = int(cfg.get("seed", 23))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    encoder_type = cfg.get("encoder_type","chgnet")
    return (
        f"s1_encoder{encoder_type}_temp{temp}_emb{emb}_txt{txt}_"
        f"warm{warm}_minlr{minlr}_seed{seed}_{stamp}"
    )


def build_trial_metadata(
    cfg: dict,
    dataset_size: int,
    run_name: str,
    run_dir: str,
    per_device_batch_size: int,
) -> Dict[str, Any]:
    """
    Store a compact set of settings that matter most for comparing Stage-1
    reconstruction trials.

    We explicitly separate:
      - paper/convention settings we currently treat as fixed;
      - uncertain/reconstructed parameters that we expect to sweep.
    """
    devices = int(cfg.get("devices", 4))
    num_nodes = int(cfg.get("num_nodes", 1))
    world_size = devices * num_nodes
    grad_accum = int(cfg.get("grad_accum", 1))

    # With grad_accum=1 this equals the configured global batch size for all
    # full batches. The last batch of an epoch may be smaller.
    effective_global_batch_size = (
        per_device_batch_size * world_size * grad_accum
    )

    # Approximate optimizer steps per epoch. Lightning/DistributedSampler can
    # pad by at most a few samples to equalize ranks.
    steps_per_epoch = math.ceil(dataset_size / effective_global_batch_size)
    total_optimizer_steps_est = steps_per_epoch * int(cfg["epochs"])

    metadata = {
        # ----------------------------------------------------
        # Trial identity
        # ----------------------------------------------------
        "run_name": run_name,
        "run_dir": run_dir,
        "implementation": "MatterChat Stage-1 reconstruction",
        "encoder": cfg.get("encoder_type","chgnet"),
        # ----------------------------------------------------
        # Important uncertain / reconstructed parameters
        # These are the main parameters to compare across trials.
        # ----------------------------------------------------
        "trial_material_width": int(
            cfg.get("material_width", 64)
        ),
        "trial_embed_dim": int(
            cfg.get("embed_dim", 256)
        ),
        "trial_max_txt_len": int(
            cfg.get("max_txt_len", 64)
        ),
        "trial_temperature_init": float(
            cfg.get("temperature", 0.07)
        ),
        "trial_min_lr": float(
            cfg.get("min_lr", 1e-5)
        ),
        "trial_warmup_steps": int(
            cfg.get("warmup_steps", 0)
        ),
        "trial_adamw_beta1": float(
            cfg.get("betas", [0.9, 0.999])[0]
        ),
        "trial_adamw_beta2": float(
            cfg.get("betas", [0.9, 0.999])[1]
        ),
        "trial_seed": int(
            cfg.get("seed", 23)
        ),

        # ----------------------------------------------------
        # Fixed / paper-aligned experiment conventions
        # ----------------------------------------------------
        "fixed_num_query_token": int(
            cfg.get("num_query_token", 32)
        ),
        "fixed_cross_attention_freq": int(
            cfg.get("cross_attention_freq", 2)
        ),
        "fixed_optimizer": "AdamW",
        "fixed_lr": float(cfg["lr"]),
        "fixed_init_lr": float(
            cfg.get("init_lr", cfg["lr"])
        ),
        "fixed_warmup_start_lr": float(
            cfg.get("warmup_start_lr", 1e-6)
        ),
        "fixed_weight_decay": float(
            cfg.get("weight_decay", 0.05)
        ),
        "fixed_epochs": int(cfg["epochs"]),
        "fixed_checkpoint_every_optimizer_steps": int(
            cfg.get("checkpoint_every_n_steps", 2000)
        ),
        "fixed_grad_accum": grad_accum,

        # ----------------------------------------------------
        # Actual distributed batch semantics
        # ----------------------------------------------------
        "devices": devices,
        "num_nodes": num_nodes,
        "world_size": world_size,
        "batch_size_per_device": per_device_batch_size,
        "effective_global_batch_size": effective_global_batch_size,
        "drop_last": bool(cfg.get("drop_last", False)),
        "dataset_size": int(dataset_size),
        "steps_per_epoch_est": int(steps_per_epoch),
        "total_optimizer_steps_est": int(total_optimizer_steps_est),

        # ----------------------------------------------------
        # Other useful reproducibility context
        # ----------------------------------------------------
        "precision": str(
            cfg.get("precision", "16-mixed")
        ),
        "text_backbone": "bert-base-uncased",
        "stage1_losses": "GTC+GTM+GTG",
        "graph_encoder_frozen": True,
        "llm_attached_in_stage1": False,

        # Environment versions
        "torch_version": str(torch.__version__),
        "torch_npu_version": str(
            getattr(torch_npu, "__version__", "unknown")
        ),
        "pytorch_lightning_version": str(pl.__version__),
        "transformers_version": str(transformers.__version__),
    }

    return metadata


class TrialMetadataCallback(Callback):
    """
    Save the compact trial metadata locally and mirror it to all configured
    Lightning loggers after distributed initialization is complete.
    """

    def __init__(self, metadata: Dict[str, Any], run_dir: str):
        super().__init__()
        self.metadata = metadata
        self.run_dir = run_dir

    def on_fit_start(self, trainer, pl_module):
        if not trainer.is_global_zero:
            return

        os.makedirs(self.run_dir, exist_ok=True)

        metadata_path = os.path.join(
            self.run_dir,
            "trial_metadata.yaml",
        )

        with open(metadata_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(
                self.metadata,
                f,
                sort_keys=False,
                allow_unicode=True,
            )

        # Log exactly the same compact metadata to CSVLogger / W&B.
        for logger in trainer.loggers:
            try:
                logger.log_hyperparams(self.metadata)
            except Exception as exc:
                print(
                    f"[WARN] Failed to log trial metadata "
                    f"to {type(logger).__name__}: {exc}",
                    flush=True,
                )

        print("\n" + "=" * 80)
        print("Stage-1 trial metadata")
        print("=" * 80)

        important_keys = [
            "run_name",
            "dataset_size",
            "effective_global_batch_size",
            "batch_size_per_device",
            "world_size",
            "fixed_grad_accum",
            "fixed_epochs",
            "fixed_checkpoint_every_optimizer_steps",
            "trial_embed_dim",
            "trial_max_txt_len",
            "trial_temperature_init",
            "trial_warmup_steps",
            "trial_min_lr",
            "trial_adamw_beta1",
            "trial_adamw_beta2",
            "trial_seed",
            "steps_per_epoch_est",
            "total_optimizer_steps_est",
        ]

        for key in important_keys:
            print(f"{key:42s}: {self.metadata[key]}")

        print(f"metadata_path{'':29s}: {metadata_path}")
        print("=" * 80 + "\n")


# ============================================================
# Lightning module
# ============================================================

class Stage1LightningModule(pl.LightningModule):
    def __init__(
        self,
        model,
        lr,
        weight_decay,
        betas,
        max_steps,
        min_lr,
        init_lr,
        warmup_steps,
        warmup_start_lr,
        trial_metadata=None,
    ):
        super().__init__()

        self.model = model
        self.lr = lr
        self.weight_decay = weight_decay
        self.betas = tuple(betas)
        self.max_steps = max_steps
        self.min_lr = min_lr
        self.init_lr = init_lr
        self.warmup_steps = warmup_steps
        self.warmup_start_lr = warmup_start_lr
        self.trial_metadata = trial_metadata or {}

        # Do not serialize the full model in hparams.
        self.save_hyperparameters(
            ignore=["model"]
        )

    def training_step(self, batch, batch_idx):
        out = self.model(batch)
        batch_size = len(batch["text_input"])

        for key in (
            "loss",
            "loss_gtc",
            "loss_gtm",
            "loss_gtg",
            "temperature",
        ):
            self.log(
                f"train_{key}",
                out[key],
                prog_bar=(key == "loss"),
                logger=True,
                on_step=True,
                on_epoch=True,
                sync_dist=True,
                batch_size=batch_size,
            )

        return out["loss"]
    def validation_step(self, batch, batch_idx):
        out = self.model(batch)

        batch_size = len(batch["text_input"])

        for key in (
            "loss",
            "loss_gtc",
            "loss_gtm",
            "loss_gtg",
            "temperature",
        ):
            self.log(
                f"val_{key}",
                out[key],
                prog_bar=(key == "loss"),
                logger=True,

                # validation 不需要每 step 都刷 W&B
                on_step=False,
                on_epoch=True,

                # 多卡验证时汇总各 rank
                sync_dist=True,

                batch_size=batch_size,
            )

        return out["loss"]
    def configure_optimizers(self):
        params = [
            p
            for p in self.model.parameters()
            if p.requires_grad
        ]

        optimizer = torch.optim.AdamW(
            params,
            lr=self.lr,
            weight_decay=self.weight_decay,
            betas=self.betas,
        )

        scheduler = LinearWarmupCosineLRScheduler(
            optimizer=optimizer,
            max_steps=self.max_steps,
            min_lr=self.min_lr,
            init_lr=self.init_lr,
            warmup_steps=self.warmup_steps,
            warmup_start_lr=self.warmup_start_lr,
        )


        # return [optimizer], [scheduler]
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,

                # IMPORTANT
                "interval": "step",
                "frequency": 1,
                "name": "learning_rate",
            },
        }

    def lr_scheduler_step(self, scheduler, metric=None):
        scheduler.step(
            self.current_epoch,
            self.global_step,
        )

    def transfer_batch_to_device(
        self,
        batch,
        device,
        dataloader_idx,
    ):
        # Structures and strings remain Python objects; the frozen encoder/model
        # place generated tensors on the module device internally.
        return batch

    def on_save_checkpoint(self, checkpoint):
        """
        Every .ckpt carries the important trial settings, so a checkpoint can
        still be interpreted even if the external YAML/W&B run is unavailable.
        """
        checkpoint["stage1_trial_metadata"] = self.trial_metadata
        # state_dict = checkpoint[
        #         "state_dict"
        #     ]

        # keep_prefixes = (
        #     "model.query_tokens",
        #     "model.Qformer.",
        #     "model.llm_proj.",
        # )

        # checkpoint["state_dict"] = {
        #     k: v
        #     for k, v in state_dict.items()
        #     if (
        #         k == "model.query_tokens"
        #         or k.startswith(
        #             "model.Qformer."
        #         )
        #         or k.startswith(
        #             "model.llm_proj."
        #         )
        #     )
        # }
    def on_train_start(self):
        if self.global_rank == 0:
            print("\n===== Parameter devices =====")

            shown = 0
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    print(
                        f"{name:80s} "
                        f"device={param.device} "
                        f"dtype={param.dtype}"
                    )
                    shown += 1

                    if shown >= 20:
                        break

            print("=============================\n")
# ============================================================
# Loggers
# ============================================================

def build_logger(cfg, run_dir, run_name):
    """
    Always save CSV metrics locally; optionally mirror them to W&B.
    Each trial gets an independent run directory.
    """
    log_dir = os.path.join(run_dir, "logs")

    loggers = [
        CSVLogger(
            save_dir=log_dir,
            name="csv",
        )
    ]

    wcfg = cfg.get("wandb", {})

    if wcfg.get("enabled", False):
        wandb_logger = WandbLogger(
            project=wcfg.get(
                "project",
                "MatterChat-Stage1",
            ),
            name=wcfg.get(
                "name",
                run_name,
            ),
            entity=wcfg.get("entity"),
            group=wcfg.get(
                "group",
                "stage1_reconstruction_trials",
            ),
            tags=wcfg.get(
                "tags",
                ["stage1", "reconstruction"],
            ),
            save_dir=log_dir,
            offline=wcfg.get(
                "offline",
                False,
            ),
            log_model=wcfg.get(
                "log_model",
                False,
            ),
        )

        loggers.append(wandb_logger)

    return loggers


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="config/train_stage1.yaml",
    )

    args = parser.parse_args()

    with open(
        args.config,
        "r",
        encoding="utf-8",
    ) as f:
        cfg = yaml.safe_load(f)

    # --------------------------------------------------------
    # Fixed experiment convention:
    # global batch 160 in one optimizer step.
    # --------------------------------------------------------
    devices = int(cfg.get("devices", 4))
    num_nodes = int(cfg.get("num_nodes", 1))
    world_size = devices * num_nodes

    grad_accum = int(
        cfg.get("grad_accum", 1)
    )

    if grad_accum != 1:
        raise ValueError(
            "This Stage-1 setup is defined to run the full "
            "global batch in one optimizer step. "
            f"Expected grad_accum=1, got {grad_accum}."
        )


    per_device_batch_size = int(cfg.get("batch_size", 160))

    # --------------------------------------------------------
    # Seed
    # --------------------------------------------------------
    seed = int(cfg.get("seed", 23))

    pl.seed_everything(
        seed,
        workers=True,
    )
    
    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------
    encoder_type = cfg.get("encoder_type","chgnet")

    model = MatterChatStage1(
        num_query_token=cfg.get(
            "num_query_token",
            32,
        ),
        encoder_type=encoder_type,
        cross_attention_freq=cfg.get(
            "cross_attention_freq",
            2,
        ),
        embed_dim=cfg.get(
            "embed_dim",
            256,
        ),
        max_txt_len=cfg.get(
            "max_txt_len",
            64,
        ),
        temperature=cfg.get(
            "temperature",
            0.07,
        ),
        encoder_path=cfg.get("encoder_path","/workspace/MatterChat_code_completed/Model/chgnet_lib/pretrained/e30f77s348m32.pth.tar")
    )


    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------
    train_data_path = cfg.get(
        "train_data_path",
        cfg.get("data_path"),
    )

    val_data_path = cfg.get(
        "val_data_path"
    )

    if val_data_path is None:
        raise ValueError(
            "val_data_path must be provided for "
            "Stage-1 validation."
        )

    if encoder_type == "chgnet":

        train_dataset = Stage1GraphDataset(MT_Dataset_stage_1(
            train_data_path,
            seed=seed,
            limit=cfg.get("limit_materials"),
        ))

        val_dataset = Stage1GraphDataset(MT_Dataset_stage_1(
            val_data_path,
            seed=seed,
            limit=cfg.get("limit_val_materials"),
        ))
    else:
        mace_graph_kwargs = model.material_encoder.graph_builder_kwargs()
        train_dataset = Stage1MACEGraphDataset(
            MT_Dataset_stage_1(
                train_data_path,
                seed=seed,
                limit=cfg.get("limit_materials"),
            ),
            **mace_graph_kwargs,
        )

        val_dataset = Stage1MACEGraphDataset(
            MT_Dataset_stage_1(
                val_data_path,
                seed=seed,
                limit=cfg.get("limit_val_materials"),
            ),
            **mace_graph_kwargs,
        )
    # drop_last=False means an epoch covers the full dataset.
    #
    # Under DDP, DistributedSampler gives every rank the same number of
    # samples (it may pad by at most a few samples), so the final local
    # batches remain equal-sized across ranks, which is important for
    # cross-rank Stage-1 gathers.
    drop_last = bool(
        cfg.get("drop_last", False)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=per_device_batch_size,
        shuffle=True,
        num_workers=cfg.get(
            "num_workers",
            1,
        ),
        collate_fn=collate_stage1_graph,
        drop_last=False,
        pin_memory=cfg.get(
            "pin_memory",
            False,
        ),
        prefetch_factor=2,
        persistent_workers=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=per_device_batch_size,
        shuffle=False,
        num_workers=cfg.get(
            "num_workers",
            1,
        ),
        collate_fn=collate_stage1_graph,
        drop_last=False,
        pin_memory=cfg.get(
            "pin_memory",
            False,
        ),
        prefetch_factor=1,
        persistent_workers=True
    )
    # --------------------------------------------------------
    # Separate each trial into its own directory.
    # --------------------------------------------------------
    run_name = build_run_name(cfg)

    base_output_dir = cfg["output_dir"]
    run_dir = os.path.join(
        base_output_dir,
        run_name,
    )

    os.makedirs(
        run_dir,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Compact metadata for trial comparison.
    # --------------------------------------------------------
    trial_metadata = build_trial_metadata(
        cfg=cfg,
        dataset_size=len(train_dataset),
        run_name=run_name,
        run_dir=run_dir,
        per_device_batch_size=per_device_batch_size,
    )

    # --------------------------------------------------------
    # Lightning module
    # --------------------------------------------------------
    module = Stage1LightningModule(
        model=model,
        lr=cfg["lr"],
        weight_decay=cfg.get(
            "weight_decay",
            0.05,
        ),
        betas=cfg.get(
            "betas",
            [0.9, 0.999],
        ),
        max_steps=trial_metadata["total_optimizer_steps_est"],
        min_lr=cfg.get(
            "min_lr",
            1e-5,
        ),
        init_lr=cfg.get(
            "init_lr",
            cfg["lr"],
        ),
        warmup_steps=cfg.get(
            "warmup_steps",
            0,
        ),
        warmup_start_lr=cfg.get(
            "warmup_start_lr",
            1e-6,
        ),
        trial_metadata=trial_metadata,
    )

    # --------------------------------------------------------
    # Checkpoints
    #
    # every_n_train_steps uses Lightning's global_step, i.e.
    # optimizer steps. With grad_accum=1, this is one global
    # batch (=160 for all full batches) per step.
    # --------------------------------------------------------
    checkpoint_every_n_steps = int(
        cfg.get(
            "checkpoint_every_n_steps",
            2000,
        )
    )

    callbacks = [
        ModelCheckpoint(
            dirpath=run_dir,
            filename=(
                "stage1-epoch{epoch:02d}-"
                "step{step:07d}"
            ),
            every_n_train_steps=checkpoint_every_n_steps,
            save_top_k=-1,
            save_last=True,
        ),

        # Also preserve an epoch-end snapshot.
        ModelCheckpoint(
            dirpath=run_dir,
            filename="stage1-epoch{epoch:02d}",
            every_n_epochs=1,
            save_top_k=-1,
        ),

        LearningRateMonitor(
            logging_interval="step"
        ),

        TrialMetadataCallback(
            metadata=trial_metadata,
            run_dir=run_dir,
        ),
    ]

    monitor_cfg = cfg.get(
        "monitor",
        {},
    )

    callbacks.append(
        TrainingMonitorCallback(
            output_dir=run_dir,
            status_every_n_steps=monitor_cfg.get(
                "status_every_n_steps",
                cfg.get(
                    "log_every_n_steps",
                    10,
                ),
            ),
            npu_smi_enabled=monitor_cfg.get(
                "npu_smi_enabled",
                True,
            ),
            npu_smi_every_n_steps=monitor_cfg.get(
                "npu_smi_every_n_steps",
                50,
            ),
            npu_smi_global_zero_only=monitor_cfg.get(
                "npu_smi_global_zero_only",
                True,
            ),
            npu_smi_timeout=monitor_cfg.get(
                "npu_smi_timeout",
                15,
            ),
        )
    )

    # --------------------------------------------------------
    # Loggers
    # --------------------------------------------------------
    loggers = build_logger(
        cfg,
        run_dir,
        run_name,
    )

    # --------------------------------------------------------
    # Trainer
    # --------------------------------------------------------
    trainer = pl.Trainer(
        max_epochs=cfg["epochs"],

        accelerator=cfg.get(
            "accelerator",
            "gpu",
        ),

        devices=devices,
        num_nodes=num_nodes,

        # Use the explicit HCCL strategy builder rather than a plain "ddp"
        # string so Ascend backend and find_unused_parameters are controlled.
        strategy=build_strategy(cfg),

        precision=cfg.get(
            "precision",
            "16-mixed",
        ),

        # Direct global batch 160; no gradient accumulation.
        accumulate_grad_batches=grad_accum,

        logger=loggers,
        callbacks=callbacks,

        log_every_n_steps=cfg.get(
            "log_every_n_steps",
            10,
        ),

        # Lightning injects DistributedSampler for DDP.
        use_distributed_sampler=True,
    )

    trainer.fit(
        module,
        train_dataloaders=train_loader,
        val_dataloaders=val_loader,
        ckpt_path=cfg.get(
            "resume_ckpt"
        ),
    )

if __name__ == "__main__":
    main()
