#!/usr/bin/env python
"""MatterChat Stage-2 training with:

1) Full validation BEFORE the first optimizer update:
       initial_val_loss / initial_val_ppl

2) Epoch validation:
       token-weighted train_loss_epoch / val_loss

3) Ascend training telemetry:
       MFU, achieved TFLOP/s, optimizer-step time,
       samples/s, LLM tokens/s, NPU memory and npu-smi snapshots.

Important:
- Structure -> CrystalGraph conversion is moved into DataLoader workers through
  Stage2GraphCollator. The training process receives CrystalGraph objects only.
- Frozen CHGNet executes ONE batched model_embedding.py forward per micro-batch
  and returns the final-convolution atom embeddings used by MatterChat.
- MFU is measured over a COMPLETE optimizer step and supports gradient
  accumulation (e.g. grad_accum=16).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from datetime import datetime
from typing import Any, Dict

import torch
import torch.distributed as dist
import torch_npu

from tqdm import tqdm

# Must be imported before Lightning in the current Ascend environment.
from torch_npu.contrib import transfer_to_npu  # noqa: F401


def _fake_cuda_device_capability(device=None):
    return (0, 0)


torch.cuda.get_device_capability = _fake_cuda_device_capability
if hasattr(torch, "npu"):
    torch.npu.get_device_capability = _fake_cuda_device_capability

import pytorch_lightning as pl
import yaml
from lightning_fabric.utilities.distributed import (
    _distributed_is_initialized,
    _init_dist_connection,
)
from lightning_fabric.utilities.seed import reset_seed
from pytorch_lightning.callbacks import (
    Callback,
    LearningRateMonitor,
    ModelCheckpoint,
    TQDMProgressBar,
)
from pytorch_lightning.loggers import CSVLogger, WandbLogger
from pytorch_lightning.strategies import DDPStrategy
from torch.utils.data import DataLoader

try:
    from torch.utils.flop_counter import FlopCounterMode
except Exception:
    FlopCounterMode = None

from Model.checkpoint_utils import load_stage1_bridge_into_stage2
from Model.material_Q_Former_LLM_complete_train import (
    Blip2MistralInstructTrain,
)
from material_dataset.MT_dataset_stage_2 import (
    MT_Dataset_stage_2,
    Stage2GraphCollator,
    Stage2MACEGraphCollator
)
from util_com.optimizer_custom import LinearWarmupCosineLRScheduler
from util_com.training_monitor import TrainingMonitorCallback


# ============================================================================
# Ascend/HCCL strategy
# ============================================================================


class AscendHCCLDDPStrategy(DDPStrategy):
    """DDP strategy for Ascend when the job is launched externally by torchrun.

    The important rule is that torchrun is the source of truth for rendezvous
    and rank metadata.  We deliberately do NOT call Lightning/Fabric's
    ``_init_dist_connection`` here because it rewrites MASTER_ADDR/MASTER_PORT
    from the detected ClusterEnvironment before calling init_process_group.
    The minimal two-node HCCL test for this environment succeeds with the
    torchrun-provided env:// settings, so Stage-2 uses that exact path too.
    """

    @staticmethod
    def _env_int(name: str) -> int:
        value = os.environ.get(name)
        if value is None:
            raise RuntimeError(
                f"{name} is not set. Multi-node Stage-2 must be launched with torchrun."
            )
        return int(value)

    def _npu_local_rank(self) -> int:
        return int(os.environ.get("LOCAL_RANK", self.local_rank))

    def setup_distributed(self) -> None:
        reset_seed()
        self._process_group_backend = "hccl"

        assert self.cluster_environment is not None

        # torchrun is authoritative. Do not let Lightning rewrite these values.
        env_rank = self._env_int("RANK")
        env_world_size = self._env_int("WORLD_SIZE")
        env_local_rank = self._env_int("LOCAL_RANK")
        master_addr = os.environ.get("MASTER_ADDR")
        master_port = os.environ.get("MASTER_PORT")

        if master_addr is None or master_port is None:
            raise RuntimeError(
                "MASTER_ADDR/MASTER_PORT are required. Launch Stage-2 with torchrun."
            )

        torch.npu.set_device(env_local_rank)

        # Print the exact distributed state before any HCCL communicator is used.
        print(
            "[DIST INIT] "
            f"host={os.uname().nodename} "
            f"rank={env_rank} local_rank={env_local_rank} "
            f"world_size={env_world_size} "
            f"master={master_addr}:{master_port} "
            f"cluster_env={type(self.cluster_environment).__name__} "
            f"external={self.cluster_environment.creates_processes_externally}",
            flush=True,
        )

        if not dist.is_initialized():
            init_kwargs = dict(
                backend="hccl",
                init_method="env://",
                rank=env_rank,
                world_size=env_world_size,
            )
            if self._timeout is not None:
                init_kwargs["timeout"] = self._timeout
            dist.init_process_group(**init_kwargs)

        # Synchronize Lightning's rank bookkeeping only after the torchrun-backed
        # process group is established. For TorchElasticEnvironment the setters
        # preserve/read the external rank metadata.
        self.set_world_ranks()

        # Fail early if Lightning bookkeeping disagrees with torchrun.
        actual_rank = dist.get_rank()
        actual_world = dist.get_world_size()
        if actual_rank != env_rank or actual_world != env_world_size:
            raise RuntimeError(
                "Distributed rank mismatch after init: "
                f"torchrun=({env_rank}/{env_world_size}), "
                f"process_group=({actual_rank}/{actual_world})"
            )

        # Reproduce the already validated test_hccl.py collective immediately.
        # If this fails, the printed environment above is enough to compare the
        # formal training process with the standalone HCCL test.
        warmup = torch.tensor(
            [float(env_rank)],
            dtype=torch.float32,
            device=f"npu:{env_local_rank}",
        )
        dist.all_reduce(warmup, op=dist.ReduceOp.SUM)
        torch.npu.synchronize()

        expected = env_world_size * (env_world_size - 1) / 2.0
        got = float(warmup.item())
        if abs(got - expected) > 1e-3:
            raise RuntimeError(
                f"HCCL warmup reduction mismatch: got={got}, expected={expected}"
            )

        if env_rank == 0:
            print(
                f"[DIST INIT] HCCL env:// all_reduce OK: "
                f"world_size={env_world_size}, sum={got}",
                flush=True,
            )

    def broadcast(self, obj, src: int = 0):
        """Broadcast Python objects with serialization tensors explicitly on NPU."""
        if not _distributed_is_initialized():
            return obj

        local_rank = self._npu_local_rank()
        torch.npu.set_device(local_rank)
        obj_list = [obj]
        dist.broadcast_object_list(
            obj_list,
            src=src,
            group=dist.group.WORLD,
            device=torch.device(f"npu:{local_rank}"),
        )
        return obj_list[0]

    def barrier(self, *args, **kwargs) -> None:
        if not _distributed_is_initialized():
            return

        local_rank = self._npu_local_rank()
        torch.npu.set_device(local_rank)
        sync_tensor = torch.ones(
            1,
            dtype=torch.int32,
            device=f"npu:{local_rank}",
        )
        dist.all_reduce(sync_tensor, op=dist.ReduceOp.SUM)


def build_strategy(cfg: dict):
    devices = int(cfg.get("devices", 1))
    num_nodes = int(cfg.get("num_nodes", 1))

    if devices * num_nodes <= 1:
        return "auto"

    return AscendHCCLDDPStrategy(
        process_group_backend="hccl",
        find_unused_parameters=cfg.get(
            "find_unused_parameters",
            True,
        ),
    )


# ============================================================================
# Utilities
# ============================================================================


def pad_embeddings(embeddings, device):
    """Pad List[[N_i, D]] -> List[[max_N, D]] plus masks.

    The released Stage-2 model expects list[tensor], then stacks internally.
    """

    if not embeddings:
        raise ValueError("No valid CHGNet embeddings in batch")

    max_len = max(x.size(0) for x in embeddings)
    width = embeddings[0].size(-1)
    dtype = embeddings[0].dtype

    out = torch.zeros(
        (len(embeddings), max_len, width),
        device=device,
        dtype=dtype,
    )
    mask = torch.zeros(
        (len(embeddings), max_len),
        device=device,
        dtype=torch.long,
    )

    for i, x in enumerate(embeddings):
        x = x.to(device)
        out[i, : x.size(0)] = x
        mask[i, : x.size(0)] = 1

    return list(out.unbind(0)), list(mask.unbind(0))


def _module_npu_device(pl_module) -> torch.device:
    """Get the actual device from a real parameter, avoiding CUDA shim labels."""

    return next(pl_module.model.parameters()).device


def _dist_ready() -> bool:
    return dist.is_available() and dist.is_initialized()


def build_run_name(cfg: dict) -> str:
    inherited = os.environ.get("MATTERCHAT_RUN_NAME")
    if inherited:
        return inherited

    explicit = cfg.get("run_name")
    if explicit:
        return str(explicit)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    seed = int(cfg.get("seed", 23))
    return f"stage2_seed{seed}_{stamp}"


def build_loggers(cfg: dict, run_dir: str, run_name: str):
    log_dir = os.path.join(run_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)

    loggers = [
        CSVLogger(
            save_dir=log_dir,
            name="csv",
        )
    ]

    wcfg = cfg.get("wandb", {})
    if wcfg.get("enabled", False):
        loggers.append(
            WandbLogger(
                project=wcfg.get(
                    "project",
                    "MatterChat-Stage2",
                ),
                name=wcfg.get("name", run_name),
                entity=wcfg.get("entity"),
                group=wcfg.get(
                    "group",
                    "stage2_reconstruction",
                ),
                tags=wcfg.get(
                    "tags",
                    ["stage2", "MatterChat", "ascend910c"],
                ),
                save_dir=log_dir,
                offline=wcfg.get("offline", False),
                log_model=wcfg.get("log_model", False),
            )
        )

    return loggers


# ============================================================================
# Lightning module
# ============================================================================


class MaterialLightningModule(pl.LightningModule):
    """Stage-2 wrapper keeping checkpoint keys under model.*."""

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
        warmup_start_lr=1e-6,
    ):
        super().__init__()

        self.model = model
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.betas = tuple(betas)
        self.max_steps = int(max_steps)
        self.min_lr = float(min_lr)
        self.init_lr = float(init_lr)
        self.warmup_steps = int(warmup_steps)
        self.warmup_start_lr = float(warmup_start_lr)

        self.save_hyperparameters(ignore=["model"])

    def forward(
        self,
        batch,
        embedding_list,
        embedding_mask,
    ):
        return self.model(
            batch,
            embedding_list,
            embedding_mask,
            self.device,
        )

    @torch.no_grad()
    def _prepare_batch(self, batch):
        """Run one batched CHGNet embedding forward on worker-built graphs.

        DataLoader workers have already converted pymatgen Structures to
        CrystalGraph objects. Here we only:
          1. move every graph tensor to the material encoder device;
          2. run model_embedding.py CHGNet once for the whole local micro-batch;
          3. split the concatenated final-conv atom embeddings by graph;
          4. pad them for Q-Former.

        This deliberately bypasses predict_graph(list), whose released helper
        incorrectly calls ``graph.to(...)`` on a Python list.
        """

        graphs = batch.get("graph")
        if graphs is None:
            raise KeyError(
                "Stage-2 batch has no 'graph' key. "
                "Use Stage2GraphCollator as the DataLoader collate_fn."
            )
        if not graphs:
            raise RuntimeError("Empty CrystalGraph batch")

        encoder = self.model.material_encoder
        encoder_device = next(encoder.parameters()).device
        embeddings = encoder.encode_graphs(graphs)
        # # Counts must be captured before batching/splitting.
        # atom_counts = [
        #     int(graph.atomic_number.shape[0])
        #     for graph in graphs
        # ]

        # # CrystalGraph.to() moves all graph tensors. The CPU-heavy pymatgen
        # # neighbor/line-graph construction has already happened in workers.
        # graphs = [
        #     graph.to(encoder_device)
        #     for graph in graphs
        # ]

        # # IMPORTANT:
        # # model_embedding.py forward() returns one concatenated Tensor
        # # [sum_atoms, material_width] AFTER the final atom-conv layer.
        # # This is the semantic embedding used by MatterChat, unlike the
        # # standard model.py prediction["atom_fea"] pre-final-conv feature.
        # atom_features = encoder(
        #     graphs,
        #     task="e",
        #     return_atom_feas=False,
        #     return_crystal_feas=False,
        # )

        # if not torch.is_tensor(atom_features):
        #     raise RuntimeError(
        #         "Expected model_embedding.py CHGNet forward() to return a "
        #         f"Tensor, got {type(atom_features)}"
        #     )

        # if atom_features.ndim != 2:
        #     raise RuntimeError(
        #         "Expected CHGNet atom embedding [sum_atoms, D], got "
        #         f"shape={tuple(atom_features.shape)}"
        #     )

        # expected_atoms = sum(atom_counts)
        # if int(atom_features.shape[0]) != expected_atoms:
        #     raise RuntimeError(
        #         "CHGNet output/input atom-count mismatch: "
        #         f"output={atom_features.shape[0]}, "
        #         f"expected={expected_atoms}, counts={atom_counts}"
        #     )

        # embeddings = list(
        #     torch.split(
        #         atom_features,
        #         atom_counts,
        #         dim=0,
        #     )
        # )

        padded, masks = pad_embeddings(
            embeddings,
            encoder_device,
        )

        return batch, padded, masks

    def _shared_step(self, batch):
        batch, padded, masks = self._prepare_batch(batch)
        out = self.forward(batch, padded, masks)
        return batch, out

    def on_before_optimizer_step(
        self,
        optimizer,
    ):
        grads = [
            p.grad
            for p in self.model.parameters()
            if p.requires_grad
            and p.grad is not None
        ]

        norms = [
            g.detach().float().norm(2)
            for g in grads
        ]

        total_norm = torch.stack(
            norms
        ).norm(2)

        self.log(
            "train/grad_norm",
            total_norm,
            on_step=True,
            on_epoch=False,
            prog_bar=False,
            logger=True,
            sync_dist=False)
    
    def training_step(self, batch, batch_idx):
        batch, out = self._shared_step(batch)

        loss = out["loss"]
        n_target_tokens = int(
            out["num_target_tokens"]
        )
        n_llm_tokens = int(
            out["num_llm_tokens"]
        )

        # HF CausalLM loss is a mean over valid answer tokens.
        # Setting batch_size=n_target_tokens makes epoch aggregation token-weighted.
        self.log(
            "train_loss",
            loss,
            prog_bar=True,
            logger=True,
            on_step=True,
            on_epoch=True,
            sync_dist=False,
            batch_size=max(n_target_tokens, 1),
        )

        # Keep these in the training_step output for the MFU callback.
        return {
            "loss": loss,
            "num_target_tokens": n_target_tokens,
            "num_llm_tokens": n_llm_tokens,
            "num_examples": len(batch["text_input"]),
        }

    def validation_step(self, batch, batch_idx):
        batch, out = self._shared_step(batch)

        loss = out["loss"]
        n_target_tokens = int(
            out["num_target_tokens"]
        )

        self.log(
            "val_loss",
            loss,
            prog_bar=True,
            logger=True,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=max(n_target_tokens, 1),
        )

        return {
            "loss": loss,
            "num_target_tokens": n_target_tokens,
            "num_examples": len(batch["text_input"]),
        }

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
        # CrystalGraph is a Python container whose tensors are moved explicitly
        # in _prepare_batch(). Avoid Lightning recursively touching custom objects.
        return batch


# ============================================================================
# Step 1: full validation before first optimizer update
# ============================================================================


class InitialValidationCallback(Callback):
    """Compute a full token-weighted validation loss at global_step == 0."""

    def __init__(
        self,
        output_dir: str,
        enabled: bool = True,
    ):
        super().__init__()
        self.output_dir = output_dir
        self.enabled = bool(enabled)
        self._finished = False

    @torch.no_grad()
    def on_train_start(self, trainer, pl_module):
        if not self.enabled or self._finished:
            return

        if int(trainer.global_step) != 0:
            # On resume we do not call this a pre-training baseline.
            if trainer.is_global_zero:
                print(
                    "[InitialValidation] skipped because global_step != 0 "
                    "(resumed training).",
                    flush=True,
                )
            self._finished = True
            return

        if trainer.val_dataloaders is None:
            raise RuntimeError(
                "InitialValidationCallback requires val_dataloaders."
            )

        trainer.strategy.barrier("initial_validation_start")

        if trainer.is_global_zero:
            print("\n" + "=" * 80, flush=True)
            print(
                "Initial Stage-2 validation "
                "(before first optimizer step)",
                flush=True,
            )
            print("=" * 80, flush=True)

        loaders = trainer.val_dataloaders
        if isinstance(loaders, (list, tuple)):
            if len(loaders) != 1:
                raise RuntimeError(
                    "This callback currently expects exactly one val dataloader."
                )
            loader = loaders[0]
        else:
            loader = loaders

        was_training = pl_module.training
        pl_module.eval()

        local_nll_sum = 0.0
        local_target_tokens = 0
        local_llm_tokens = 0
        local_examples = 0

        torch.npu.synchronize()
        t0 = time.perf_counter()

        # This is a manual full-validation loop executed before Lightning's
        # normal fit loop. Show one clean progress bar on global rank 0 only.
        # Other ranks still execute their validation shard, but stay silent.
        try:
            total_val_batches = len(loader)
        except TypeError:
            total_val_batches = None

        val_pbar = tqdm(
            enumerate(loader),
            total=total_val_batches,
            desc="Initial validation",
            unit="batch",
            dynamic_ncols=True,
            leave=True,
            disable=not trainer.is_global_zero,
        )

        for batch_idx, batch in val_pbar:
            batch, out = pl_module._shared_step(batch)

            loss = float(
                out["loss"].detach().float()
            )
            n_target_tokens = int(
                out["num_target_tokens"]
            )
            n_llm_tokens = int(
                out["num_llm_tokens"].detach()
            )

            local_nll_sum += loss * n_target_tokens
            local_target_tokens += n_target_tokens
            local_llm_tokens += n_llm_tokens
            local_examples += len(batch["text_input"])

            # Running loss here is rank-local and only intended as live progress
            # feedback. The final initial_val_loss below is still globally reduced
            # across all ranks and is the authoritative metric.
            if trainer.is_global_zero:
                running_loss = (
                    local_nll_sum / max(local_target_tokens, 1)
                )
                val_pbar.set_postfix(
                    loss=f"{running_loss:.4f}",
                    examples=f"{local_examples:,}",
                    target_tokens=f"{local_target_tokens:,}",
                    refresh=False,
                )

        val_pbar.close()

        torch.npu.synchronize()
        local_elapsed = time.perf_counter() - t0

        device = _module_npu_device(pl_module)

        nll = torch.tensor(
            local_nll_sum,
            dtype=torch.float32,
            device=device,
        )
        target_tokens = torch.tensor(
            float(local_target_tokens),
            dtype=torch.float32,
            device=device,
        )
        llm_tokens = torch.tensor(
            float(local_llm_tokens),
            dtype=torch.float32,
            device=device,
        )
        examples = torch.tensor(
            float(local_examples),
            dtype=torch.float32,
            device=device,
        )
        elapsed = torch.tensor(
            local_elapsed,
            dtype=torch.float32,
            device=device,
        )

        if _dist_ready():
            dist.all_reduce(nll, op=dist.ReduceOp.SUM)
            dist.all_reduce(target_tokens, op=dist.ReduceOp.SUM)
            dist.all_reduce(llm_tokens, op=dist.ReduceOp.SUM)
            dist.all_reduce(examples, op=dist.ReduceOp.SUM)
            # Overall elapsed time is gated by the slowest rank.
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)

        total_nll = float(nll.item())
        total_target_tokens = int(target_tokens.item())
        total_llm_tokens = int(llm_tokens.item())
        total_examples = int(examples.item())
        elapsed_s = float(elapsed.item())

        initial_val_loss = total_nll / max(total_target_tokens, 1)
        initial_val_ppl = (
            math.exp(initial_val_loss)
            if initial_val_loss < 50
            else float("inf")
        )

        metrics = {
            "initial_val_loss": initial_val_loss,
            "initial_val_ppl": initial_val_ppl,
            "initial_val_examples": total_examples,
            "initial_val_target_tokens": total_target_tokens,
            "initial_val_llm_tokens": total_llm_tokens,
            "initial_val_time_s": elapsed_s,
            "initial_val_examples_per_s": (
                total_examples / max(elapsed_s, 1e-9)
            ),
            "initial_val_llm_tokens_per_s": (
                total_llm_tokens / max(elapsed_s, 1e-9)
            ),
        }

        if trainer.is_global_zero:
            for logger in trainer.loggers:
                try:
                    logger.log_metrics(metrics, step=0)
                except Exception as exc:
                    print(
                        f"[WARN] initial validation logger failure: {exc}",
                        flush=True,
                    )

            os.makedirs(self.output_dir, exist_ok=True)
            output_path = os.path.join(
                self.output_dir,
                "initial_validation.json",
            )
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2)

            print(
                f"initial_val_loss              : {initial_val_loss:.6f}",
                flush=True,
            )
            print(
                f"initial_val_ppl               : {initial_val_ppl:.6f}",
                flush=True,
            )
            print(
                f"initial_val_examples          : {total_examples:,}",
                flush=True,
            )
            print(
                f"initial_val_target_tokens     : {total_target_tokens:,}",
                flush=True,
            )
            print(
                f"initial_val_llm_tokens        : {total_llm_tokens:,}",
                flush=True,
            )
            print(
                f"initial_val_time_s            : {elapsed_s:.3f}",
                flush=True,
            )
            print(
                f"initial_val_examples_per_s    : "
                f"{metrics['initial_val_examples_per_s']:.3f}",
                flush=True,
            )
            print(
                f"initial_val_llm_tokens_per_s  : "
                f"{metrics['initial_val_llm_tokens_per_s']:.3f}",
                flush=True,
            )
            print(f"saved                         : {output_path}", flush=True)
            print("=" * 80 + "\n", flush=True)

        if was_training:
            pl_module.train()

        trainer.strategy.barrier("initial_validation_end")
        self._finished = True


# ============================================================================
# Step 2: accumulation-aware MFU
# ============================================================================


class Stage2MFUCallback(Callback):
    """Periodically estimate MFU over a COMPLETE optimizer step.

    This callback is gradient-accumulation aware. For grad_accum=16, one
    measurement covers all 16 micro-batches, their backward passes,
    communication, and the final optimizer step.

    FLOP counting is enabled only on sampled optimizer steps. Each micro-batch
    gets its own FlopCounterMode context so a TorchDispatch mode does not stay
    active while Lightning is fetching the next batch.
    """

    def __init__(
        self,
        output_dir: str,
        peak_tflops_per_device: float,
        warmup_steps: int = 20,
        measure_every_n_steps: int = 50,
    ):
        super().__init__()

        if FlopCounterMode is None:
            raise RuntimeError(
                "MFU requested, but torch.utils.flop_counter."
                "FlopCounterMode is unavailable."
            )

        if peak_tflops_per_device is None:
            raise ValueError(
                "mfu.peak_tflops_per_device must be set when MFU is enabled. "
                "Use the theoretical peak for the actual 910C SKU and the "
                "training precision; do not guess it."
            )

        peak_tflops_per_device = float(peak_tflops_per_device)
        if peak_tflops_per_device <= 0:
            raise ValueError(
                "mfu.peak_tflops_per_device must be > 0"
            )

        self.output_dir = output_dir
        self.peak_tflops_per_device = peak_tflops_per_device
        self.warmup_steps = int(warmup_steps)
        self.measure_every_n_steps = int(measure_every_n_steps)

        if self.measure_every_n_steps <= 0:
            raise ValueError(
                "mfu.measure_every_n_steps must be > 0"
            )

        self._window_active = False
        self._counter = None
        self._optimizer_step_seen = False
        self._start_global_step = None
        self._start_time = None

        self._local_flops = 0.0
        self._local_samples = 0
        self._local_tokens = 0

        self._mfu_sum = 0.0
        self._mfu_count = 0

    def _should_measure(self, trainer) -> bool:
        step = int(trainer.global_step)

        if step < self.warmup_steps:
            return False

        return (
            (step - self.warmup_steps)
            % self.measure_every_n_steps
            == 0
        )

    def _enter_microbatch_counter(self, pl_module):
        self._counter = FlopCounterMode(
            mods=pl_module.model,
            display=False,
        )
        self._counter.__enter__()

    def _exit_microbatch_counter(self):
        if self._counter is None:
            return

        counter = self._counter
        counter.__exit__(None, None, None)
        self._counter = None

        self._local_flops += float(
            counter.get_total_flops()
        )

    def on_train_batch_start(
        self,
        trainer,
        pl_module,
        batch,
        batch_idx,
    ):
        if not self._window_active:
            if not self._should_measure(trainer):
                return

            self._window_active = True
            self._optimizer_step_seen = False
            self._start_global_step = int(trainer.global_step)
            self._local_flops = 0.0
            self._local_samples = 0
            self._local_tokens = 0

            torch.npu.synchronize()
            self._start_time = time.perf_counter()

        # Window is active: every micro-batch contributes work.
        self._local_samples += len(batch["text_input"])
        self._enter_microbatch_counter(pl_module)

    def on_before_optimizer_step(
        self,
        trainer,
        pl_module,
        optimizer,
    ):
        if not self._window_active:
            return

        # The final micro-batch backward is complete. Exclude optimizer ops from
        # useful model FLOPs, but keep optimizer wall time in the denominator.
        self._exit_microbatch_counter()
        self._optimizer_step_seen = True

    def on_train_batch_end(
        self,
        trainer,
        pl_module,
        outputs,
        batch,
        batch_idx,
    ):
        if not self._window_active:
            return

        # Intermediate accumulated micro-batches do not trigger
        # on_before_optimizer_step, so close their counter here.
        self._exit_microbatch_counter()

        if isinstance(outputs, dict):
            n_tokens = outputs.get("num_llm_tokens", 0)
            if torch.is_tensor(n_tokens):
                n_tokens = int(n_tokens.detach().item())
            self._local_tokens += int(n_tokens)

        # If no optimizer step occurred, accumulation is still in progress.
        if not self._optimizer_step_seen:
            return

        try:
            torch.npu.synchronize()
            elapsed_s = time.perf_counter() - self._start_time

            if self._local_flops <= 0 or elapsed_s <= 0:
                if trainer.is_global_zero:
                    print(
                        "[MFU] FLOP counter returned no useful FLOPs; "
                        "skipping measurement.",
                        flush=True,
                    )
                return

            device = _module_npu_device(pl_module)

            work = torch.tensor(
                self._local_flops / 1e12,
                dtype=torch.float32,
                device=device,
            )
            elapsed = torch.tensor(
                elapsed_s,
                dtype=torch.float32,
                device=device,
            )
            samples = torch.tensor(
                float(self._local_samples),
                dtype=torch.float32,
                device=device,
            )
            tokens = torch.tensor(
                float(self._local_tokens),
                dtype=torch.float32,
                device=device,
            )

            if _dist_ready():
                # Sum useful work/samples/tokens across the cluster.
                dist.all_reduce(work, op=dist.ReduceOp.SUM)
                dist.all_reduce(samples, op=dist.ReduceOp.SUM)
                dist.all_reduce(tokens, op=dist.ReduceOp.SUM)

                # The slowest rank gates the optimizer step.
                dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
                world_size = dist.get_world_size()
            else:
                world_size = 1

            global_work_tflop = float(work.item())
            step_time_s = float(elapsed.item())
            global_samples = float(samples.item())
            global_tokens = float(tokens.item())

            achieved_tflops = global_work_tflop / step_time_s
            cluster_peak_tflops = (
                self.peak_tflops_per_device * world_size
            )
            mfu = achieved_tflops / cluster_peak_tflops

            samples_per_s = global_samples / step_time_s
            tokens_per_s = global_tokens / step_time_s

            self._mfu_sum += mfu
            self._mfu_count += 1
            running_avg = self._mfu_sum / self._mfu_count

            # This window advances the model from start_global_step -> +1.
            measured_optimizer_step = self._start_global_step + 1

            metrics = {
                "train/mfu": mfu,
                "train/mfu_percent": mfu * 100.0,
                "train/mfu_running_avg": running_avg,
                "train/achieved_tflops_cluster": achieved_tflops,
                "train/peak_tflops_cluster": cluster_peak_tflops,
                "train/flops_per_optimizer_step_tflop": global_work_tflop,
                "train/optimizer_step_time_s": step_time_s,
                "train/samples_per_s": samples_per_s,
                "train/llm_tokens_per_s": tokens_per_s,
                "train/global_samples_per_optimizer_step": global_samples,
                "train/global_llm_tokens_per_optimizer_step": global_tokens,
            }

            if trainer.is_global_zero:
                for logger in trainer.loggers:
                    try:
                        logger.log_metrics(
                            metrics,
                            step=measured_optimizer_step,
                        )
                    except Exception as exc:
                        print(
                            f"[WARN] MFU logger failure "
                            f"({type(logger).__name__}): {exc}",
                            flush=True,
                        )

                os.makedirs(self.output_dir, exist_ok=True)
                path = os.path.join(
                    self.output_dir,
                    "mfu_metrics.jsonl",
                )

                record = {
                    "global_step": measured_optimizer_step,
                    "epoch": int(trainer.current_epoch),
                    **metrics,
                }

                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")

                print(
                    "[MFU] "
                    f"step={measured_optimizer_step} "
                    f"MFU={mfu * 100.0:.2f}% "
                    f"achieved={achieved_tflops:.2f} TFLOP/s "
                    f"step_time={step_time_s:.3f}s "
                    f"samples/s={samples_per_s:.2f} "
                    f"llm_tokens/s={tokens_per_s:.2f}",
                    flush=True,
                )

        finally:
            self._window_active = False
            self._counter = None
            self._optimizer_step_seen = False
            self._start_global_step = None
            self._start_time = None
            self._local_flops = 0.0
            self._local_samples = 0
            self._local_tokens = 0

    def on_exception(
        self,
        trainer,
        pl_module,
        exception,
    ):
        if self._counter is not None:
            try:
                self._counter.__exit__(
                    type(exception),
                    exception,
                    exception.__traceback__,
                )
            except Exception:
                pass

        self._counter = None
        self._window_active = False


# ============================================================================
# Main
# ============================================================================


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="config/train_stage2.yaml",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg.get("seed", 23))
    pl.seed_everything(seed, workers=True)

    # CrystalGraph batches contain many CPU tensors crossing worker -> trainer
    # process boundaries. file_system is more robust than file_descriptor on
    # hosts with many workers / low fd limits (and avoids ancdata exhaustion).
    sharing_strategy = cfg.get("sharing_strategy", "file_system")
    try:
        torch.multiprocessing.set_sharing_strategy(sharing_strategy)
    except Exception as exc:
        print(
            f"[WARN] could not set torch multiprocessing sharing strategy "
            f"to {sharing_strategy}: {exc}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Shared run directory
    # ------------------------------------------------------------------
    run_name = build_run_name(cfg)
    os.environ.setdefault("MATTERCHAT_RUN_NAME", run_name)

    base_output_dir = cfg["output_dir"]
    run_dir = os.path.join(base_output_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    train_data_path = cfg.get(
        "train_data_path",
        cfg.get("data_path"),
    )
    val_data_path = cfg.get("val_data_path")

    if train_data_path is None:
        raise ValueError(
            "train_data_path (or legacy data_path) must be provided"
        )

    if val_data_path is None:
        raise ValueError(
            "val_data_path must be provided for Stage-2 validation"
        )

    dataset_kwargs = dict(
        tasks=cfg.get("tasks"),
        seed=seed,
        numeric_precision=cfg.get("numeric_precision", 5),
        include_units=cfg.get("include_units", True),
    )

    train_dataset = MT_Dataset_stage_2(
        train_data_path,
        cfg.get("question_json"),
        cfg.get("answer_json"),
        cfg.get("task_mapping_pkl"),
        template_sampling=cfg.get(
            "template_sampling",
            "deterministic",
        ),
        limit_materials=cfg.get("limit_materials"),
        **dataset_kwargs,
    )

    # Validation should never use train-only reconstructed legacy artifacts.
    val_dataset = MT_Dataset_stage_2(
        val_data_path,
        None,
        None,
        None,
        template_sampling="deterministic",
        limit_materials=cfg.get("limit_val_materials"),
        **dataset_kwargs,
    )

    batch_size = int(cfg.get("batch_size", 8))
    val_batch_size = int(
        cfg.get("val_batch_size", batch_size)
    )

    num_workers = int(cfg.get("num_workers", 1))
    pin_memory = bool(cfg.get("pin_memory", False))
    persistent_workers = (
        bool(cfg.get("persistent_workers", True))
        and num_workers > 0
    )
    prefetch_factor = int(cfg.get("prefetch_factor", 2))

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    encoder_type = cfg.get("encoder_type","chgnet")
    model = Blip2MistralInstructTrain(
        llm_model=cfg["llm_model_path"],
        num_query_token=cfg.get("num_query_token", 32),
        max_txt_len=cfg.get("max_txt_len", 512),
        max_output_txt_len=cfg.get("max_output_txt_len", 1024),
        qformer_text_input=cfg.get("qformer_text_input", False),
        encoder_type=encoder_type,
        llm_type=cfg.get(
            "llm_type",
            "mistral",
        ),
        encoder_path=cfg.get(
            "encoder_path",
            "./Model/chgnet_lib/pretrained/e30f77s348m32.pth.tar",
        ),
    )

    stage1_ckpt = cfg.get("stage1_ckpt")
    if stage1_ckpt:
        load_stage1_bridge_into_stage2(
            model,
            stage1_ckpt,
        )
    if encoder_type == "chgnet":

        # Use EXACTLY the same graph cutoffs as the material encoder. The collator
        # stores only these scalars and constructs its CPU converter lazily in each
        # DataLoader worker.
        encoder_converter = model.material_encoder.graph_converter
        atom_graph_cutoff = float(
            encoder_converter.atom_graph_cutoff
        )
        bond_graph_cutoff = float(
            encoder_converter.bond_graph_cutoff
        )

        graph_collator = Stage2GraphCollator(
            atom_graph_cutoff=atom_graph_cutoff,
            bond_graph_cutoff=bond_graph_cutoff,
            on_isolated_atoms=cfg.get(
                "on_isolated_atoms",
                "error",
            ),
        )
    else:
        graph_collator = Stage2MACEGraphCollator(
        **model.material_encoder.graph_builder_kwargs()
    )
        
    # ------------------------------------------------------------------
    # DataLoaders
    # ------------------------------------------------------------------
    # IMPORTANT: collate_fn executes inside DataLoader workers when
    # num_workers > 0, so Structure -> CrystalGraph is overlapped with NPU work.
    common_loader_kwargs = dict(
        collate_fn=graph_collator,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    if num_workers > 0:
        common_loader_kwargs.update(
            persistent_workers=persistent_workers,
            prefetch_factor=prefetch_factor,
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=bool(cfg.get("drop_last", True)),
        **common_loader_kwargs,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        drop_last=False,
        **common_loader_kwargs,
    )

    devices = int(cfg.get("devices", 4))
    num_nodes = int(cfg.get("num_nodes", 1))
    world_size = devices * num_nodes
    grad_accum = int(cfg.get("grad_accum", 1))
    effective_global_batch_size = (
        batch_size * world_size * grad_accum
    )

    # Approximate optimizer steps per epoch. Lightning/DistributedSampler can
    # pad by at most a few samples to equalize ranks.
    steps_per_epoch = math.ceil(len(train_dataset) / effective_global_batch_size)
    total_optimizer_steps_est = steps_per_epoch * int(cfg.get("epochs",20))
    
    module = MaterialLightningModule(
        model=model,
        lr=cfg.get("lr", 2e-4),
        weight_decay=cfg.get("weight_decay", 0.05),
        betas=cfg.get("betas", [0.9, 0.999]),
        max_steps=total_optimizer_steps_est,
        min_lr=cfg.get("min_lr", 1e-5),
        init_lr=cfg.get("init_lr", 1e-4),
        warmup_steps=cfg.get("warmup_steps", 5000),
        warmup_start_lr=cfg.get("warmup_start_lr", 1e-6),
    )

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------
    callbacks = []

    # callbacks.append(
    #     InitialValidationCallback(
    #         output_dir=run_dir,
    #         enabled=cfg.get(
    #             "initial_validation",
    #             {},
    #         ).get("enabled", True),
    #     )
    # )

    callbacks.append(
        ModelCheckpoint(
            dirpath=run_dir,
            filename=(
                "stage2-epoch{epoch:02d}-"
                "step{step:07d}"
            ),
            every_n_train_steps=int(
                cfg.get("checkpoint_every_n_steps", 300)
            ),
            save_top_k=-1,
            save_last=True,
        )
    )

    callbacks.append(
        ModelCheckpoint(
            dirpath=run_dir,
            filename="stage2-epoch{epoch:02d}",
            every_n_epochs=1,
            save_top_k=-1,
        )
    )

    callbacks.append(
        ModelCheckpoint(
            dirpath=run_dir,
            filename=(
                "stage2-best-epoch{epoch:02d}-"
                "val_loss{val_loss:.4f}"
            ),
            monitor="val_loss",
            mode="min",
            save_top_k=int(cfg.get("save_top_k_val", 3)),
            every_n_epochs=1,
            verbose=True,
        )
    )

    callbacks.append(
        LearningRateMonitor(
            logging_interval="step"
        )
    )

    # ------------------------------------------------------------------
    # Lightning train / epoch-validation progress bar
    # ------------------------------------------------------------------
    # Do NOT add tqdm inside DataLoader workers or the graph-collator loop:
    # multiple worker processes would write competing progress bars.
    # Lightning already owns the long train/val loops, so configure its native
    # TQDMProgressBar explicitly instead.
    progress_cfg = cfg.get("progress_bar", {})
    progress_enabled = bool(
        progress_cfg.get("enabled", True)
    )

    if progress_enabled:
        callbacks.append(
            TQDMProgressBar(
                refresh_rate=max(
                    int(progress_cfg.get("refresh_rate", 10)),
                    1,
                ),
                process_position=int(
                    progress_cfg.get("process_position", 0)
                ),
            )
        )

    mfu_cfg = cfg.get("mfu", {})
    if mfu_cfg.get("enabled", False):
        callbacks.append(
            Stage2MFUCallback(
                output_dir=run_dir,
                peak_tflops_per_device=mfu_cfg.get(
                    "peak_tflops_per_device"
                ),
                warmup_steps=mfu_cfg.get(
                    "warmup_steps",
                    20,
                ),
                measure_every_n_steps=mfu_cfg.get(
                    "measure_every_n_steps",
                    50,
                ),
            )
        )

    monitor_cfg = cfg.get("monitor", {})
    callbacks.append(
        TrainingMonitorCallback(
            output_dir=run_dir,
            status_every_n_steps=monitor_cfg.get(
                "status_every_n_steps",
                cfg.get("log_every_n_steps", 10),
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

    # ------------------------------------------------------------------
    # Loggers
    # ------------------------------------------------------------------
    loggers = build_loggers(
        cfg,
        run_dir,
        run_name,
    )

    # ------------------------------------------------------------------
    # Trainer
    # ------------------------------------------------------------------
    trainer = pl.Trainer(
        max_epochs=int(cfg.get("epochs", 20)),
        accelerator=cfg.get("accelerator", "gpu"),
        devices=int(cfg.get("devices", 1)),
        num_nodes=int(cfg.get("num_nodes", 1)),
        strategy=build_strategy(cfg),
        precision=cfg.get("precision", "16-mixed"),
        accumulate_grad_batches=int(cfg.get("grad_accum", 16)),
        logger=loggers,
        callbacks=callbacks,
        # Gradient clipping
        gradient_clip_val=float(
        cfg.get("gradient_clip_val", 1.0)),
        gradient_clip_algorithm=cfg.get(
                "gradient_clip_algorithm","norm"),
        enable_progress_bar=progress_enabled,
        log_every_n_steps=int(cfg.get("log_every_n_steps", 10)),
        check_val_every_n_epoch=int(
            cfg.get("check_val_every_n_epoch", 1)
        ),
        # We already run a formal full step-0 validation.
        num_sanity_val_steps=0,
        use_distributed_sampler=True,
    )

    if trainer.is_global_zero:
        print("\n" + "=" * 80)
        print("MatterChat Stage-2 run")
        print("=" * 80)
        print(f"run_name              : {run_name}")
        print(f"run_dir               : {run_dir}")
        print(f"train_examples        : {len(train_dataset):,}")
        print(f"val_examples          : {len(val_dataset):,}")
        print(f"batch_size/device     : {batch_size}")
        print(f"val_batch_size/device : {val_batch_size}")
        print(f"num_workers           : {num_workers}")
        print(f"persistent_workers    : {persistent_workers}")
        print(f"prefetch_factor       : {prefetch_factor if num_workers > 0 else 'N/A'}")
        print(f"graph_conversion      : {'DataLoader workers' if num_workers > 0 else 'main process'}")
        print(f"grad_accum            : {cfg.get('grad_accum', 16)}")
        print(f"devices               : {cfg.get('devices', 1)}")
        print(f"num_nodes             : {cfg.get('num_nodes', 1)}")
        print(f"initial_validation    : {cfg.get('initial_validation', {}).get('enabled', True)}")
        print(f"progress_bar          : {progress_enabled}")
        print(
            f"progress_refresh_rate : "
            f"{progress_cfg.get('refresh_rate', 10) if progress_enabled else 'N/A'}"
        )
        print(f"mfu_enabled           : {mfu_cfg.get('enabled', False)}")
        print("=" * 80 + "\n")

    trainer.fit(
        module,
        train_dataloaders=train_loader,
        val_dataloaders=val_loader,
        ckpt_path=cfg.get("resume_ckpt"),
    )


if __name__ == "__main__":
    main()
