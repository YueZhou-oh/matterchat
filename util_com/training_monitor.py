"""Training monitoring utilities for MatterChat reimplementation.

Features
--------
1. Always-on local CSV metrics through Lightning's CSVLogger (configured by entrypoints).
2. Human-readable per-rank training logs.
3. Ascend NPU memory metrics via torch.npu when torch_npu is available.
4. Periodic raw ``npu-smi info`` snapshots for temperature / utilization / HBM inspection.
5. Optional Weights & Biases logging configured by YAML.

The code is intentionally defensive: it also works on CPU/CUDA hosts and will
silently disable NPU-only probes when torch_npu or npu-smi is unavailable.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import pytorch_lightning as pl
import torch


def _try_import_torch_npu():
    try:
        import torch_npu  # noqa: F401
        return True
    except Exception:
        return False


def npu_available() -> bool:
    if not _try_import_torch_npu():
        return False
    try:
        return bool(hasattr(torch, "npu") and torch.npu.is_available())
    except Exception:
        return False


def get_npu_memory_metrics() -> Dict[str, float]:
    """Return local-process NPU memory metrics in GiB.

    These metrics describe the current process/device and are inexpensive enough
    for frequent logging. They do not include utilization/temperature; those are
    captured by periodic ``npu-smi info`` snapshots.
    """
    if not npu_available():
        return {}

    try:
        device = int(torch.npu.current_device())
        gib = float(1024 ** 3)
        metrics = {
            "npu/device_index": float(device),
            "npu/memory_allocated_gb": float(torch.npu.memory_allocated(device)) / gib,
            "npu/memory_reserved_gb": float(torch.npu.memory_reserved(device)) / gib,
            "npu/max_memory_allocated_gb": float(torch.npu.max_memory_allocated(device)) / gib,
            "npu/max_memory_reserved_gb": float(torch.npu.max_memory_reserved(device)) / gib,
        }
        return metrics
    except Exception:
        return {}


def run_npu_smi(timeout: int = 15) -> str:
    """Return raw ``npu-smi info`` output, or a readable failure message."""
    exe = shutil.which("npu-smi")
    if exe is None:
        return "[npu-smi unavailable: executable not found in PATH]\n"

    try:
        proc = subprocess.run(
            [exe, "info"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.stdout or f"[npu-smi returned code {proc.returncode} with no output]\n"
    except subprocess.TimeoutExpired:
        return f"[npu-smi timed out after {timeout}s]\n"
    except Exception as exc:
        return f"[npu-smi failed: {type(exc).__name__}: {exc}]\n"


def collect_runtime_environment() -> Dict[str, Any]:
    env: Dict[str, Any] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.replace("\n", " "),
        "torch": getattr(torch, "__version__", "unknown"),
        "pid": os.getpid(),
        "RANK": os.environ.get("RANK"),
        "LOCAL_RANK": os.environ.get("LOCAL_RANK"),
        "WORLD_SIZE": os.environ.get("WORLD_SIZE"),
        "ASCEND_RT_VISIBLE_DEVICES": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        "ASCEND_VISIBLE_DEVICES": os.environ.get("ASCEND_VISIBLE_DEVICES"),
    }

    try:
        import pytorch_lightning
        env["pytorch_lightning"] = pytorch_lightning.__version__
    except Exception:
        pass

    if _try_import_torch_npu():
        try:
            import torch_npu
            env["torch_npu"] = getattr(torch_npu, "__version__", "unknown")
        except Exception:
            pass

    env["npu_available"] = npu_available()
    if env["npu_available"]:
        try:
            env["npu_count"] = int(torch.npu.device_count())
            env["npu_current_device"] = int(torch.npu.current_device())
        except Exception:
            pass

    if torch.cuda.is_available():
        try:
            env["cuda_available"] = True
            env["cuda_count"] = int(torch.cuda.device_count())
            env["cuda_current_device"] = int(torch.cuda.current_device())
        except Exception:
            pass
    else:
        env["cuda_available"] = False

    return env


class TrainingMonitorCallback(pl.Callback):
    """Persist readable training metrics and Ascend NPU state.

    Each rank writes its own ``train_rank{rank}.log``. Rank 0 additionally writes
    ``train.log`` and (by default) captures full ``npu-smi info`` snapshots, which
    report all visible NPUs in one place.

    Scalar NPU memory values are forwarded to the configured Lightning loggers
    (CSV and optionally W&B) from global rank 0.
    """

    def __init__(
        self,
        output_dir: str,
        status_every_n_steps: int = 10,
        npu_smi_enabled: bool = True,
        npu_smi_every_n_steps: int = 50,
        npu_smi_global_zero_only: bool = True,
        npu_smi_timeout: int = 15,
    ):
        super().__init__()
        self.output_dir = Path(output_dir)
        self.log_dir = self.output_dir / "logs"
        self.status_every_n_steps = max(int(status_every_n_steps), 1)
        self.npu_smi_enabled = bool(npu_smi_enabled)
        self.npu_smi_every_n_steps = max(int(npu_smi_every_n_steps), 1)
        self.npu_smi_global_zero_only = bool(npu_smi_global_zero_only)
        self.npu_smi_timeout = int(npu_smi_timeout)

        self._last_status_step = -1
        self._last_smi_step = -1
        self._rank = 0
        self._rank_log = None
        self._main_log = None
        self._smi_log = None

    @staticmethod
    def _scalar(value):
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                return None
            return float(value.detach().cpu().item())
        if isinstance(value, (int, float)):
            return float(value)
        return None

    def _write_line(self, line: str):
        if self._rank_log is not None:
            self._rank_log.write(line + "\n")
            self._rank_log.flush()
        if self._main_log is not None:
            self._main_log.write(line + "\n")
            self._main_log.flush()

    def _write_smi_snapshot(self, trainer: "pl.Trainer", reason: str):
        if not self.npu_smi_enabled or self._smi_log is None:
            return

        header = (
            f"\n{'=' * 100}\n"
            f"timestamp={datetime.now().isoformat(timespec='seconds')} "
            f"reason={reason} epoch={trainer.current_epoch} "
            f"global_step={trainer.global_step} rank={self._rank}\n"
            f"{'=' * 100}\n"
        )
        self._smi_log.write(header)
        self._smi_log.write(run_npu_smi(timeout=self.npu_smi_timeout))
        if not header.endswith("\n"):
            self._smi_log.write("\n")
        self._smi_log.flush()

    def on_fit_start(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule"):
        self._rank = int(getattr(trainer, "global_rank", 0))
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self._rank_log = open(self.log_dir / f"train_rank{self._rank}.log", "a", buffering=1)
        if self._rank == 0:
            self._main_log = open(self.log_dir / "train.log", "a", buffering=1)

        if (not self.npu_smi_global_zero_only) or self._rank == 0:
            self._smi_log = open(
                self.log_dir / f"npu_status_rank{self._rank}.log", "a", buffering=1
            )

        env = collect_runtime_environment()
        env["trainer_global_rank"] = self._rank
        env["trainer_world_size"] = int(getattr(trainer, "world_size", 1))
        env_path = self.log_dir / f"runtime_env_rank{self._rank}.json"
        env_path.write_text(json.dumps(env, indent=2, ensure_ascii=False), encoding="utf-8")

        self._write_line(
            f"[{datetime.now().isoformat(timespec='seconds')}] "
            f"fit_start rank={self._rank} world_size={getattr(trainer, 'world_size', 1)} "
            f"device={getattr(pl_module, 'device', 'unknown')}"
        )
        self._write_smi_snapshot(trainer, reason="fit_start")

    def on_train_batch_end(
        self,
        trainer: "pl.Trainer",
        pl_module: "pl.LightningModule",
        outputs,
        batch,
        batch_idx: int,
    ):
        step = int(trainer.global_step)

        if step != self._last_status_step and step % self.status_every_n_steps == 0:
            self._last_status_step = step
            metrics: Dict[str, float] = {}

            # Existing Lightning metrics (loss components, etc.).
            for key, value in trainer.callback_metrics.items():
                scalar = self._scalar(value)
                if scalar is not None and (
                    key.startswith("train_")
                    or key.startswith("loss")
                    or key.startswith("lr")
                ):
                    metrics[str(key)] = scalar

            # Current optimizer LR.
            if trainer.optimizers:
                try:
                    metrics["train/lr"] = float(trainer.optimizers[0].param_groups[0]["lr"])
                except Exception:
                    pass

            # Local NPU memory.
            metrics.update(get_npu_memory_metrics())

            if self._rank == 0 and metrics:
                # Lightning supports multiple loggers (CSV + W&B here). Forward
                # NPU metrics to every configured logger rather than only the first.
                for logger in getattr(trainer, "loggers", []):
                    try:
                        logger.log_metrics(metrics, step=step)
                    except Exception:
                        # Monitoring must never interrupt training.
                        pass

            fields = [
                datetime.now().isoformat(timespec="seconds"),
                f"epoch={trainer.current_epoch}",
                f"global_step={step}",
                f"batch_idx={batch_idx}",
                f"rank={self._rank}",
            ]
            for key in sorted(metrics):
                fields.append(f"{key}={metrics[key]:.6g}")
            self._write_line(" ".join(fields))

        if (
            self.npu_smi_enabled
            and self._smi_log is not None
            and step != self._last_smi_step
            and step % self.npu_smi_every_n_steps == 0
        ):
            self._last_smi_step = step
            self._write_smi_snapshot(trainer, reason="periodic")

    def on_train_epoch_end(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule"):
        metrics = {}
        for key, value in trainer.callback_metrics.items():
            scalar = self._scalar(value)
            if scalar is not None:
                metrics[str(key)] = scalar

        fields = [
            datetime.now().isoformat(timespec="seconds"),
            "epoch_end",
            f"epoch={trainer.current_epoch}",
            f"global_step={trainer.global_step}",
            f"rank={self._rank}",
        ]
        for key in sorted(metrics):
            fields.append(f"{key}={metrics[key]:.6g}")
        self._write_line(" ".join(fields))
        self._write_smi_snapshot(trainer, reason="epoch_end")

    def on_exception(
        self,
        trainer: "pl.Trainer",
        pl_module: "pl.LightningModule",
        exception: BaseException,
    ):
        self._write_line(
            f"[{datetime.now().isoformat(timespec='seconds')}] EXCEPTION "
            f"{type(exception).__name__}: {exception}"
        )
        self._write_smi_snapshot(trainer, reason="exception")

    def on_fit_end(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule"):
        self._write_line(
            f"[{datetime.now().isoformat(timespec='seconds')}] "
            f"fit_end epoch={trainer.current_epoch} global_step={trainer.global_step} rank={self._rank}"
        )
        self._write_smi_snapshot(trainer, reason="fit_end")

        for handle in (self._rank_log, self._main_log, self._smi_log):
            try:
                if handle is not None:
                    handle.flush()
                    handle.close()
            except Exception:
                pass
