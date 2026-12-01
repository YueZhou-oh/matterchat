"""Learning-rate scheduler required by the released MatterChat train script.

This is a small reimplementation of the linear-warmup + epoch-wise cosine
schedule used by BLIP/LAVIS-style training and matches the call signature in
training_code/train_matterchat.py.
"""

from __future__ import annotations

import math


def cosine_lr_schedule(optimizer, steps, max_steps, init_lr, min_lr):
    lr = (init_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * steps / max(max_steps, 1))) + min_lr
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def warmup_lr_schedule(optimizer, step, max_step, init_lr, max_lr):
    lr = min(max_lr, init_lr + (max_lr - init_lr) * step / max(max_step, 1))
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


class LinearWarmupCosineLRScheduler:
    def __init__(
        self,
        optimizer,
        max_steps,
        min_lr,
        init_lr,
        warmup_steps=0,
        warmup_start_lr=0,
        **kwargs,
    ):
        self.optimizer = optimizer
        self.max_steps = max_steps
        self.min_lr = min_lr
        self.init_lr = init_lr
        self.warmup_steps = warmup_steps
        self.warmup_start_lr = warmup_start_lr if warmup_start_lr >= 0 else init_lr

    def step(self, cur_epoch, cur_step):
        if cur_step <= self.warmup_steps:
            return warmup_lr_schedule(
                self.optimizer,
                cur_step,
                self.warmup_steps,
                self.warmup_start_lr,
                self.init_lr,
            )
        return cosine_lr_schedule(
            self.optimizer,
            cur_step - self.warmup_steps,
            self.max_steps - self.warmup_steps,
            self.init_lr,
            self.min_lr,
        )

    # Enough state for Lightning checkpointing.
    def state_dict(self):
        return {
            "max_steps": self.max_steps,
            "min_lr": self.min_lr,
            "init_lr": self.init_lr,
            "warmup_steps": self.warmup_steps,
            "warmup_start_lr": self.warmup_start_lr,
        }

    def load_state_dict(self, state_dict):
        for k, v in state_dict.items():
            setattr(self, k, v)
