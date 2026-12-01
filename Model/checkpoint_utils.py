"""Checkpoint helpers for the reconstructed two-stage MatterChat pipeline."""

from __future__ import annotations

import torch


def _unwrap_state_dict(checkpoint):
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    if isinstance(checkpoint, dict) and "model" in checkpoint and isinstance(checkpoint["model"], dict):
        return checkpoint["model"]
    return checkpoint


def load_stage1_bridge_into_stage2(stage2_model, checkpoint_path: str, verbose: bool = True):
    """Load Q-Former + query token weights from a Stage-1 checkpoint.

    Stage 2 introduces llm_proj and (with qformer_text_input=False) removes text
    embedding / standard FFN modules from the Q-Former.  Therefore only keys
    present in the Stage-2 model are transferred; llm_proj remains freshly
    initialized unless a full Stage-2 checkpoint is supplied separately.
    """
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    state = _unwrap_state_dict(ckpt)
    target = stage2_model.state_dict()

    normalized = {}
    shape_mismatches = []
    for key, value in state.items():
        k = key
        for prefix in ("model.", "module."):
            if k.startswith(prefix):
                k = k[len(prefix):]
        if k == "query_tokens" or k.startswith("Qformer."):
            if k in target:
                if target[k].shape == value.shape:
                    normalized[k] = value
                else:
                    shape_mismatches.append(
                        (k, tuple(value.shape), tuple(target[k].shape))
                    )

    if shape_mismatches:
        preview = "\n".join(
            f"  {k}: stage1={src}, stage2={dst}"
            for k, src, dst in shape_mismatches[:20]
        )
        raise RuntimeError(
            "Stage-1 bridge is not shape-compatible with this Stage-2 model. "
            "For MatterChat(MACE), Stage-2 must load a Stage-1 checkpoint "
            "pretrained with the same MACE-MP-0 large equivariant encoder.\n"
            + preview
        )

    msg = stage2_model.load_state_dict(normalized, strict=False)
    if verbose:
        print(f"Loaded {len(normalized)} Stage-1 bridge tensors from {checkpoint_path}")
        print(f"Stage-2 missing keys after partial load: {len(msg.missing_keys)}")
        if msg.unexpected_keys:
            print(f"Unexpected keys: {msg.unexpected_keys[:20]}")
    return msg



def transfer_state_dict(src_pth, tgt_pth):
    ckpt = torch.load(src_pth, map_location="cpu")
    if not isinstance(ckpt, dict):
        raise TypeError(f"Expected dict checkpoint, got {type(ckpt)}")
    state = ckpt["state_dict"]
    cpu_state = {}
    for key, value in state.items():
        if torch.is_tensor(value):
            cpu_state[key] = value.detach().cpu()
        else:
            cpu_state[key] = value
    torch.save(cpu_state, tgt_pth)