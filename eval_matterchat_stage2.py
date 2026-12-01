#!/usr/bin/env python
"""
Evaluate the released MatterChat checkpoint on the Stage-2 property benchmark.

Two evaluation modes are implemented:

1) generation metrics
   Reproduces the released inference_MatterChat_fig5.py protocol:
   - the exact nine prompts
   - the exact string parsers
   - 6 classification accuracies
   - 3 RMSE values
   - no RAG

2) teacher-forced Stage-2 loss
   Uses the released Blip2MistralInstruct.forward() loss path:
   - graph -> frozen CHGNet -> Q-Former -> llm_proj -> frozen Mistral
   - prompt tokens and 32 material-query-prefix positions are masked with -100
   - only answer tokens contribute to causal-LM cross entropy
   - dataset loss is token-weighted, not a naive average of batch losses

Because the released archive does NOT contain train_stage2_Q.json/train_stage2_A.json,
the historical training loss used by the authors cannot be recovered exactly.
For a reproducible public-checkpoint-vs-our-checkpoint baseline, the loss protocol
below uses the exact nine Figure-5 prompts and fixed canonical target sentences
derived from the published answer templates.

This script intentionally does NOT initialize torch.distributed/HCCL. If launched
with torchrun, RANK/WORLD_SIZE/LOCAL_RANK are read only for data sharding. Partial
statistics are merged through files on the shared filesystem.

Example:
  python eval_matterchat_stage2.py \
      --data_path ./data/Material_data_postprocess1_out_correct_val.pkl \
      --ckpt_path ./model_weight/model_weights.ckpt \
      --llm_model_path ./model_weight/Mistral-7B-Instruct-v0.3 \
      --mode both \
      --output_dir ./eval_public_val

For 8 NPUs:
  ASCEND_RT_VISIBLE_DEVICES=1,2,3,4,5,6,7 \
  torchrun --standalone --nproc_per_node=7 eval_matterchat_stage2.py \
      --data_path ./dataset/Material_data_postprocess1_out_correct_val.pkl \
      --ckpt_path /workspace/data/MatterChat_code_completed/checkpoints/matterchat_stage2/stage2_2node_8npu/stage2-epochepoch=19.ckpt \
      --llm_model_path ./model_weight/Mistral-7B-Instruct-v0.3 \
      --mode both \
      --output_dir ./eval_our_val \
      --encoder_type chgnet
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pickle
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import torch

from tqdm import tqdm
# ---------------------------------------------------------------------
# Ascend compatibility. Import before PyTorch Lightning.
# ---------------------------------------------------------------------
HAS_NPU = False
try:
    import torch_npu  # noqa: F401
    from torch_npu.contrib import transfer_to_npu  # noqa: F401

    HAS_NPU = bool(hasattr(torch, "npu") and torch.npu.is_available())
except Exception:
    HAS_NPU = False

import pytorch_lightning as pl

from Model.material_Q_Former_LLM_complete import Blip2MistralInstruct
from util_com.com_util import pad_tensors


# ---------------------------------------------------------------------
# Exact prompts from the released inference_MatterChat_fig5.py
# ---------------------------------------------------------------------
TASKS = [
    "is_metal",
    "direct_bandgap",
    "stable",
    "exp_observe",
    "is_magnetic",
    "magnetic_order",
    "bandgap",
    "energy_above_hull",
    "formation_energy",
]

PROMPTS = {
    "is_metal": "Is the material metal or not metal?",
    "direct_bandgap": "Does the material have a direct bandgap or indirect bandgap?",
    "stable": "Is this material stable?",
    "exp_observe": "Is the material experimentally observed or not?",
    "is_magnetic": "Is the material magnetic or not?",
    "magnetic_order": "What is the magnetic order of the material?",
    "bandgap": "What is the bandgap of the material?",
    "energy_above_hull": "What is the energy above the hull for this material?",
    "formation_energy": "What is the formation energy value for this material?",
}


# ---------------------------------------------------------------------
# Fixed target answers for the reproducible loss benchmark.
# These are deterministic and use published MatterChat answer-template style.
# ---------------------------------------------------------------------
def target_answer(task: str, sample: dict) -> str:
    if task == "is_metal":
        attr = "metal" if bool(sample["is_metal"]) else "non-metal"
        return f"This material is classified as {attr}."

    if task == "direct_bandgap":
        attr = "direct" if bool(sample["direct_bandgap"]) else "indirect"
        return f"The material has a {attr} bandgap."

    if task == "stable":
        attr = "stable" if bool(sample["stable"]) else "not stable"
        return f"This material is {attr}."

    if task == "exp_observe":
        attr = (
            "experimentally observed"
            if bool(sample["exp_observe"])
            else "not experimentally observed"
        )
        return f"The material is {attr}."

    if task == "is_magnetic":
        attr = "magnetic" if bool(sample["is_magnetic"]) else "non-magnetic"
        return f"The material is {attr}."

    if task == "magnetic_order":
        attr = "None" if sample["magnetic_order"] is None else str(sample["magnetic_order"])
        return f"The magnetic order of the material is {attr}."

    if task == "bandgap":
        return f"The bandgap of the material is {float(sample['bandgap']):.5f} eV."

    if task == "energy_above_hull":
        return (
            "The energy above the hull for this material is "
            f"{float(sample['energy_above_hull']):.5f} eV/atom."
        )

    if task == "formation_energy":
        return (
            "The formation energy value for this material is "
            f"{float(sample['formation_energy']):.5f} eV/atom."
        )

    raise KeyError(task)


# ---------------------------------------------------------------------
# Source-compatible parsers.
# ---------------------------------------------------------------------
def contains(substring: str, text: str) -> bool:
    return substring.lower() in text.lower()


def get_first_floating_number(text: str) -> float:
    # Exact behavior in util_com/com_util.py
    match = re.search(r"-?\d+\.\d+", text)
    return float(match.group(0)) if match else 0.0


def score_generated(task: str, output: str, sample: dict) -> Tuple[float, dict]:
    if task == "is_metal":
        gt = bool(sample["is_metal"])
        pred = (not contains("not metal", output))& (not contains("non-metal", output))
        return float(pred == gt), {"pred": pred, "gt": gt}

    if task == "direct_bandgap":
        gt = bool(sample["direct_bandgap"])
        pred = not contains("ind", output)
        return float(pred == gt), {"pred": pred, "gt": gt}

    if task == "stable":
        gt = bool(sample["stable"])
        pred = not contains("not", output)
        return float(pred == gt), {"pred": pred, "gt": gt}

    if task == "exp_observe":
        gt = bool(sample["exp_observe"])
        pred = not contains("not", output)
        return float(pred == gt), {"pred": pred, "gt": gt}

    if task == "is_magnetic":
        gt = bool(sample["is_magnetic"])
        pred = (not contains("not", output))&(not contains("non", output))
        return float(pred == gt), {"pred": pred, "gt": gt}

    if task == "magnetic_order":
        gt = sample["magnetic_order"]
        pred_text = output.lower()
        if gt is None:
            correct = "none" in pred_text
        else:
            correct = str(gt).lower() in pred_text
        return float(correct), {"pred_text": output, "gt": gt}

    if task in {"bandgap", "energy_above_hull", "formation_energy"}:
        gt = float(sample[task])
        pred = get_first_floating_number(output)
        sqerr = (gt - pred) ** 2
        return float(sqerr), {"pred": pred, "gt": gt, "sqerr": sqerr}

    raise KeyError(task)


class MaterialLightningModule(pl.LightningModule):
    """Same checkpoint wrapper shape used by the released inference script."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, batch, embedding_list, embedding_mask):
        return self.model(batch, embedding_list, embedding_mask, self.device)


def rank_info():
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    return rank, world_size, local_rank


def choose_device(local_rank: int):
    if HAS_NPU:
        torch.npu.set_device(local_rank)
        return torch.device(f"npu:{local_rank}")
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        return torch.device(f"cuda:{local_rank}")
    return torch.device("cpu")


def load_model(args, device):
    base_model = Blip2MistralInstruct(
        llm_model=args.llm_model_path,
        num_query_token=args.num_query_token,
        max_txt_len=args.max_txt_len,
        max_output_txt_len=args.max_output_txt_len,
        qformer_text_input=False,
        encoder_type=args.encoder_type,
        llm_type=args.llm_type,
        encoder_path=args.encoder_path
    )
    module = MaterialLightningModule.load_from_checkpoint(
        args.ckpt_path,
        model=base_model,
        map_location="cpu",
        strict=True,
    )
    module.to(device)
    module.eval()
    return module


def make_padded_embeddings(model, structures, device):
    embeds = model.material_encoder.predict_structure_embedding(
        structures
    )
    max_len = max(int(x.shape[0]) for x in embeds)
    padded = pad_tensors(embeds, max_len, device)

    masks = [
        torch.ones(
            x.shape[0],
            dtype=torch.long,
            device=x.device,
        )
        for x in embeds
    ]
    padded_masks = pad_tensors(masks, max_len, device)
    return padded, padded_masks


def effective_target_token_count(model, prompts: List[str], answers: List[str], device) -> int:
    """Count labels that actually enter shifted causal CE.

    This mirrors Blip2MistralInstruct.forward():
      - tokenize prompt
      - tokenize answer+EOS
      - concat prompt + answer[1:]
      - mask prompt/pad/query-prefix positions with -100
      - MistralForCausalLM internally uses shifted labels
    """
    tok = model.llm_tokenizer
    tok.padding_side = "right"
    tok.truncation_side = "left"

    text_input_tokens = tok(
        prompts,
        return_tensors="pt",
        padding="longest",
        truncation=True,
        max_length=model.max_txt_len,
    ).to(device)

    tok.truncation_side = "right"
    text_output_tokens = tok(
        [x + tok.eos_token for x in answers],
        return_tensors="pt",
        padding="longest",
        truncation=True,
        max_length=model.max_output_txt_len,
    ).to(device)

    llm_tokens, input_target_lengths = model.concat_text_input_output(
        text_input_tokens.input_ids,
        text_input_tokens.attention_mask,
        text_output_tokens.input_ids,
        text_output_tokens.attention_mask,
    )

    targets = llm_tokens["input_ids"].masked_fill(
        llm_tokens["input_ids"] == tok.pad_token_id, -100
    )
    for i, length in enumerate(input_target_lengths):
        targets[i][:length] = -100

    # Query-prefix labels are ignored exactly as in model.forward().
    query_prefix = torch.full(
        (targets.shape[0], model.query_tokens.shape[1]),
        -100,
        dtype=torch.long,
        device=device,
    )
    targets = torch.cat([query_prefix, targets], dim=1)

    # HF causal-LM loss uses shift_labels = labels[..., 1:].
    return int((targets[..., 1:] != -100).sum().item())


@torch.no_grad()
def eval_loss(module, items, args, device):
    """Teacher-forced loss on the nine final property tasks."""
    stats = {
        task: {"nll_sum": 0.0, "tokens": 0, "examples": 0}
        for task in TASKS
    }

    bs = args.batch_size
    for start in tqdm(range(0, len(items), bs), total=(len(items)//bs),disable=(args.rank!=0)):
        chunk = items[start : start + bs]
        structures = [sample["structure"] for _, sample in chunk]

        padded_embeds, padded_masks = make_padded_embeddings(
            module.model, structures, device
        )

        for task in TASKS:
            prompts = [PROMPTS[task]] * len(chunk)
            answers = [target_answer(task, sample) for _, sample in chunk]
            batch = {
                "text_input": prompts,
                "text": answers,
            }

            out = module.model(
                batch,
                padded_embeds,
                padded_masks,
                device,
            )
            loss = float(out["loss"].detach().float().cpu().item())
            n_tokens = effective_target_token_count(
                module.model, prompts, answers, device
            )

            stats[task]["nll_sum"] += loss * n_tokens
            stats[task]["tokens"] += n_tokens
            stats[task]["examples"] += len(chunk)


    return stats


@torch.no_grad()
def eval_metrics(module, items, args):
    """Generation metrics using the released Figure-5 inference protocol."""
    stats = {}
    for task in TASKS:
        stats[task] = {
            "sum": 0.0,
            "count": 0,
        }

    pred_path = Path(args.output_dir) / f"predictions_rank{args.rank}.jsonl"
    pred_path.parent.mkdir(parents=True, exist_ok=True)

    with pred_path.open("w", encoding="utf-8") as fout:
        for idx, (mp_id, sample) in tqdm(enumerate(items), total=len(items),disable=(args.rank!=0)):
            structure = sample["structure"]

            for task in TASKS:
                output = module.model.generate(
                    {
                        "material_sample": structure,
                        "prompt": PROMPTS[task],
                    }
                )[0].strip()

                value, detail = score_generated(task, output, sample)
                stats[task]["sum"] += value
                stats[task]["count"] += 1

                row = {
                    "mp_id": mp_id,
                    "task": task,
                    "prompt": PROMPTS[task],
                    "output": output,
                    **detail,
                }
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")

            if (idx + 1) % args.print_every == 0:
                print(
                    f"[rank {args.rank}] metrics: "
                    f"{idx + 1}/{len(items)} materials",
                    flush=True,
                )

    return stats


def save_partial(output_dir: Path, rank: int, kind: str, obj: dict):
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp = output_dir / f".{kind}_rank{rank}.json.tmp"
    dst = output_dir / f"{kind}_rank{rank}.json"
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, dst)
    (output_dir / f"{kind}_rank{rank}.done").touch()


def wait_and_merge(output_dir: Path, world_size: int, kind: str, timeout: int):
    deadline = time.time() + timeout
    while True:
        done = [
            output_dir / f"{kind}_rank{r}.done"
            for r in range(world_size)
        ]
        if all(p.exists() for p in done):
            break
        if time.time() > deadline:
            missing = [str(p) for p in done if not p.exists()]
            raise TimeoutError(f"Timed out waiting for ranks: {missing}")
        time.sleep(1)

    return [
        json.loads((output_dir / f"{kind}_rank{r}.json").read_text())
        for r in range(world_size)
    ]


def merge_metrics(parts):
    merged = {
        task: {"sum": 0.0, "count": 0}
        for task in TASKS
    }
    for p in parts:
        for task in TASKS:
            merged[task]["sum"] += float(p[task]["sum"])
            merged[task]["count"] += int(p[task]["count"])

    result = {}
    for task in TASKS:
        total = merged[task]["sum"]
        n = merged[task]["count"]
        if task in {
            "is_metal",
            "direct_bandgap",
            "stable",
            "exp_observe",
            "is_magnetic",
            "magnetic_order",
        }:
            result[task] = {
                "metric": "accuracy",
                "value": total / n,
                "correct": total,
                "count": n,
            }
        else:
            result[task] = {
                "metric": "rmse",
                "value": math.sqrt(total / n),
                "squared_error_sum": total,
                "count": n,
            }
    return result


def merge_loss(parts):
    merged = {
        task: {"nll_sum": 0.0, "tokens": 0, "examples": 0}
        for task in TASKS
    }
    for p in parts:
        for task in TASKS:
            for key in ("nll_sum", "tokens", "examples"):
                merged[task][key] += p[task][key]

    result = {}
    total_nll = 0.0
    total_tokens = 0

    for task in TASKS:
        nll = float(merged[task]["nll_sum"])
        ntok = int(merged[task]["tokens"])
        nex = int(merged[task]["examples"])
        loss = nll / ntok
        result[task] = {
            "loss": loss,
            "ppl": math.exp(loss) if loss < 50 else float("inf"),
            "nll_sum": nll,
            "tokens": ntok,
            "examples": nex,
        }
        total_nll += nll
        total_tokens += ntok

    overall = total_nll / total_tokens
    return {
        "overall": {
            "loss": overall,
            "ppl": math.exp(overall) if overall < 50 else float("inf"),
            "nll_sum": total_nll,
            "tokens": total_tokens,
        },
        "per_task": result,
        "protocol": (
            "9-task teacher-forced token-weighted CE using exact Figure-5 prompts "
            "and deterministic published-style target answers; this is a reproducible "
            "comparison loss, not the unreleased historical Stage-2 training loss."
        ),
    }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", required=True)
    p.add_argument("--ckpt_path", required=True)
    p.add_argument("--llm_model_path", required=True)
    p.add_argument("--encoder_path", required=True)
    p.add_argument("--encoder_type", choices=["mace","chgnet"], required=True)
    p.add_argument("--mode", choices=["metrics", "loss", "both"], default="both")
    p.add_argument("--output_dir", default="./matterchat_stage2_eval")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--print_every", type=int, default=100)
    p.add_argument("--merge_timeout", type=int, default=86400)
    p.add_argument("--num_query_token", type=int, default=32)
    p.add_argument("--max_txt_len", type=int, default=512)
    p.add_argument("--max_output_txt_len", type=int, default=1024)
    p.add_argument("--llm_type",choices=["mistral","qwen3"], required=True)
    return p.parse_args()


def main():
    args = parse_args()
    rank, world_size, local_rank = rank_info()
    args.rank = rank

    device = choose_device(local_rank)
    print(
        f"rank={rank}/{world_size}, local_rank={local_rank}, device={device}",
        flush=True,
    )

    with open(args.data_path, "rb") as f:
        data: Dict[str, dict] = pickle.load(f)

    items = list(data.items())
    if args.limit is not None:
        items = items[: args.limit]

    # Pure data parallel sharding; no HCCL initialization.
    items = items[rank::world_size]
    print(f"[rank {rank}] local materials={len(items)}", flush=True)

    module = load_model(args, device)
    outdir = Path(args.output_dir)

    if args.mode in {"loss", "both"}:
        local_loss = eval_loss(module, items, args, device)
        save_partial(outdir, rank, "loss", local_loss)

    if args.mode in {"metrics", "both"}:
        local_metrics = eval_metrics(module, items, args)
        save_partial(outdir, rank, "metrics", local_metrics)

    # Each rank can now release the large model before rank 0 waits/merges.
    del module
    gc.collect()
    if HAS_NPU:
        torch.npu.empty_cache()

    if rank == 0:
        if args.mode in {"loss", "both"}:
            parts = wait_and_merge(
                outdir, world_size, "loss", args.merge_timeout
            )
            result = merge_loss(parts)
            (outdir / "stage2_loss.json").write_text(
                json.dumps(result, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            print("\n=== Stage-2 teacher-forced loss ===")
            print(json.dumps(result, indent=2, ensure_ascii=False))

        if args.mode in {"metrics", "both"}:
            parts = wait_and_merge(
                outdir, world_size, "metrics", args.merge_timeout
            )
            result = merge_metrics(parts)
            (outdir / "stage2_metrics.json").write_text(
                json.dumps(result, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            print("\n=== Figure-5 generation metrics ===")
            print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
