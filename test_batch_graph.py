#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compare CHGNet BatchedGraph.from_graphs() against
BatchedGraph.from_graphs_batch() on real MatterChat structures.

What this script checks
-----------------------
1. Exact equality for discrete/topological tensors:
   - atomic_numbers
   - batched_atom_graph
   - batched_bond_graph
   - atom_owners
   - directed2undirected

2. Numerical closeness for floating tensors:
   - bond_bases_ag
   - bond_bases_bg
   - angle_bases
   - volumes
   - atom_positions

3. Final MatterChat CHGNet atom embedding equality:
   old BatchedGraph -> model._compute_embedding(...)
   new BatchedGraph -> model._compute_embedding(...)

4. Optional speed benchmark for:
   - from_graphs()
   - from_graphs_batch()
   - from_graphs() + _compute_embedding()
   - from_graphs_batch() + _compute_embedding()

Expected project layout
-----------------------
Run this script from the MatterChat project root, where imports such as

    Model.chgnet_lib.model.model_embedding

are available.

The data pickle is expected to follow the MatterChat format:

    {
        "mp-xxx": {
            "structure": pymatgen Structure,
            ...
        },
        ...
    }

Example
-------
python test_batchedgraph_batch_equivalence.py \
    --data-path /workspace/data/Material_data_postprocess1_out_correct_train.pkl \
    --encoder-path ./Model/chgnet_lib/pretrained/e30f77s348m32.pth.tar \
    --device npu:0 \
    --batch-size 16 \
    --num-batches 20 \
    --benchmark \
    --warmup 5 \
    --repeat 20

A successful run should show:
- all topology fields: EXACT PASS
- floating fields: ALLCLOSE PASS
- final embedding: ALLCLOSE PASS
- OVERALL RESULT: PASS
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import sys
import time
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Sequence, Tuple

import torch

# ---------------------------------------------------------------------------
# Ascend initialization.
# Import torch_npu before project modules when running on NPU.
# ---------------------------------------------------------------------------
try:
    import torch_npu  # noqa: F401
    try:
        # Keep behavior consistent with the current MatterChat Ascend environment.
        from torch_npu.contrib import transfer_to_npu  # noqa: F401
    except Exception:
        transfer_to_npu = None
except Exception:
    torch_npu = None

from Model.chgnet_lib.graph import CrystalGraphConverter
from Model.chgnet_lib.model.model_embedding import CHGNet, BatchedGraph


TOPOLOGY_FIELDS = (
    "atomic_numbers",
    "batched_atom_graph",
    "batched_bond_graph",
    "atom_owners",
    "directed2undirected",
)

FLOAT_FIELDS = (
    "bond_bases_ag",
    "bond_bases_bg",
    "angle_bases",
    "volumes",
)


@dataclass
class TensorCompareResult:
    name: str
    passed: bool
    mode: str
    old_shape: Tuple[int, ...] | None
    new_shape: Tuple[int, ...] | None
    old_dtype: str | None
    new_dtype: str | None
    max_abs_error: float | None = None
    mean_abs_error: float | None = None
    max_rel_error: float | None = None
    num_different: int | None = None
    note: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test old vs batch CHGNet BatchedGraph construction."
    )

    parser.add_argument(
        "--data-path",
        required=True,
        help="MatterChat pickle: mp_id -> sample dict containing sample['structure'].",
    )
    parser.add_argument(
        "--encoder-path",
        default="./Model/chgnet_lib/pretrained/e30f77s348m32.pth.tar",
        help="MatterChat bundled CHGNet checkpoint.",
    )
    parser.add_argument(
        "--device",
        default="npu:0",
        help="e.g. npu:0, cuda:0, cpu",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Number of unique materials per test batch.",
    )
    parser.add_argument(
        "--num-batches",
        type=int,
        default=20,
        help="Number of random batches for the equivalence stress test.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=23,
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=1e-5,
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=1e-6,
    )
    parser.add_argument(
        "--embedding-rtol",
        type=float,
        default=1e-5,
    )
    parser.add_argument(
        "--embedding-atol",
        type=float,
        default=1e-6,
    )
    parser.add_argument(
        "--on-isolated-atoms",
        choices=("ignore", "warn", "error"),
        default="error",
    )

    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Also benchmark old/new implementations after correctness checks.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
        help="Benchmark warmup iterations.",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=20,
        help="Benchmark measured iterations.",
    )
    parser.add_argument(
        "--report-json",
        default=None,
        help="Optional path to save a JSON summary.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop immediately on the first mismatch.",
    )

    return parser.parse_args()


def synchronize(device: torch.device) -> None:
    if device.type == "npu":
        if not hasattr(torch, "npu"):
            raise RuntimeError("torch.npu is unavailable, but --device is NPU.")
        torch.npu.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def extract_structure(sample: Any):
    """Support the normal MatterChat dict format plus a few convenient variants."""
    if isinstance(sample, dict):
        if "structure" not in sample:
            raise KeyError(
                f"Sample dict has no 'structure' key. Keys={list(sample.keys())[:20]}"
            )
        return sample["structure"]

    # Allow a pickle containing Structure objects directly.
    if hasattr(sample, "lattice") and hasattr(sample, "sites"):
        return sample

    raise TypeError(
        "Cannot extract pymatgen Structure from sample of type "
        f"{type(sample).__name__}"
    )


def load_material_items(path: str) -> List[Tuple[str, Any]]:
    print(f"[Data] loading: {path}", flush=True)
    with open(path, "rb") as f:
        data = pickle.load(f)

    if isinstance(data, dict):
        items = list(data.items())
    elif isinstance(data, (list, tuple)):
        items = [(str(i), sample) for i, sample in enumerate(data)]
    else:
        raise TypeError(
            "Expected data pickle to contain dict/list/tuple, "
            f"got {type(data).__name__}"
        )

    usable = []
    skipped = 0
    for key, sample in items:
        try:
            _ = extract_structure(sample)
            usable.append((str(key), sample))
        except Exception:
            skipped += 1

    print(
        f"[Data] total={len(items):,}, usable={len(usable):,}, "
        f"skipped_without_structure={skipped:,}",
        flush=True,
    )

    if not usable:
        raise RuntimeError("No usable structures were found in the pickle.")

    return usable


def build_graph_batch(
    items: Sequence[Tuple[str, Any]],
    converter: CrystalGraphConverter,
    device: torch.device,
    on_isolated_atoms: str,
) -> Tuple[List[str], List[Any]]:
    mp_ids: List[str] = []
    graphs: List[Any] = []

    for mp_id, sample in items:
        structure = extract_structure(sample)

        try:
            graph = converter(
                structure,
                graph_id=mp_id,
                mp_id=mp_id,
                on_isolated_atoms=on_isolated_atoms,
            )
        except (Exception, SystemExit) as exc:
            print(
                f"[GraphConverter] skip {mp_id}: {type(exc).__name__}: {exc}",
                flush=True,
            )
            continue

        if graph is None:
            print(f"[GraphConverter] skip {mp_id}: returned None", flush=True)
            continue

        # Match the current Stage-2 hot path: graph construction on CPU,
        # then move CrystalGraph tensors to the encoder device.
        graph = graph.to(device)

        mp_ids.append(mp_id)
        graphs.append(graph)

    if not graphs:
        raise RuntimeError("All graph conversions failed for this batch.")

    return mp_ids, graphs


def _shape(x: Any) -> Tuple[int, ...] | None:
    if torch.is_tensor(x):
        return tuple(x.shape)
    return None


def compare_tensor_exact(
    name: str,
    old: torch.Tensor,
    new: torch.Tensor,
    verbose: bool = True,
) -> TensorCompareResult:
    if not torch.is_tensor(old) or not torch.is_tensor(new):
        result = TensorCompareResult(
            name=name,
            passed=False,
            mode="exact",
            old_shape=_shape(old),
            new_shape=_shape(new),
            old_dtype=str(getattr(old, "dtype", None)),
            new_dtype=str(getattr(new, "dtype", None)),
            note=f"non-tensor value(s): old={type(old)}, new={type(new)}",
        )
        return result

    if old.shape != new.shape:
        return TensorCompareResult(
            name=name,
            passed=False,
            mode="exact",
            old_shape=tuple(old.shape),
            new_shape=tuple(new.shape),
            old_dtype=str(old.dtype),
            new_dtype=str(new.dtype),
            note="shape mismatch",
        )

    # Compare on CPU so an accidental device mismatch (for example an empty
    # tensor created without device=...) does not hide an otherwise useful result.
    old_cpu = old.detach().cpu()
    new_cpu = new.detach().cpu()

    passed = torch.equal(old_cpu, new_cpu)
    num_different = 0 if passed else int((old_cpu != new_cpu).sum().item())

    if verbose:
        print(
            f"  {name:24s} "
            f"{'PASS' if passed else 'FAIL'}  "
            f"EXACT  shape={tuple(old.shape)}  "
            f"dtype={old.dtype}/{new.dtype}  "
            f"num_diff={num_different}",
            flush=True,
        )

        if not passed:
            mask = old_cpu != new_cpu
            indices = torch.nonzero(mask, as_tuple=False)
            print(f"    first different indices: {indices[:10].tolist()}", flush=True)
            for idx in indices[:5]:
                idx_tuple = tuple(int(x) for x in idx.tolist())
                print(
                    f"    idx={idx_tuple}: "
                    f"old={old_cpu[idx_tuple].item()} "
                    f"new={new_cpu[idx_tuple].item()}",
                    flush=True,
                )

    return TensorCompareResult(
        name=name,
        passed=passed,
        mode="exact",
        old_shape=tuple(old.shape),
        new_shape=tuple(new.shape),
        old_dtype=str(old.dtype),
        new_dtype=str(new.dtype),
        num_different=num_different,
    )


def compare_tensor_close(
    name: str,
    old: torch.Tensor,
    new: torch.Tensor,
    rtol: float,
    atol: float,
    verbose: bool = True,
) -> TensorCompareResult:
    if not torch.is_tensor(old) or not torch.is_tensor(new):
        return TensorCompareResult(
            name=name,
            passed=False,
            mode="allclose",
            old_shape=_shape(old),
            new_shape=_shape(new),
            old_dtype=str(getattr(old, "dtype", None)),
            new_dtype=str(getattr(new, "dtype", None)),
            note=f"non-tensor value(s): old={type(old)}, new={type(new)}",
        )

    if old.shape != new.shape:
        return TensorCompareResult(
            name=name,
            passed=False,
            mode="allclose",
            old_shape=tuple(old.shape),
            new_shape=tuple(new.shape),
            old_dtype=str(old.dtype),
            new_dtype=str(new.dtype),
            note="shape mismatch",
        )

    # Numerical diagnostics in FP32. Moving to CPU is fine for a validation test
    # and avoids comparing tensors on different accelerator devices.
    old32 = old.detach().float().cpu()
    new32 = new.detach().float().cpu()

    if old32.numel() == 0 and new32.numel() == 0:
        passed = True
        max_abs = 0.0
        mean_abs = 0.0
        max_rel = 0.0
    else:
        finite_old = torch.isfinite(old32)
        finite_new = torch.isfinite(new32)

        if not torch.equal(finite_old, finite_new):
            passed = False
            max_abs = float("inf")
            mean_abs = float("inf")
            max_rel = float("inf")
        else:
            diff = (old32 - new32).abs()
            max_abs = float(diff.max().item())
            mean_abs = float(diff.mean().item())

            denom = torch.maximum(
                old32.abs(),
                torch.full_like(old32, 1e-12),
            )
            rel = diff / denom
            max_rel = float(rel.max().item())

            passed = torch.allclose(
                old32,
                new32,
                rtol=rtol,
                atol=atol,
                equal_nan=True,
            )

    if verbose:
        print(
            f"  {name:24s} "
            f"{'PASS' if passed else 'FAIL'}  "
            f"ALLCLOSE  shape={tuple(old.shape)}  "
            f"max_abs={max_abs:.3e}  "
            f"mean_abs={mean_abs:.3e}  "
            f"max_rel={max_rel:.3e}",
            flush=True,
        )

    return TensorCompareResult(
        name=name,
        passed=passed,
        mode="allclose",
        old_shape=tuple(old.shape),
        new_shape=tuple(new.shape),
        old_dtype=str(old.dtype),
        new_dtype=str(new.dtype),
        max_abs_error=max_abs,
        mean_abs_error=mean_abs,
        max_rel_error=max_rel,
    )


def compare_atom_positions(
    old_positions: Sequence[torch.Tensor],
    new_positions: Sequence[torch.Tensor],
    rtol: float,
    atol: float,
    verbose: bool = True,
) -> TensorCompareResult:
    if len(old_positions) != len(new_positions):
        return TensorCompareResult(
            name="atom_positions",
            passed=False,
            mode="list_allclose",
            old_shape=(len(old_positions),),
            new_shape=(len(new_positions),),
            old_dtype=None,
            new_dtype=None,
            note="list length mismatch",
        )

    global_max_abs = 0.0
    total_abs = 0.0
    total_numel = 0
    all_pass = True

    for i, (old, new) in enumerate(zip(old_positions, new_positions)):
        if old.shape != new.shape:
            all_pass = False
            if verbose:
                print(
                    f"  atom_positions[{i}] FAIL shape "
                    f"{tuple(old.shape)} vs {tuple(new.shape)}",
                    flush=True,
                )
            continue

        old32 = old.detach().float().cpu()
        new32 = new.detach().float().cpu()

        if old32.numel():
            diff = (old32 - new32).abs()
            batch_max = float(diff.max().item())
            global_max_abs = max(global_max_abs, batch_max)
            total_abs += float(diff.sum().item())
            total_numel += diff.numel()

        if not torch.allclose(
            old32,
            new32,
            rtol=rtol,
            atol=atol,
            equal_nan=True,
        ):
            all_pass = False
            if verbose:
                print(
                    f"  atom_positions[{i}] FAIL "
                    f"shape={tuple(old.shape)}",
                    flush=True,
                )

    mean_abs = total_abs / max(total_numel, 1)

    if verbose:
        print(
            f"  {'atom_positions':24s} "
            f"{'PASS' if all_pass else 'FAIL'}  "
            f"LIST-ALLCLOSE  n_graphs={len(old_positions)}  "
            f"max_abs={global_max_abs:.3e}  "
            f"mean_abs={mean_abs:.3e}",
            flush=True,
        )

    return TensorCompareResult(
        name="atom_positions",
        passed=all_pass,
        mode="list_allclose",
        old_shape=(len(old_positions),),
        new_shape=(len(new_positions),),
        old_dtype=None,
        new_dtype=None,
        max_abs_error=global_max_abs,
        mean_abs_error=mean_abs,
    )


def compare_strains(
    old_strains: Sequence[Any],
    new_strains: Sequence[Any],
    rtol: float,
    atol: float,
    verbose: bool = True,
) -> TensorCompareResult:
    if len(old_strains) != len(new_strains):
        return TensorCompareResult(
            name="strains",
            passed=False,
            mode="list",
            old_shape=(len(old_strains),),
            new_shape=(len(new_strains),),
            old_dtype=None,
            new_dtype=None,
            note="list length mismatch",
        )

    passed = True
    for i, (old, new) in enumerate(zip(old_strains, new_strains)):
        if old is None or new is None:
            if not (old is None and new is None):
                passed = False
                if verbose:
                    print(
                        f"  strains[{i}] FAIL old={old is None}, new={new is None}",
                        flush=True,
                    )
            continue

        if not torch.allclose(
            old.detach().float().cpu(),
            new.detach().float().cpu(),
            rtol=rtol,
            atol=atol,
            equal_nan=True,
        ):
            passed = False

    if verbose:
        print(
            f"  {'strains':24s} "
            f"{'PASS' if passed else 'FAIL'}  "
            f"n_graphs={len(old_strains)}",
            flush=True,
        )

    return TensorCompareResult(
        name="strains",
        passed=passed,
        mode="list",
        old_shape=(len(old_strains),),
        new_shape=(len(new_strains),),
        old_dtype=None,
        new_dtype=None,
    )


@torch.no_grad()
def build_old(model: CHGNet, graphs: Sequence[Any]) -> BatchedGraph:
    return BatchedGraph.from_graphs(
        graphs,
        bond_basis_expansion=model.bond_basis_expansion,
        angle_basis_expansion=model.angle_basis_expansion,
        compute_stress=False,
    )


@torch.no_grad()
def build_new(model: CHGNet, graphs: Sequence[Any]) -> BatchedGraph:
    if not hasattr(BatchedGraph, "from_graphs_batch"):
        raise AttributeError(
            "BatchedGraph.from_graphs_batch() was not found.\n"
            "Add the batch implementation to the same BatchedGraph class "
            "before running this test."
        )

    return BatchedGraph.from_graphs_batch(
        graphs,
        bond_basis_expansion=model.bond_basis_expansion,
        angle_basis_expansion=model.angle_basis_expansion,
        compute_stress=False,
    )


@torch.no_grad()
def compute_embedding(model: CHGNet, graph: BatchedGraph) -> torch.Tensor:
    """
    Match the MatterChat Stage-1/Stage-2 CHGNet embedding path:
    task='e' -> no force, no stress, no site-wise magmom.
    """
    return model._compute_embedding(
        graph,
        site_wise=False,
        compute_force=False,
        compute_stress=False,
        return_atom_feas=False,
        return_crystal_feas=False,
    )


@torch.no_grad()
def compare_one_batch(
    model: CHGNet,
    graphs: Sequence[Any],
    mp_ids: Sequence[str],
    rtol: float,
    atol: float,
    embedding_rtol: float,
    embedding_atol: float,
    batch_index: int,
    fail_fast: bool,
) -> Dict[str, Any]:
    print("\n" + "=" * 100)
    print(
        f"[Batch {batch_index}] n_graphs={len(graphs)}  "
        f"mp_ids={list(mp_ids[:5])}"
        + (" ..." if len(mp_ids) > 5 else "")
    )
    print("=" * 100)

    old_graph = build_old(model, graphs)
    new_graph = build_new(model, graphs)

    results: List[TensorCompareResult] = []

    print("[1/4] Topology / integer tensors: require exact equality")
    for name in TOPOLOGY_FIELDS:
        result = compare_tensor_exact(
            name,
            getattr(old_graph, name),
            getattr(new_graph, name),
        )
        results.append(result)

        if fail_fast and not result.passed:
            raise AssertionError(f"{name} mismatch in batch {batch_index}")

    print("\n[2/4] Floating BatchedGraph fields: require allclose")
    for name in FLOAT_FIELDS:
        result = compare_tensor_close(
            name,
            getattr(old_graph, name),
            getattr(new_graph, name),
            rtol=rtol,
            atol=atol,
        )
        results.append(result)

        if fail_fast and not result.passed:
            raise AssertionError(f"{name} mismatch in batch {batch_index}")

    # Preserve/validate compatibility fields as well.
    atom_pos_result = compare_atom_positions(
        old_graph.atom_positions,
        new_graph.atom_positions,
        rtol=rtol,
        atol=atol,
    )
    results.append(atom_pos_result)

    strain_result = compare_strains(
        old_graph.strains,
        new_graph.strains,
        rtol=rtol,
        atol=atol,
    )
    results.append(strain_result)

    if fail_fast and not atom_pos_result.passed:
        raise AssertionError(f"atom_positions mismatch in batch {batch_index}")
    if fail_fast and not strain_result.passed:
        raise AssertionError(f"strains mismatch in batch {batch_index}")

    print("\n[3/4] Final CHGNet atom embedding")
    old_embedding = compute_embedding(model, old_graph)
    new_embedding = compute_embedding(model, new_graph)

    emb_result = compare_tensor_close(
        "final_atom_embedding",
        old_embedding,
        new_embedding,
        rtol=embedding_rtol,
        atol=embedding_atol,
    )
    results.append(emb_result)

    if fail_fast and not emb_result.passed:
        raise AssertionError(f"final embedding mismatch in batch {batch_index}")

    print("\n[4/4] Batch summary")
    batch_passed = all(r.passed for r in results)

    for result in results:
        print(
            f"  {result.name:24s}: "
            f"{'PASS' if result.passed else 'FAIL'}",
            flush=True,
        )

    print(
        f"\n[Batch {batch_index}] RESULT: "
        f"{'PASS ✅' if batch_passed else 'FAIL ❌'}",
        flush=True,
    )

    return {
        "batch_index": batch_index,
        "mp_ids": list(mp_ids),
        "n_graphs": len(graphs),
        "n_atoms_total": int(old_embedding.shape[0]),
        "embedding_shape": list(old_embedding.shape),
        "passed": batch_passed,
        "fields": [asdict(r) for r in results],
        "embedding_max_abs_error": emb_result.max_abs_error,
        "embedding_mean_abs_error": emb_result.mean_abs_error,
    }


@torch.no_grad()
def benchmark_function(
    fn,
    device: torch.device,
    warmup: int,
    repeat: int,
) -> float:
    for _ in range(warmup):
        _ = fn()

    synchronize(device)

    t0 = time.perf_counter()

    for _ in range(repeat):
        _ = fn()

    synchronize(device)

    elapsed = time.perf_counter() - t0
    return elapsed / repeat


@torch.no_grad()
def benchmark_old_vs_new(
    model: CHGNet,
    graphs: Sequence[Any],
    device: torch.device,
    warmup: int,
    repeat: int,
) -> Dict[str, float]:
    print("\n" + "=" * 100)
    print("BENCHMARK")
    print("=" * 100)
    print(
        f"n_graphs={len(graphs)}, warmup={warmup}, repeat={repeat}",
        flush=True,
    )

    old_from_graphs_s = benchmark_function(
        lambda: build_old(model, graphs),
        device=device,
        warmup=warmup,
        repeat=repeat,
    )

    new_from_graphs_s = benchmark_function(
        lambda: build_new(model, graphs),
        device=device,
        warmup=warmup,
        repeat=repeat,
    )

    old_full_s = benchmark_function(
        lambda: compute_embedding(model, build_old(model, graphs)),
        device=device,
        warmup=warmup,
        repeat=repeat,
    )

    new_full_s = benchmark_function(
        lambda: compute_embedding(model, build_new(model, graphs)),
        device=device,
        warmup=warmup,
        repeat=repeat,
    )

    from_graphs_speedup = old_from_graphs_s / new_from_graphs_s
    full_speedup = old_full_s / new_full_s

    print(
        f"from_graphs old       : {old_from_graphs_s * 1000:.3f} ms",
        flush=True,
    )
    print(
        f"from_graphs batch: {new_from_graphs_s * 1000:.3f} ms",
        flush=True,
    )
    print(
        f"from_graphs speedup   : {from_graphs_speedup:.3f}x",
        flush=True,
    )

    print()

    print(
        f"graph + embedding old : {old_full_s * 1000:.3f} ms",
        flush=True,
    )
    print(
        f"graph + embedding new : {new_full_s * 1000:.3f} ms",
        flush=True,
    )
    print(
        f"end-to-end speedup    : {full_speedup:.3f}x",
        flush=True,
    )

    return {
        "old_from_graphs_ms": old_from_graphs_s * 1000,
        "new_from_graphs_ms": new_from_graphs_s * 1000,
        "from_graphs_speedup": from_graphs_speedup,
        "old_graph_plus_embedding_ms": old_full_s * 1000,
        "new_graph_plus_embedding_ms": new_full_s * 1000,
        "graph_plus_embedding_speedup": full_speedup,
    }


def main() -> None:
    args = parse_args()

    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    if args.num_batches < 1:
        raise ValueError("--num-batches must be >= 1")
    if args.warmup < 0:
        raise ValueError("--warmup must be >= 0")
    if args.repeat < 1:
        raise ValueError("--repeat must be >= 1")

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(args.device)

    if device.type == "npu" and torch_npu is None:
        raise RuntimeError(
            "NPU device requested but torch_npu could not be imported."
        )

    if not os.path.exists(args.encoder_path):
        raise FileNotFoundError(
            f"CHGNet checkpoint not found: {args.encoder_path}"
        )

    if not os.path.exists(args.data_path):
        raise FileNotFoundError(
            f"Data pickle not found: {args.data_path}"
        )

    if not hasattr(BatchedGraph, "from_graphs_batch"):
        raise AttributeError(
            "\nBatchedGraph.from_graphs_batch() does not exist.\n"
            "Please add the batch implementation to "
            "Model/chgnet_lib/model/model_embedding.py first."
        )

    print("=" * 100)
    print("BatchedGraph old-vs-batch equivalence test")
    print("=" * 100)
    print(f"device             : {device}")
    print(f"encoder_path       : {args.encoder_path}")
    print(f"data_path          : {args.data_path}")
    print(f"batch_size         : {args.batch_size}")
    print(f"num_batches        : {args.num_batches}")
    print(f"rtol/atol          : {args.rtol:g} / {args.atol:g}")
    print(
        f"embedding rtol/atol: "
        f"{args.embedding_rtol:g} / {args.embedding_atol:g}"
    )
    print(f"seed               : {args.seed}")
    print("=" * 100)

    # ------------------------------------------------------------------
    # Load the SAME CHGNet implementation used by current MatterChat.
    # ------------------------------------------------------------------
    print("\n[Model] loading CHGNet...", flush=True)
    model = CHGNet.from_file(args.encoder_path)
    model = model.to(device)
    model.eval()

    for p in model.parameters():
        p.requires_grad_(False)

    # Match the graph cutoffs of the loaded model instead of hard-coding them.
    converter = CrystalGraphConverter(
        atom_graph_cutoff=float(model.graph_converter.atom_graph_cutoff),
        bond_graph_cutoff=float(model.graph_converter.bond_graph_cutoff),
    )

    print(
        "[Model] loaded. "
        f"atom_graph_cutoff={model.graph_converter.atom_graph_cutoff}, "
        f"bond_graph_cutoff={model.graph_converter.bond_graph_cutoff}",
        flush=True,
    )

    items = load_material_items(args.data_path)

    # Randomize once, then consume deterministic batches.
    indices = list(range(len(items)))
    random.shuffle(indices)

    requested = args.batch_size * args.num_batches
    if requested > len(indices):
        print(
            f"[WARN] requested {requested} samples but only {len(indices)} are "
            "available; batches will consume as many as possible.",
            flush=True,
        )

    all_batch_reports: List[Dict[str, Any]] = []
    cursor = 0
    last_graphs = None

    for batch_index in range(args.num_batches):
        # Graph conversion may reject a few structures, so take a small reserve.
        candidate_count = min(
            args.batch_size * 2,
            len(indices) - cursor,
        )

        if candidate_count <= 0:
            print("[WARN] no more materials available; stopping.", flush=True)
            break

        selected_indices = indices[cursor : cursor + candidate_count]
        cursor += candidate_count

        candidate_items = [items[i] for i in selected_indices]

        mp_ids, graphs = build_graph_batch(
            candidate_items,
            converter=converter,
            device=device,
            on_isolated_atoms=args.on_isolated_atoms,
        )

        # Keep the tested batch size stable if enough valid graphs exist.
        mp_ids = mp_ids[: args.batch_size]
        graphs = graphs[: args.batch_size]

        if not graphs:
            print(
                f"[WARN] batch {batch_index}: no valid graphs; skip.",
                flush=True,
            )
            continue

        report = compare_one_batch(
            model=model,
            graphs=graphs,
            mp_ids=mp_ids,
            rtol=args.rtol,
            atol=args.atol,
            embedding_rtol=args.embedding_rtol,
            embedding_atol=args.embedding_atol,
            batch_index=batch_index,
            fail_fast=args.fail_fast,
        )

        all_batch_reports.append(report)
        last_graphs = graphs

    if not all_batch_reports:
        raise RuntimeError("No batches were successfully tested.")

    # ------------------------------------------------------------------
    # Global summary
    # ------------------------------------------------------------------
    num_passed = sum(int(x["passed"]) for x in all_batch_reports)
    num_failed = len(all_batch_reports) - num_passed

    max_embedding_error = max(
        float(x["embedding_max_abs_error"] or 0.0)
        for x in all_batch_reports
    )

    print("\n" + "#" * 100)
    print("GLOBAL CORRECTNESS SUMMARY")
    print("#" * 100)
    print(f"batches tested            : {len(all_batch_reports)}")
    print(f"batches passed            : {num_passed}")
    print(f"batches failed            : {num_failed}")
    print(f"global max embedding error: {max_embedding_error:.8e}")
    print(
        "OVERALL RESULT            : "
        + ("PASS ✅" if num_failed == 0 else "FAIL ❌")
    )
    print("#" * 100)

    benchmark_report = None

    if args.benchmark:
        if last_graphs is None:
            raise RuntimeError("No valid graph batch is available for benchmark.")

        benchmark_report = benchmark_old_vs_new(
            model=model,
            graphs=last_graphs,
            device=device,
            warmup=args.warmup,
            repeat=args.repeat,
        )

    final_report = {
        "device": str(device),
        "encoder_path": args.encoder_path,
        "data_path": args.data_path,
        "batch_size": args.batch_size,
        "requested_num_batches": args.num_batches,
        "actual_num_batches": len(all_batch_reports),
        "rtol": args.rtol,
        "atol": args.atol,
        "embedding_rtol": args.embedding_rtol,
        "embedding_atol": args.embedding_atol,
        "num_passed": num_passed,
        "num_failed": num_failed,
        "global_max_embedding_error": max_embedding_error,
        "passed": num_failed == 0,
        "batches": all_batch_reports,
        "benchmark": benchmark_report,
    }

    if args.report_json:
        report_dir = os.path.dirname(os.path.abspath(args.report_json))
        os.makedirs(report_dir, exist_ok=True)

        with open(args.report_json, "w", encoding="utf-8") as f:
            json.dump(
                final_report,
                f,
                indent=2,
                ensure_ascii=False,
            )

        print(f"\n[Report] saved to: {args.report_json}", flush=True)

    if num_failed != 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
    """python test_batch_graph.py \
    --data-path ./dataset/Material_data_postprocess1_out_correct_val.pkl \
    --encoder-path ./Model/chgnet_lib/pretrained/e30f77s348m32.pth.tar \
    --device npu:0 \
    --batch-size 16 \
    --num-batches 4 \
    --benchmark \
    --warmup 5 \
    --repeat 20 \
    --report-json ./from_graphs_test_report.json
    """