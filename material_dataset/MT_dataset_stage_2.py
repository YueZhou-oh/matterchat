"""Reconstructed MatterChat Stage-2 instruction-tuning dataset.

Key data-path optimization in this version
------------------------------------------
- ``Dataset.__getitem__`` still returns the raw pymatgen Structure plus Q/A metadata.
- ``Stage2GraphCollator`` runs inside DataLoader workers when ``num_workers > 0``.
  It converts Structure -> CrystalGraph before the batch reaches the training process.
- The collator de-duplicates repeated mp_id values within a batch, so one material is
  converted only once even if several of its 12 Stage-2 tasks land in the same batch.
- No unbounded cross-batch graph cache is kept, avoiding very large worker memory use.

The original release imports this module but does not ship it. This version can
operate directly from Material_data_postprocess1_out_correct_train.pkl. It also
accepts the four positional arguments used by the released train_matterchat.py;
when reconstructed Q/A/mapping files exist they can override templates/metadata.
"""

from __future__ import annotations

import json
import pickle
import random
from typing import Any, Dict, List, Sequence

from torch.utils.data import Dataset, get_worker_info

from Model.chgnet_lib.graph import CrystalGraphConverter
from Model.chgnet_lib.model.model_embedding import MACEGraphBuilder
from .templates import (
    ANSWER_TEMPLATES,
    QUESTION_TEMPLATES,
    TASK_ORDER,
    render_qa,
)


class MT_Dataset_stage_2(Dataset):
    def __init__(
        self,
        material_data_dir: str,
        question_data_dir: str | None = None,
        answer_data_dir: str | None = None,
        task_mapping_dir: str | None = None,
        *,
        tasks: Sequence[str] | None = None,
        template_sampling: str = "deterministic",
        seed: int = 23,
        numeric_precision: int | None = 5,
        include_units: bool = True,
        limit_materials: int | None = None,
    ) -> None:
        with open(material_data_dir, "rb") as f:
            self.data: Dict[str, Dict[str, Any]] = pickle.load(f)

        self.question_templates = {
            k: list(v) for k, v in QUESTION_TEMPLATES.items()
        }
        self.answer_templates = {
            k: list(v) for k, v in ANSWER_TEMPLATES.items()
        }

        if question_data_dir:
            try:
                with open(question_data_dir, "r", encoding="utf-8") as f:
                    q = json.load(f)
                if isinstance(q, dict) and all(
                    isinstance(v, list) for v in q.values()
                ):
                    self.question_templates.update(q)
            except FileNotFoundError:
                pass

        if answer_data_dir:
            try:
                with open(answer_data_dir, "r", encoding="utf-8") as f:
                    a = json.load(f)
                if isinstance(a, dict) and all(
                    isinstance(v, list) for v in a.values()
                ):
                    self.answer_templates.update(a)
            except FileNotFoundError:
                pass

        mapping_meta = None
        if task_mapping_dir:
            try:
                with open(task_mapping_dir, "rb") as f:
                    mapping_meta = pickle.load(f)
            except FileNotFoundError:
                mapping_meta = None

        if tasks is None:
            if isinstance(mapping_meta, dict) and "tasks" in mapping_meta:
                tasks = mapping_meta["tasks"]
            else:
                tasks = TASK_ORDER

        self.tasks: List[str] = list(tasks)
        unknown = [
            t for t in self.tasks
            if t not in QUESTION_TEMPLATES
        ]
        if unknown:
            raise ValueError(f"Unknown tasks: {unknown}")

        if isinstance(mapping_meta, dict) and "mp_ids" in mapping_meta:
            self.mp_ids = [
                x for x in mapping_meta["mp_ids"]
                if x in self.data
            ]
        else:
            self.mp_ids = list(self.data.keys())

        if limit_materials is not None:
            self.mp_ids = self.mp_ids[: int(limit_materials)]

        self.template_sampling = template_sampling
        if template_sampling not in {
            "deterministic",
            "random",
            "first",
        }:
            raise ValueError(
                "template_sampling must be deterministic, random, or first"
            )

        self.seed = int(
            seed
            if mapping_meta is None
            else mapping_meta.get("template_seed", seed)
            if isinstance(mapping_meta, dict)
            else seed
        )
        self.numeric_precision = numeric_precision
        self.include_units = bool(include_units)

        if self.mp_ids:
            first = self.data[self.mp_ids[0]]
            required = {"structure", *self.tasks}
            missing = required.difference(first)
            if missing:
                raise KeyError(
                    "First sample is missing required Stage-2 fields: "
                    f"{sorted(missing)}"
                )

    def __len__(self) -> int:
        # Reconstructed choice: exactly one example for each material x task.
        return len(self.mp_ids) * len(self.tasks)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        task_idx = index % len(self.tasks)
        material_idx = index // len(self.tasks)

        task = self.tasks[task_idx]
        mp_id = self.mp_ids[material_idx]
        sample = self.data[mp_id]

        if self.template_sampling == "first":
            template_index = 0
        elif self.template_sampling == "random":
            n = min(
                len(self.question_templates[task]),
                len(self.answer_templates[task]),
            )
            template_index = random.randrange(n)
        else:
            template_index = None

        # render_qa uses the published built-ins. If reconstructed JSON files
        # override templates, render using the same selected index locally.
        if (
            self.question_templates[task] == QUESTION_TEMPLATES[task]
            and self.answer_templates[task] == ANSWER_TEMPLATES[task]
        ):
            question, answer, chosen = render_qa(
                mp_id,
                sample,
                task,
                template_index=template_index,
                seed=self.seed,
                numeric_precision=self.numeric_precision,
                include_units=self.include_units,
            )
        else:
            from .templates import (
                format_attribute,
                stable_template_index,
            )

            n = min(
                len(self.question_templates[task]),
                len(self.answer_templates[task]),
            )
            if template_index is None:
                template_index = stable_template_index(
                    mp_id,
                    task,
                    n,
                    self.seed,
                )

            chosen = template_index % n
            question = self.question_templates[task][chosen]
            attribute = format_attribute(
                task,
                sample[task],
                numeric_precision=self.numeric_precision,
                include_units=self.include_units,
            )
            answer = self.answer_templates[task][chosen].format(
                attribute=attribute
            )

        # IMPORTANT:
        # Keep Structure here. With num_workers > 0, __getitem__ and the
        # collate function run in the worker process. The Structure is replaced
        # by a CrystalGraph inside Stage2GraphCollator before IPC to the trainer.
        return {
            "mp_id": mp_id,
            "task": task,
            "template_index": chosen,
            "structure": sample["structure"],
            "text_input": question,
            "text": answer,
        }


class Stage2GraphCollator:
    """Convert Stage-2 Structures to CrystalGraphs in DataLoader workers.

    The converter is constructed lazily. Therefore every worker owns one CPU
    CrystalGraphConverter and persistent workers can reuse it across batches.

    Notes
    -----
    * With ``num_workers > 0`` this work happens in DataLoader worker processes.
    * With ``num_workers == 0`` PyTorch necessarily calls the collator in the
      training process; the returned format is still identical.
    * Duplicate mp_ids inside a batch share one converted CrystalGraph object
      during collation. Serialization to the trainer remains normal PyTorch IPC.
    """

    def __init__(
        self,
        atom_graph_cutoff: float = 5.0,
        bond_graph_cutoff: float = 3.0,
        on_isolated_atoms: str = "error",
    ) -> None:
        if on_isolated_atoms not in {"ignore", "warn", "error"}:
            raise ValueError(
                "on_isolated_atoms must be ignore, warn, or error"
            )

        self.atom_graph_cutoff = float(atom_graph_cutoff)
        self.bond_graph_cutoff = float(bond_graph_cutoff)
        self.on_isolated_atoms = on_isolated_atoms

        # Lazy, per-worker state. Do not create large/cuda objects here.
        self._converter = None

    def _get_converter(self) -> CrystalGraphConverter:
        if self._converter is None:
            self._converter = CrystalGraphConverter(
                atom_graph_cutoff=self.atom_graph_cutoff,
                bond_graph_cutoff=self.bond_graph_cutoff,
            )
        return self._converter

    def __call__(self, batch):
        converter = self._get_converter()

        # Deduplicate conversion within this batch. This matters because each
        # material has 12 logical Stage-2 task examples.
        graph_by_mp_id = {}
        error_by_mp_id = {}

        for item in batch:
            mp_id = item["mp_id"]
            if mp_id in graph_by_mp_id or mp_id in error_by_mp_id:
                continue

            try:
                graph = converter(
                    item["structure"],
                    graph_id=mp_id,
                    mp_id=mp_id,
                    on_isolated_atoms=self.on_isolated_atoms,
                )
                if graph is None:
                    raise ValueError(
                        "CrystalGraphConverter returned None"
                    )
                graph_by_mp_id[mp_id] = graph
            except (Exception, SystemExit) as exc:
                error_by_mp_id[mp_id] = repr(exc)

        valid = [
            item for item in batch
            if item["mp_id"] in graph_by_mp_id
        ]

        if not valid:
            worker = get_worker_info()
            worker_id = worker.id if worker is not None else "main"
            raise RuntimeError(
                "All Stage-2 structures in this batch failed graph conversion; "
                f"worker={worker_id}, errors={error_by_mp_id}"
            )

        if error_by_mp_id:
            worker = get_worker_info()
            worker_id = worker.id if worker is not None else "main"
            print(
                "[Stage2GraphCollator] skipped graph-conversion failures "
                f"in worker {worker_id}: {error_by_mp_id}",
                flush=True,
            )

        return {
            "mp_id": [x["mp_id"] for x in valid],
            "task": [x["task"] for x in valid],
            "template_index": [x["template_index"] for x in valid],
            # Main process receives CrystalGraph, not pymatgen Structure.
            "graph": [graph_by_mp_id[x["mp_id"]] for x in valid],
            "text_input": [x["text_input"] for x in valid],
            "text": [x["text"] for x in valid],
            "graph_conversion_dropped": len(batch) - len(valid),
        }
    

class Stage2MACEGraphCollator:
    """Convert Structure -> MACE AtomicData inside DataLoader workers.

    Conversion is de-duplicated by mp_id within the local batch, mirroring the
    optimized CHGNet collator.  Any MACE conversion failure is fail-fast: silent
    sample dropping would change per-rank batch cardinality and can corrupt DDP
    accumulation/metrics.
    """

    def __init__(self, *, r_max, atomic_numbers, heads, head):
        self.builder_kwargs = {
            "r_max": float(r_max),
            "atomic_numbers": list(atomic_numbers),
            "heads": list(heads),
            "head": str(head),
        }
        self._builder = None

    def _get_builder(self):
        if self._builder is None:
            self._builder = MACEGraphBuilder(**self.builder_kwargs)
        return self._builder

    def __call__(self, batch):
        builder = self._get_builder()
        graph_by_mp_id = {}

        for item in batch:
            mp_id = item["mp_id"]
            if mp_id in graph_by_mp_id:
                continue
            try:
                graph_by_mp_id[mp_id] = builder(item["structure"])
            except Exception as exc:
                worker = get_worker_info()
                worker_id = worker.id if worker is not None else "main"
                raise RuntimeError(
                    "MACE graph construction failed; "
                    f"worker={worker_id}, mp_id={mp_id}, task={item.get('task')}"
                ) from exc

        return {
            "mp_id": [x["mp_id"] for x in batch],
            "task": [x["task"] for x in batch],
            "template_index": [x["template_index"] for x in batch],
            "graph": [graph_by_mp_id[x["mp_id"]] for x in batch],
            "text_input": [x["text_input"] for x in batch],
            "text": [x["text"] for x in batch],
            "graph_conversion_dropped": 0,
        }


# Backward-compatible default collate entrypoint.
# The training script below uses Stage2GraphCollator explicitly so cutoffs can
# be taken from the actual CHGNet instance.
_default_graph_collator = Stage2GraphCollator()


def collate_dataset(batch):
    return _default_graph_collator(batch)
