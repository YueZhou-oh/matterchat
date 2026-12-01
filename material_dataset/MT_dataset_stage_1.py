"""Reconstructed MatterChat Stage-1 graph/text dataset."""

from __future__ import annotations

import pickle
from typing import Any, Dict

from torch.utils.data import Dataset

from .templates import stage1_description

from torch.utils.data import Dataset, get_worker_info
from Model.chgnet_lib.graph import CrystalGraphConverter
from Model.chgnet_lib.model.model_embedding import MACEGraphBuilder

class Stage1GraphDataset(Dataset):
    def __init__(
        self,
        base_dataset,
        atom_graph_cutoff=5,
        bond_graph_cutoff=3,
    ):
        self.base_dataset = base_dataset
        self.atom_graph_cutoff = atom_graph_cutoff
        self.bond_graph_cutoff = bond_graph_cutoff

        # 每个 worker 懒初始化自己的 converter
        self._converter = None

    def _get_converter(self):
        if self._converter is None:
            self._converter = CrystalGraphConverter(
                atom_graph_cutoff=self.atom_graph_cutoff,
                bond_graph_cutoff=self.bond_graph_cutoff,
            )
        return self._converter

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        sample = self.base_dataset[idx]

        structure = sample["structure"]

        graph = self._get_converter()(structure)

        return {
            **sample,
            "graph": graph,
        }

class Stage1MACEGraphDataset(Dataset):
    """Build MACE AtomicData in DataLoader workers.

    Only lightweight MACE graph metadata is stored in the Dataset.  Each worker
    lazily creates its own MACEGraphBuilder; the MACE neural network itself
    remains exclusively in the trainer process/NPU.
    """

    def __init__(self, base_dataset, *, r_max, atomic_numbers, heads, head):
        self.base_dataset = base_dataset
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

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        sample = self.base_dataset[idx]
        try:
            graph = self._get_builder()(sample["structure"])
        except Exception as exc:
            raise RuntimeError(
                f"MACE graph construction failed for mp_id={sample.get('mp_id')}"
            ) from exc

        return {
            **sample,
            "graph": graph,
        }


class MT_Dataset_stage_1(Dataset):
    def __init__(
        self,
        material_data_dir: str,
        *,
        seed: int = 23,
        limit: int | None = None,
    ) -> None:
        with open(material_data_dir, "rb") as f:
            self.data: Dict[str, Dict[str, Any]] = pickle.load(f)
        self.mp_ids = list(self.data.keys())
        if limit is not None:
            self.mp_ids = self.mp_ids[: int(limit)]
        self.seed = int(seed)

        required = {"structure", "reduced_formula", "space_group", "crystal_system"}
        if self.mp_ids:
            missing = required.difference(self.data[self.mp_ids[0]])
            if missing:
                raise KeyError(f"First sample is missing required Stage-1 fields: {sorted(missing)}")

    def __len__(self) -> int:
        return len(self.mp_ids)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        mp_id = self.mp_ids[index]
        sample = self.data[mp_id]
        return {
            "mp_id": mp_id,
            "structure": sample["structure"],
            "text_input": stage1_description(sample, mp_id=mp_id, seed=self.seed),
        }


def collate_stage1(batch):
    return {
        "mp_id": [x["mp_id"] for x in batch],
        "structure": [x["structure"] for x in batch],
        "text_input": [x["text_input"] for x in batch],
    }


def collate_stage1_graph(batch):
    return {
        "graph": [
            item["graph"]
            for item in batch
        ],
        "text_input": [
            item["text_input"]
            for item in batch
        ],
    }

# Alias used by some older project code.
collate_dataset = collate_stage1