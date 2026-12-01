#!/usr/bin/env python
"""Generate reconstructed stand-ins for the three missing Stage-2 data files.

These files are *not* claimed to have the authors' original byte format.  They
encode the published template families and a compact material/task mapping that
our reconstructed MT_Dataset_stage_2 understands.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle

from material_dataset.templates import ANSWER_TEMPLATES, QUESTION_TEMPLATES, TASK_ORDER


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_pkl", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=23)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.train_pkl, "rb") as f:
        data = pickle.load(f)

    q_path = os.path.join(args.out_dir, "train_stage2_Q.json")
    a_path = os.path.join(args.out_dir, "train_stage2_A.json")
    m_path = os.path.join(args.out_dir, "material_task_mapping_no_vasp.pkl")

    with open(q_path, "w", encoding="utf-8") as f:
        json.dump(QUESTION_TEMPLATES, f, ensure_ascii=False, indent=2)
    with open(a_path, "w", encoding="utf-8") as f:
        json.dump(ANSWER_TEMPLATES, f, ensure_ascii=False, indent=2)
    mapping = {
        "_format": "matterchat_reimplementation_v1",
        "mp_ids": list(data.keys()),
        "tasks": TASK_ORDER,
        "template_seed": args.seed,
        "note": "Compact reconstructed mapping; not the unreleased author file format.",
    }
    with open(m_path, "wb") as f:
        pickle.dump(mapping, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(q_path)
    print(a_path)
    print(m_path)
    print(f"materials={len(data):,}, tasks={len(TASK_ORDER)}, logical examples={len(data)*len(TASK_ORDER):,}")


if __name__ == "__main__":
    main()
