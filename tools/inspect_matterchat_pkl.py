#!/usr/bin/env python
from __future__ import annotations

import argparse
import pickle
from collections import Counter

from material_dataset.templates import TASK_ORDER, render_qa, stage1_description


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pkl")
    ap.add_argument("--n", type=int, default=3)
    args = ap.parse_args()
    with open(args.pkl, "rb") as f:
        data = pickle.load(f)
    print(f"materials: {len(data):,}")
    ids = list(data)[: args.n]
    missing = Counter()
    for mp_id, sample in data.items():
        for key in ["structure", "reduced_formula", "space_group", "crystal_system", *TASK_ORDER[3:]]:
            if key not in sample:
                missing[key] += 1
    print("missing fields:", dict(missing))
    for mp_id in ids:
        s = data[mp_id]
        print("\n===", mp_id, "===")
        print("Stage1:", stage1_description(s, mp_id))
        for task in TASK_ORDER:
            q, a, idx = render_qa(mp_id, s, task)
            print(f"[{task} template={idx}] Q: {q}")
            print(f"[{task}] A: {a}")


if __name__ == "__main__":
    main()
