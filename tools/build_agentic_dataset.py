"""Export one MatterChat split as CIFs and tool-calling SFT JSONL."""
import argparse
from collections import Counter
import json
import math
import os
import pickle
import re
import tempfile
from pathlib import Path
from types import SimpleNamespace

from material_dataset.templates import QUESTION_TEMPLATES, format_attribute, stable_template_index

TASKS = (
    "is_metal", "direct_bandgap", "stable", "exp_observe", "is_magnetic",
    "magnetic_order", "formation_energy", "energy_above_hull", "bandgap",
)
BACKENDS = ("chgnet", "mace")
NUMERIC = {"formation_energy", "energy_above_hull", "bandgap"}
BINARY = {"is_metal", "direct_bandgap", "stable", "exp_observe", "is_magnetic"}


def tool_name(backend):
    return f"predict_with_matterchat_{backend}"


def tool_schema(backend):
    return {
        "type": "function",
        "function": {
            "name": tool_name(backend),
            "description": (
                f"Estimate one property with a trained MatterChat {backend.upper()}-encoder "
                "checkpoint. Experimental observation is a predicted dataset class."
            ),
            "parameters": {
                "type": "object", "additionalProperties": False,
                "properties": {
                    "structure_path": {"type": "string", "description": "CIF path relative to the dataset root."},
                    "property": {"type": "string", "enum": list(TASKS)},
                },
                "required": ["structure_path", "property"],
            },
        },
    }


def load_predictor(config_path):
    """Load a matching encoder, bridge checkpoint and LLM once per export."""
    import yaml
    from eval_matterchat_stage2 import choose_device, load_model
    from pymatgen.core import Structure

    config = yaml.safe_load(config_path.read_text())
    backend = config["encoder_type"]
    if backend not in BACKENDS:
        raise ValueError(f"Unknown encoder_type: {backend}")
    args = SimpleNamespace(**{
        "llm_type": "mistral", "num_query_token": 32, "max_txt_len": 512,
        "max_output_txt_len": 1024, **config,
    })
    module = load_model(args, choose_device(0))

    def predict(root, structure_path, property):
        if property not in TASKS:
            raise ValueError(f"Unknown property: {property}")
        path = (root / structure_path).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("CIF outside the dataset root")
        structure = Structure.from_file(path)
        output = module.model.generate({
            "material_sample": structure, "prompt": QUESTION_TEMPLATES[property][0],
        })[0].strip()
        if not output:
            raise ValueError(f"Empty prediction for {structure_path}, {property}")
        return output

    return backend, predict


def reference_text(record, task):
    value = record[task]
    if task in BINARY:
        # Accept numpy.bool_ as well as Python bools from the released pickle.
        if hasattr(value, "item"):
            value = value.item()
        if not isinstance(value, bool):
            raise ValueError(f"Invalid boolean {task}={value!r}")
    if task in NUMERIC and not math.isfinite(float(value)):
        raise ValueError(f"Non-finite {task}={value!r}")
    return format_attribute(task, value)


def conversation(key, task, seed, split, backends, predict, root, reference):
    path = f"cifs/{key}.cif"
    backend = backends[stable_template_index(key, task + "/backend", len(backends), seed)]
    questions = QUESTION_TEMPLATES[task]
    question = questions[stable_template_index(key, task, len(questions), seed)]
    # Route by an explicit request when multiple backends can perform the same task.
    prompts = (
        f"Use the {backend.upper()}-backed MatterChat predictor on {path}. {question}",
        f"{question} Structure file: {path}. Run MatterChat with {backend.upper()}.",
        f"For {path}, use MatterChat ({backend.upper()} encoder). {question}",
    )
    prompt = prompts[stable_template_index(key, task + "/prompt", len(prompts), seed)]
    args = {"structure_path": path, "property": task}
    if predict is None:
        origin = "reference_simulation"
        output = reference
        final = f"The MatterChat reference label for this structure is {output}."
    else:
        origin = "checkpoint_prediction"
        output = predict(root, **args)
        final = f"The {backend.upper()}-backed MatterChat model predicts: {output}"
    call_id = f"call_{key}_{task}"
    tool_response = {"source": origin, "property": task, "result": output}
    return {
        "tools": [tool_schema(b) for b in backends], "parallel_tool_calls": False,
        "messages": [
            {"role": "system", "content": "Use the requested predictor. Report the tool result and distinguish model estimates from reference labels."},
            {"role": "user", "content": prompt},
            {"role": "assistant", "tool_calls": [{"id": call_id, "type": "function",
                "function": {"name": tool_name(backend), "arguments": json.dumps(args)}}]},
            {"role": "tool", "tool_call_id": call_id, "content": json.dumps(tool_response)},
            {"role": "assistant", "content": final},
        ],
        "metadata": {"source_key": key, "split": split, "task": task, "backend": backend,
                     "result_source": origin, "reference": reference},
    }


def export(records, root, split, seed, tasks, backends, predict=None, limit=None):
    from pymatgen.io.cif import CifWriter

    if root.exists():
        raise FileExistsError(f"Choose a new output directory: {root}")
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as temp:
        bundle = Path(temp) / "bundle"
        (bundle / "cifs").mkdir(parents=True)
        rows = 0
        missing = Counter()
        with (bundle / "records.jsonl").open("w", encoding="utf-8") as stream:
            for i, (key, record) in enumerate(records.items()):
                if limit is not None and i >= limit:
                    break
                if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", key):
                    raise ValueError(f"Invalid material key: {key!r}")
                CifWriter(record["structure"], symprec=None).write_file(bundle / "cifs" / f"{key}.cif")
                for task in tasks:
                    if record[task] is None and task != "magnetic_order":
                        missing[task] += 1
                        continue
                    ref = reference_text(record, task)
                    row = conversation(key, task, seed, split, backends, predict, bundle, ref)
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    rows += 1
        summary = {"split": split, "rows": rows, "skipped_missing_labels": dict(missing)}
        (bundle / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        os.rename(bundle, root)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Trusted MatterChat material dictionary pickle")
    parser.add_argument("--output", required=True, type=Path, help="New split directory")
    parser.add_argument("--split", required=True, choices=["train", "val", "test"])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--reference-simulation", action="store_true")
    source.add_argument("--predictor-config", type=Path, help="YAML for a trained MatterChat predictor")
    parser.add_argument("--tasks", choices=TASKS, nargs="+", default=TASKS)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if len(set(args.tasks)) != len(args.tasks):
        parser.error("--tasks contains duplicates")
    backends, predict = BACKENDS, None
    if args.predictor_config:
        backend, predict = load_predictor(args.predictor_config)
        backends = (backend,)
    with args.input.open("rb") as stream:
        records = pickle.load(stream)
    count = export(records, args.output, args.split, args.seed, args.tasks, backends, predict, args.limit)
    print(f"Wrote {count:,} conversations to {args.output / 'records.jsonl'}")


if __name__ == "__main__":
    main()
