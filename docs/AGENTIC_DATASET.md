# MatterChat tool-calling dataset

Each JSONL row contains a user request with a relative CIF path, an assistant function call, a linked tool response, and a final answer. The conversation and tool fields follow the [Nemotron interactive agent example](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v2/viewer/default/interactive_agent?row=0). Arguments and tool responses are JSON-encoded strings. For SFT, pass `messages` and `tools` to a tool-capable chat template; supervise assistant turns and exclude tool responses and evaluation metadata from the loss.

The [training preview](../examples/agentic/train-preview) contains all nine tasks for the first real training material, mp-1177743. It uses reference simulation. Crystal structure and property labels are derived from Tang's [MatterChat release](https://zenodo.org/records/18735881), CC BY 4.0; the CIF serialization, prompts, and conversations are derived representations.

## Build from labels

From the repository root in your pymatgen environment, run once per original split. The output directory must be new. Each CIF is written once and shared across that material's questions. The published train/validation assignment is preserved when the matching pickle and split name are provided.

```bash
python -m tools.build_agentic_dataset \
  --input dataset/Material_data_postprocess1_out_correct_train.pkl \
  --split train --output agentic/train --reference-simulation

python -m tools.build_agentic_dataset \
  --input dataset/Material_data_postprocess1_out_correct_val.pkl \
  --split val --output agentic/val --reference-simulation
```

Use `--limit 10` for a smoke test or select a subset with `--tasks is_metal bandgap`. The default emits one conversation per material and labeled task. A stable hash of material ID, task and seed selects a question from the existing prompt families, a path phrasing and an explicitly requested backend. Each call takes `structure_path` (relative to the split directory) and `property` (one of the following enum values).

| Property argument | Target |
|---|---|
| is_metal | Metal or non-metal |
| direct_bandgap | Direct or indirect |
| stable | Thermodynamic stability label |
| exp_observe | Experimental observation label in the source data |
| is_magnetic | Magnetic or non-magnetic |
| magnetic_order | Magnetic ordering category, including the source's None label |
| formation_energy | eV/atom |
| energy_above_hull | eV/atom |
| bandgap | eV |

Reference simulation puts the stored label in the tool response with `source=reference_simulation` and presents it as a reference label in the final answer. Missing Boolean and numeric labels (Python None) are skipped and counted in `summary.json`. Numeric labels use the repository's five-decimal formatting. Training and validation examples must stay in separate files.

## Build from actual tool executions

Use `--predictor-config predictor.yaml` in place of `--reference-simulation`. This loads the repo's Stage-2 inference model once, advertises the configured backend, reads the exported CIF for each call, and records the generated text. The final assistant answer reports the returned prediction even when it disagrees with the reference. The gold answer remains in metadata for evaluation. Run each backend separately with its matching trained checkpoint and a distinct output directory.

```yaml
encoder_type: chgnet  # or mace
encoder_path: /path/to/matching/encoder
ckpt_path: /path/to/matching/stage2.ckpt
llm_type: mistral
llm_model_path: /path/to/Mistral-7B-Instruct-v0.3
```

The two tools are **MatterChat property predictors backed by CHGNet or MACE**. The Stage-2 checkpoint supplies the learned property prediction capability. Stock interatomic potentials alone do not provide all nine outputs. Experimental observation is a predicted dataset class; an experimental confirmation requires external evidence. Inference uses the repository evaluator's device selection and model dependencies.

To replay a checkpoint-backed call in Python:

```python
import json
from pathlib import Path
from tools.build_agentic_dataset import load_predictor, tool_name

backend, predict = load_predictor(Path("predictor.yaml"))
root = Path("agentic/live-train")
with (root / "records.jsonl").open() as f:
    row = json.loads(next(f))
call = row["messages"][2]["tool_calls"][0]["function"]
assert call["name"] == tool_name(backend)
result = predict(root, **json.loads(call["arguments"]))
```
