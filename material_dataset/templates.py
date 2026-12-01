"""MatterChat task templates reconstructed from the paper supplement.

The released archive references train_stage2_Q.json/train_stage2_A.json but does
not ship them.  This module embeds the published instruction/answer template
families so Stage-2 data can be generated directly from the released PKL.

Reconstruction choices that are *not* uniquely specified by the paper:
- one Q/A pair per material-task pair (12 pairs/material), rather than expanding
  every paraphrase;
- deterministic template selection by stable hash by default;
- numeric formatting and categorical verbalization below.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence


QUESTION_TEMPLATES: Dict[str, List[str]] = {
    "reduced_formula": [
        "What is the chemical formula for this material?",
        "Can you tell me the chemical formula of this material?",
        "Please provide the chemical formula for the material.",
        "What is the formula for this material?",
        "Could you tell me the formula of the material?",
        "What elements make up this material?",
        "How would you write the chemical formula of this material?",
        "What is the exact chemical formula of this material?",
        "Can you provide the chemical formula for this material?",
    ],
    "space_group": [
        "What is the space group for this material?",
        "To which space group does this material belong?",
        "Can you tell me the space group of this material?",
        "Please provide the space group for the material.",
        "What is the crystallographic space group of this material?",
        "How is the space group of this material classified?",
        "Can you specify the space group for this material?",
        "Could you tell me the space group classification of this material?",
        "Can you provide the space group information for this material?",
        "What is the space group number of this material?",
    ],
    "crystal_system": [
        "What is the crystal system of this material?",
        "Can you tell me the crystal system of this material?",
        "Please provide the crystal system for the material.",
        "What crystal system does this material belong to?",
        "How is the crystal system of this material classified?",
        "Can you specify the crystal system for this material?",
        "What is the crystallographic system of this material?",
        "Could you tell me the crystal system classification of this material?",
        "Which crystallographic system does this material belong to?",
    ],
    "is_metal": [
        "Is this material metal or non-metal?",
        "Can you tell me if this material is metal or not?",
        "What is the classification of this material: metal or non-metal?",
        "Is this material considered a metal?",
        "How is this material categorized: metal or non-metal?",
        "Could you specify if this material is metal or non-metal?",
        "Is the material metallic or non-metallic?",
        "Can you provide the classification of this material: metal or non-metal?",
        "Is this material identified as a metal or non-metal?",
        "What type of material is this: metal or non-metal?",
    ],
    "direct_bandgap": [
        "Does the material have a direct bandgap or indirect bandgap?",
        "Is the bandgap of this material direct or indirect?",
        "Can you tell me if this material has a direct or indirect bandgap?",
        "What type of bandgap does this material have: direct or indirect?",
        "Is this material characterized by a direct or indirect bandgap?",
        "Could you specify if the bandgap of this material is direct or indirect?",
        "Does this material exhibit a direct or indirect bandgap?",
        "Is the bandgap in this material direct or indirect?",
        "How is the bandgap of this material classified: direct or indirect?",
        "Is this a direct or indirect bandgap material?",
    ],
    "stable": [
        "Is this material stable?",
        "Can you tell me if this material is stable?",
        "What is the stability of this material?",
        "Please provide the stability information for this material.",
        "Is the material stable under standard conditions?",
        "Is this material thermodynamically stable?",
    ],
    "exp_observe": [
        "Is the material experimentally observed or not?",
        "Can you tell me if the material is observed in experiments?",
    ],
    "is_magnetic": [
        "Is the material magnetic or not?",
        "Is the material magnetic or non-magnetic?",
        "Can you tell me if this material is magnetic?",
        "What is the magnetic nature of this material?",
        "Is this material classified as magnetic?",
        "Does this material have magnetic properties?",
        "Is this a magnetic or non-magnetic material?",
    ],
    "magnetic_order": [
        "What is the magnetic order of the material?",
        "Can you tell me the magnetic order of this material?",
        "Could you specify the magnetic order of the material?",
        "What type of magnetic order does this material have?",
        "Please provide the magnetic ordering of the material.",
        "What is the magnetic arrangement in this material?",
        "Could you tell me the type of magnetic order of this material?",
    ],
    "bandgap": [
        "What is the bandgap of the material?",
        "Can you tell me the bandgap of this material?",
        "What is the energy bandgap for this material?",
        "Could you specify the bandgap of the material?",
        "Could you tell me the bandgap energy level of this material?",
    ],
    "formation_energy": [
        "Can you tell me the formation energy of this material?",
        "Please provide the formation energy for the material.",
        "What is the formation energy value for this material?",
        "How much is the formation energy of this material?",
        "Can you specify the formation energy of this material?",
    ],
    "energy_above_hull": [
        "Can you tell me the energy above hull of this material?",
        "Please provide the energy above hull for the material.",
        "What is the energy above the hull for this material?",
        "How much is the energy above hull for this material?",
        "Can you specify the energy above hull of this material?",
        "Could you tell me the energy above hull of the material?",
    ],
}

ANSWER_TEMPLATES: Dict[str, List[str]] = {
    "reduced_formula": [
        "The chemical formula for this material is {attribute}.",
        "The chemical formula of this material is {attribute}.",
        "The chemical formula for the material is {attribute}.",
        "The formula for this material is {attribute}.",
        "The formula of the material is {attribute}.",
        "The elements that make up this material are represented as {attribute}.",
        "The chemical formula of this material is written as {attribute}.",
        "The exact chemical formula of this material is {attribute}.",
        "The chemical formula for this material is {attribute}.",
    ],
    "space_group": [
        "The space group for this material is {attribute}.",
        "This material belongs to the space group {attribute}.",
        "The space group of this material is {attribute}.",
        "The space group for the material is {attribute}.",
        "The crystallographic space group of this material is {attribute}.",
        "The space group of this material is classified as {attribute}.",
        "The space group for this material is specified as {attribute}.",
        "The space group classification of this material is {attribute}.",
        "The space group information for this material is {attribute}.",
        "The space group number of this material is {attribute}.",
    ],
    "crystal_system": [
        "The crystal system of this material is {attribute}.",
        "The crystal system of this material is {attribute}.",
        "The crystal system for the material is {attribute}.",
        "This material belongs to the {attribute} crystal system.",
        "The crystal system of this material is classified as {attribute}.",
        "The crystal system for this material is specified as {attribute}.",
        "The crystallographic system of this material is {attribute}.",
        "The crystal system classification of this material is {attribute}.",
        "This material belongs to the {attribute} crystallographic system.",
    ],
    "is_metal": [
        "This material is classified as {attribute}.",
        "This material is a {attribute}.",
        "The classification of this material is {attribute}.",
        "This material is considered {attribute}.",
        "This material is categorized as {attribute}.",
        "This material is specified as {attribute}.",
        "This material is {attribute}.",
        "The classification of this material is {attribute}.",
        "This material is identified as {attribute}.",
        "This type of material is {attribute}.",
    ],
    "direct_bandgap": [
        "The material has a {attribute} bandgap.",
        "The bandgap of this material is {attribute}.",
        "This material has a {attribute} bandgap.",
        "This material has a {attribute} type of bandgap.",
        "This material is characterized by a {attribute} bandgap.",
        "The bandgap of this material is specified as {attribute}.",
        "This material exhibits a {attribute} bandgap.",
        "The bandgap in this material is {attribute}.",
        "The bandgap of this material is classified as {attribute}.",
        "This is a {attribute} bandgap material.",
    ],
    "stable": [
        "This material is {attribute}.",
        "Yes, this material is {attribute}.",
        "The stability of this material is {attribute}.",
        "The stability information for this material is {attribute}.",
        "This material is {attribute} under standard conditions.",
        "This material is {attribute}.",
    ],
    "exp_observe": [
        "The material is {attribute}.",
        "The material is {attribute}.",
    ],
    "is_magnetic": [
        "The material is {attribute}.",
        "This material is {attribute}.",
        "Yes, this material is {attribute}.",
        "The magnetic nature of this material is {attribute}.",
        "This material is classified as {attribute}.",
        "This material has {attribute} properties.",
        "This is a {attribute} material.",
    ],
    "magnetic_order": [
        "The magnetic order of the material is {attribute}.",
        "The magnetic order of this material is {attribute}.",
        "The magnetic order of the material is specified as {attribute}.",
        "This material has a {attribute} type of magnetic order.",
        "The magnetic ordering of the material is {attribute}.",
        "The magnetic arrangement in this material is {attribute}.",
        "The type of magnetic order of this material is {attribute}.",
    ],
    "bandgap": [
        "The bandgap of the material is {attribute}.",
        "The bandgap of this material is {attribute}.",
        "The energy bandgap for this material is {attribute}.",
        "The bandgap of the material is specified as {attribute}.",
        "The bandgap energy level of this material is {attribute}.",
    ],
    "formation_energy": [
        "The formation energy of this material is {attribute}.",
        "The formation energy for the material is {attribute}.",
        "The formation energy value for this material is {attribute}.",
        "The formation energy of this material is {attribute}.",
        "The formation energy of this material is specified as {attribute}.",
    ],
    "energy_above_hull": [
        "The energy above hull of this material is {attribute}.",
        "The energy above hull for the material is {attribute}.",
        "The energy above the hull for this material is {attribute}.",
        "The energy above hull for this material is {attribute}.",
        "The energy above hull of this material is specified as {attribute}.",
        "The energy above hull of the material is {attribute}.",
    ],
}

TASK_ORDER: List[str] = [
    "reduced_formula",
    "space_group",
    "crystal_system",
    "is_metal",
    "direct_bandgap",
    "stable",
    "exp_observe",
    "is_magnetic",
    "magnetic_order",
    "bandgap",
    "formation_energy",
    "energy_above_hull",
]


@dataclass(frozen=True)
class TaskSpec:
    task: str
    field: str


TASK_SPECS: Dict[str, TaskSpec] = {task: TaskSpec(task, task) for task in TASK_ORDER}


def stable_template_index(mp_id: str, task: str, n_templates: int, seed: int = 23) -> int:
    """Stable, process-independent template selection.

    Python's built-in hash() is randomized between interpreter launches, so use
    SHA1 to keep reconstructed data identical across runs/workers/nodes.
    """
    payload = f"{seed}|{mp_id}|{task}".encode("utf-8")
    digest = hashlib.sha1(payload).digest()
    return int.from_bytes(digest[:8], "big") % n_templates


def format_attribute(
    task: str,
    value: Any,
    *,
    numeric_precision: int | None = 5,
    include_units: bool = True,
) -> str:
    if task == "is_metal":
        return "metal" if bool(value) else "non-metal"
    if task == "direct_bandgap":
        return "direct" if bool(value) else "indirect"
    if task == "stable":
        return "stable" if bool(value) else "not stable"
    if task == "exp_observe":
        return "experimentally observed" if bool(value) else "not experimentally observed"
    if task == "is_magnetic":
        return "magnetic" if bool(value) else "non-magnetic"
    if task == "magnetic_order":
        return "None" if value is None else str(value)
    if task in {"bandgap", "formation_energy", "energy_above_hull"}:
        x = float(value)
        number = repr(x) if numeric_precision is None else f"{x:.{numeric_precision}f}"
        if not include_units:
            return number
        if task == "bandgap":
            return f"{number} eV"
        return f"{number} eV/atom"
    return str(value)


def render_qa(
    mp_id: str,
    sample: Dict[str, Any],
    task: str,
    *,
    template_index: int | None = None,
    seed: int = 23,
    numeric_precision: int | None = 5,
    include_units: bool = True,
) -> tuple[str, str, int]:
    if task not in QUESTION_TEMPLATES:
        raise KeyError(f"Unknown task: {task}")
    if task not in sample:
        raise KeyError(f"Sample {mp_id!r} does not contain field {task!r}")

    questions = QUESTION_TEMPLATES[task]
    answers = ANSWER_TEMPLATES[task]
    n = min(len(questions), len(answers))
    if n <= 0:
        raise ValueError(f"No templates for task {task}")

    if template_index is None:
        template_index = stable_template_index(mp_id, task, n, seed)
    template_index %= n

    attribute = format_attribute(
        task,
        sample[task],
        numeric_precision=numeric_precision,
        include_units=include_units,
    )
    return (
        questions[template_index],
        answers[template_index].format(attribute=attribute),
        template_index,
    )


def stage1_description(sample: Dict[str, Any], mp_id: str = "", seed: int = 23) -> str:
    """Create graph-associated descriptive text for Stage 1.

    The paper specifies formula/space-group/crystal-system descriptive alignment,
    but does not release the exact Stage-1 text strings.  We therefore use a
    deterministic full-description paraphrase.  This choice is documented as a
    reconstruction rather than claimed to be the author's exact wording.
    """
    formula = str(sample["reduced_formula"])
    sg = str(sample["space_group"])
    cs = str(sample["crystal_system"])
    variants = [
        "The chemical formula of this material is {f}. Its space group is {sg}, and its crystal system is {cs}.",
        "This material has chemical formula {f}, belongs to space group {sg}, and has the {cs} crystal system.",
        "The material is described by formula {f}, space group {sg}, and crystal system {cs}.",
        "Chemical formula: {f}. Space group: {sg}. Crystal system: {cs}.",
    ]
    idx = stable_template_index(mp_id or formula, "stage1_description", len(variants), seed)
    return variants[idx].format(f=formula, sg=sg, cs=cs)
