"""Fixed PalletScan class lists shared by dataset prep, training and evaluation.

Dataset modes:
  stack_block  two classes `0 stack`, `1 block` (team default when the export has them): one box
               per front-row stack, one box per edge block on one vertical edge (= one per pallet);
               backend model_mode "stack_block", counts come from the blocks of each stack;
  single       one class `pallet`: the model only counts boxes (backend model_mode "count_only";
               detections are type/grade "unknown", flat price);
  six          6 classes type x grade (backend model_mode "classified").
`prepare_dataset.py --classes auto` (default) picks stack_block for an export with exactly the
stack + block classes, else single.

The YOLO class index order is part of the contract with the backend detector
(`backend/app/detector.py`) and must never be reordered.
"""
from __future__ import annotations

CLASS_NAMES: list[str] = [
    "euro_grade_1",
    "euro_grade_2",
    "euro_needs_repair",
    "standard_grade_1",
    "standard_grade_2",
    "standard_needs_repair",
]
NUM_CLASSES = len(CLASS_NAMES)

# One-class (count-only) dataset.
SINGLE_CLASS_NAMES: list[str] = ["pallet"]
# Stack + edge-block dataset, fixed order.
STACK_BLOCK_NAMES: list[str] = ["stack", "block"]
STACK_ID, BLOCK_ID = 0, 1
CLASS_MODES = ("single", "six", "stack_block")
PREPARE_MODES = ("auto",) + CLASS_MODES
DEFAULT_CLASS_MODE = "auto"
# Backend vocabulary for the same thing (sidecar, /api/health meta.model_mode).
MODEL_MODE = {"single": "count_only", "six": "classified", "stack_block": "stack_block"}
UNKNOWN = "unknown"

# Accepted spellings (compared after lower-casing, "_"/"-" -> space); same lists as the backend.
STACK_ALIASES = frozenset({
    "stack", "stacks", "pallet stack", "pallet stacks", "стопка", "стопки", "штабель", "штабели", "штабеля",
})
BLOCK_ALIASES = frozenset({
    "block", "blocks", "edge block", "edge blocks", "pallet block", "pallet blocks",
    "кубик", "кубики", "блок", "блоки", "шашка", "шашки",
})


def normal_name(name) -> str:
    return " ".join(str(name).strip().lower().replace("_", " ").replace("-", " ").split())


def class_role(name) -> str | None:
    """'stack' / 'block' for an alias of those classes, else None."""
    n = normal_name(name)
    if n in STACK_ALIASES:
        return "stack"
    if n in BLOCK_ALIASES:
        return "block"
    return None


def stack_block_remap(names: list[str] | None) -> dict[int, int] | None:
    """{source id: target id (0 stack, 1 block)} when `names` are exactly a stack and a block class
    (any order, aliases); None otherwise."""
    if not names or len(names) != 2:
        return None
    roles = [class_role(n) for n in names]
    if sorted(r or "" for r in roles) != ["block", "stack"]:
        return None
    return {i: (STACK_ID if r == "stack" else BLOCK_ID) for i, r in enumerate(roles)}

# Ground-truth stack size buckets for counting metrics (pallets per photo).
COUNT_BUCKETS: list[str] = ["<=10", "11-20", ">20"]


def count_bucket(n: int) -> str:
    return "<=10" if n <= 10 else ("11-20" if n <= 20 else ">20")


def class_names(mode: str) -> list[str]:
    if mode not in CLASS_MODES:
        raise ValueError(f"unknown class mode {mode!r}, expected one of {CLASS_MODES}")
    return {"single": SINGLE_CLASS_NAMES, "six": CLASS_NAMES, "stack_block": STACK_BLOCK_NAMES}[mode][:]


def mode_of_names(names: list[str] | None) -> str | None:
    """'single' / 'six' / 'stack_block' for a dataset's class names, None when they are neither."""
    if names is None:
        return None
    names = [str(n) for n in names]
    if names == CLASS_NAMES:
        return "six"
    if stack_block_remap(names) is not None:
        return "stack_block"
    if len(names) == 1:
        return "single"
    return None


TYPES: list[str] = ["euro", "standard"]
GRADES: list[str] = ["grade_1", "grade_2", "needs_repair"]


def split_class_name(name: str) -> tuple[str, str]:
    """'euro_needs_repair' -> ('euro', 'needs_repair')."""
    ptype, _, grade = name.partition("_")
    if ptype not in TYPES or grade not in GRADES:
        raise ValueError(f"not a PalletScan class name: {name!r}")
    return ptype, grade


def class_to_type_grade(class_id: int) -> tuple[str, str]:
    return split_class_name(CLASS_NAMES[class_id])


def type_grade_to_class(ptype: str, grade: str) -> int:
    name = f"{ptype}_{grade}"
    try:
        return CLASS_NAMES.index(name)
    except ValueError:
        raise ValueError(f"unknown type/grade combination: {ptype!r}/{grade!r}") from None
