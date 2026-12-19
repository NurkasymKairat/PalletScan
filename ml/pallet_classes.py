"""Fixed PalletScan class lists shared by dataset prep, training and evaluation.

Two dataset modes:
  single (default)  one class `pallet`: the model only counts pallets (backend model_mode
                    "count_only"; detections are type/grade "unknown", flat price);
  six               6 classes type x grade (backend model_mode "classified").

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
CLASS_MODES = ("single", "six")
DEFAULT_CLASS_MODE = "single"
# Backend vocabulary for the same thing (sidecar, /api/health meta.model_mode).
MODEL_MODE = {"single": "count_only", "six": "classified"}
UNKNOWN = "unknown"

# Ground-truth stack size buckets for counting metrics (pallets per photo).
COUNT_BUCKETS: list[str] = ["<=10", "11-20", ">20"]


def count_bucket(n: int) -> str:
    return "<=10" if n <= 10 else ("11-20" if n <= 20 else ">20")


def class_names(mode: str) -> list[str]:
    if mode not in CLASS_MODES:
        raise ValueError(f"unknown class mode {mode!r}, expected one of {CLASS_MODES}")
    return list(SINGLE_CLASS_NAMES) if mode == "single" else list(CLASS_NAMES)


def mode_of_names(names: list[str] | None) -> str | None:
    """'single' / 'six' for a dataset's class names, None when they are neither."""
    if names is None:
        return None
    names = [str(n) for n in names]
    if names == CLASS_NAMES:
        return "six"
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
