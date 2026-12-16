"""Fixed PalletScan class list shared by dataset prep, training and evaluation.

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
