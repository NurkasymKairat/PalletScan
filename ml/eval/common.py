"""Shared helpers for the evaluation scripts: backend access, label/detection I/O, formatting."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable

ML_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = ML_DIR.parent
BACKEND_DIR = REPO_DIR / "backend"
EVAL_DIR = ML_DIR / "eval"
DATA_DIR = EVAL_DIR / "data"
RESULTS_DIR = EVAL_DIR / "results"
DEFAULT_TEST_DIR = ML_DIR / "datasets" / "pallets" / "test"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from pallet_classes import CLASS_NAMES, UNKNOWN, class_to_type_grade, mode_of_names, type_grade_to_class  # noqa: E402


# --------------------------------------------------------------------------- #
# Backend (lazy; only needed for --source yolo and the listing/pricing evals)
# --------------------------------------------------------------------------- #
def _backend_import(module: str):
    if str(BACKEND_DIR) not in sys.path:
        sys.path.insert(0, str(BACKEND_DIR))
    import importlib

    try:
        return importlib.import_module(module)
    except ImportError as e:
        raise SystemExit(f"ERROR: cannot import {module} from {BACKEND_DIR} ({e}). "
                         "Install backend requirements or use --source predictions.") from e


def backend_detect(allow_mock: bool = False) -> Callable:
    """app.detector.detect, refusing the MOCK detector unless allow_mock is set.

    Without usable weights the backend silently answers with mock boxes; scoring
    those would produce numbers that look real but mean nothing.
    """
    det = _backend_import("app.detector")
    info = det.detector_info()
    if info.get("detector") != "yolo" and not allow_mock:
        path = _backend_import("app.config").model_path()
        raise SystemExit(
            f"ERROR: the backend detector is MOCK - no usable weights at {path} "
            "(missing, ultralytics not installed, or the file failed to load; see the log above). "
            "Train with ml/train.py or set PALLET_MODEL_PATH. Pass --allow-mock to score the mock anyway."
        )
    print(f"Detector: {info.get('detector')} ({info.get('model_version')})", file=sys.stderr)
    return det.detect


def backend_detect_raw(allow_mock: bool = False) -> Callable:
    """app.detector.detect_raw (detections + stack boxes), with the same mock guard."""
    backend_detect(allow_mock)
    return _backend_import("app.detector").detect_raw


def backend_model_mode() -> str | None:
    """'count_only' / 'classified' of the backend detector, None if the backend is not importable."""
    try:
        return _backend_import("app.detector").detector_info().get("model_mode")
    except SystemExit:
        return None


def backend_extract_listing() -> Callable:
    return _backend_import("app.llm").extract_listing


def backend_price_lot() -> Callable:
    return _backend_import("app.pricing").price_lot


def backend_detection_factory() -> Callable[[dict], Any]:
    """Builds app.schemas.Detection objects from plain dicts (for pricing from labels)."""
    Detection = _backend_import("app.schemas").Detection
    return lambda d: Detection.model_validate(d)


# --------------------------------------------------------------------------- #
# Conversions
# --------------------------------------------------------------------------- #
def to_dict(obj: Any) -> dict:
    """Pydantic model / dataclass / namespace / dict -> plain dict."""
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "__dict__"):
        return {k: (to_dict(v) if hasattr(v, "__dict__") or hasattr(v, "model_dump") else v)
                for k, v in vars(obj).items()}
    raise TypeError(f"cannot convert {type(obj).__name__} to dict")


def detection_to_item(det: Any) -> dict:
    """Detection (schema object or dict) -> {"box": (x1,y1,x2,y2), "cls": int | None, "confidence": float}.

    `cls` is the 6-class index, or None for a count-only detection (type/grade "unknown").
    """
    d = to_dict(det)
    b = d["box"]
    b = to_dict(b) if not isinstance(b, (list, tuple)) else {"x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3]}
    return {
        "box": (float(b["x1"]), float(b["y1"]), float(b["x2"]), float(b["y2"])),
        "cls": (None if UNKNOWN in (str(d.get("type")), str(d.get("grade")))
                else type_grade_to_class(str(d["type"]), str(d["grade"]))),
        "confidence": float(d.get("confidence", 1.0) if d.get("confidence") is not None else 1.0),
    }


def item_to_detection_dict(item: dict, idx: int, count_only: bool = False) -> dict:
    """Inverse of detection_to_item, in the backend Detection schema shape.

    count_only (or cls None): type/grade "unknown" - a one-class label `0 pallet`, or a
    6-class label scored as a count-only model would see it.
    """
    if count_only or item.get("cls") is None:
        t = g = UNKNOWN
    else:
        t, g = class_to_type_grade(item["cls"])
    x1, y1, x2, y2 = item["box"]
    return {"id": idx, "box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2}, "type": t, "grade": g,
            "confidence": float(item.get("confidence", 1.0))}


def read_yolo_labels(label_path: Path, width: int, height: int) -> list[dict]:
    """YOLO normalized label file -> items with absolute pixel boxes. Missing file = no pallets."""
    items = []
    if not label_path.exists():
        return items
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cls = int(float(parts[0]))
        xc, yc, w, h = (float(v) for v in parts[1:])
        items.append({"box": ((xc - w / 2) * width, (yc - h / 2) * height,
                              (xc + w / 2) * width, (yc + h / 2) * height), "cls": cls, "confidence": 1.0})
    return items


def dataset_class_names(split_dir: Path) -> list[str] | None:
    """Class names of a prepared dataset from <split_dir>/../data.yaml (None if absent)."""
    p = Path(split_dir).parent / "data.yaml"
    if not p.is_file():
        return None
    import yaml

    names = (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("names")
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    return [str(n) for n in names] if names else None


def dataset_label_mode(split_dir: Path) -> str | None:
    """'single' / 'six' / 'stack_block' for the dataset the split belongs to, None if unknown."""
    return mode_of_names(dataset_class_names(split_dir))


def load_trader_counts(path: Path) -> dict[str, int]:
    """counts.csv (photo,count) -> {photo: count}; same rules as prepare_dataset.py."""
    from prepare_dataset import load_counts_csv

    if not Path(path).is_file():
        raise SystemExit(f"ERROR: counts file not found: {path}")
    return load_counts_csv(Path(path))


def trader_count_of(counts: dict[str, int], image: Path) -> int | None:
    from prepare_dataset import lookup_count

    return lookup_count(counts, image)


def image_size(path: Path) -> tuple[int, int]:
    """(width, height) after applying EXIF orientation, as Ultralytics does for labels."""
    from PIL import Image

    with Image.open(path) as im:
        w, h = im.size
        try:
            orientation = im.getexif().get(0x0112, 1)
        except Exception:
            orientation = 1
    return (h, w) if orientation in (5, 6, 7, 8) else (w, h)


def load_image(path: Path):
    """Open a photo the way the app receives it: EXIF-oriented RGB PIL image."""
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS and p.is_file())


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise SystemExit(f"ERROR: {path}:{lineno}: invalid JSON ({e})") from e
    return rows


def resolve_path(p: str | None, base: Path) -> Path | None:
    """Relative paths in data files are resolved against the file's folder, then the repo root."""
    if not p:
        return None
    path = Path(p)
    if path.is_absolute():
        return path
    for root in (base, REPO_DIR, Path.cwd()):
        if (root / path).exists():
            return root / path
    return base / path


# --------------------------------------------------------------------------- #
# Formatting
# --------------------------------------------------------------------------- #
def fmt(v: Any, pct: bool = False, digits: int = 2) -> str:
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, (int, float)):
        return f"{100 * v:.1f}%" if pct else (f"{v:.{digits}f}" if isinstance(v, float) else str(v))
    return str(v)


def md_table(header: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def write_outputs(metrics: dict, markdown: str, out_json: Path | None, out_md: Path | None) -> None:
    for path, content in ((out_json, json.dumps(metrics, indent=2, ensure_ascii=False)), (out_md, markdown)):
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content + "\n", encoding="utf-8")
