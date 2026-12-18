"""Pallet detector.

Uses fine-tuned Ultralytics YOLO weights from PALLET_MODEL_PATH. When the weights
file or the `ultralytics` package is unavailable, a deterministic MOCK detector is
used instead (meta.detector == "mock") so the app runs end to end before training.
"""

from __future__ import annotations

import hashlib
import logging
import threading
from typing import Any

from PIL import Image

from . import config
from .schemas import Box, Detection

log = logging.getLogger(__name__)

_lock = threading.Lock()
_predict_lock = threading.Lock()
_state: dict[str, Any] = {"resolved": False, "model": None, "version": "mock"}


def class_to_type_grade(class_id: int) -> tuple[str, str]:
    name = config.CLASS_NAMES[class_id]
    ptype, grade = name.split("_", 1)
    return ptype, grade


def _file_version(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return f"{path.name}:{h.hexdigest()[:12]}"


def _load_yolo(path):  # pragma: no cover - exercised only with ultralytics installed
    from ultralytics import YOLO

    return YOLO(str(path))


def _model_names(model: Any) -> dict:
    names = getattr(model, "names", None)
    if isinstance(names, (list, tuple)):
        names = dict(enumerate(names))
    return names if isinstance(names, dict) else {}


def check_model(model: Any) -> None:
    """Reject weights that cannot be the PalletScan detector (raises ValueError).

    Catches the realistic mistakes: a classification/segmentation checkpoint, or
    stock COCO weights (``yolo11n.pt``) copied to models/pallet.pt, whose class 0
    "person" would otherwise be reported as euro_grade_1.
    """
    task = getattr(model, "task", "detect")
    if task != "detect":
        raise ValueError(f"weights are a {task!r} model, expected a 'detect' model")
    names = _model_names(model)
    if names and not any(n in config.CLASS_NAMES for n in names.values()):
        shown = list(names.values())[:6]
        raise ValueError(
            f"weights have classes {shown}{' ...' if len(names) > 6 else ''}, none of which is a "
            f"PalletScan class {config.CLASS_NAMES}; train them with ml/train.py"
        )


def _resolve() -> None:
    if _state["resolved"]:
        return
    with _lock:
        if _state["resolved"]:
            return
        path = config.model_path()
        model = None
        version = "mock"
        if not path.is_file():
            log.warning("YOLO weights not found at %s; using MOCK detector", path)
        else:
            try:
                model = _load_yolo(path)
                check_model(model)
                version = _file_version(path)
                log.info("Loaded YOLO weights %s", version)
            except ImportError as e:
                log.error(
                    "Weights found at %s but ultralytics cannot be imported (%s); using MOCK detector. "
                    "Install it with: pip install -e '.[ml]'", path, e,
                )
                model, version = None, "mock"
            except Exception as e:  # corrupt / truncated / wrong weights
                # Logged once at startup; every request then gets the mock detector
                # (meta.detector == "mock") instead of a 500 per request.
                log.error(
                    "Cannot use YOLO weights %s (%s: %s); using MOCK detector. "
                    "Replace the file with best.pt from ml/train.py and restart.",
                    path, type(e).__name__, e,
                )
                model, version = None, "mock"
        _state.update(resolved=True, model=model, version=version)


def reset_detector() -> None:
    """Forget the loaded model (used by tests or after replacing weights)."""
    with _lock:
        _state.update(resolved=False, model=None, version="mock")


def set_model(model: Any, version: str = "custom") -> None:
    """Inject a YOLO-like model object (tests / notebooks)."""
    with _lock:
        _state.update(resolved=True, model=model, version=version)


def detector_info() -> dict:
    _resolve()
    kind = "yolo" if _state["model"] is not None else "mock"
    return {"detector": kind, "model_version": _state["version"] if kind == "yolo" else "mock"}


def _to_list(x: Any) -> list:
    """Convert a torch tensor / numpy array / list into a plain Python list."""
    if x is None:
        return []
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu()
    if hasattr(x, "tolist"):
        return x.tolist()
    return list(x)


def _class_index_map(names: Any) -> dict[int, int]:
    """Map model class ids to contract class ids, by name when the model provides names."""
    if isinstance(names, (list, tuple)):
        names = dict(enumerate(names))
    if not isinstance(names, dict) or not names:  # no names -> trust the index order
        return {i: i for i in range(len(config.CLASS_NAMES))}
    # Names present: map by name only. Classes that are not PalletScan classes are
    # dropped (never guess by index: COCO class 0 "person" is not euro_grade_1).
    return {int(idx): config.CLASS_NAMES.index(name) for idx, name in names.items() if name in config.CLASS_NAMES}


def sort_and_number(detections: list[Detection]) -> list[Detection]:
    """Order left-to-right by stack, then top-to-bottom, and assign ids from 1."""
    if not detections:
        return []
    widths = [d.box.x2 - d.box.x1 for d in detections]
    col = max(1.0, sorted(widths)[len(widths) // 2] / 2)
    ordered = sorted(detections, key=lambda d: (round(((d.box.x1 + d.box.x2) / 2) / col), d.box.y1))
    return [d.model_copy(update={"id": i}) for i, d in enumerate(ordered, start=1)]


def parse_yolo_result(result: Any, width: int, height: int, conf: float = 0.0) -> list[Detection]:
    """Turn one Ultralytics `Results` object into contract Detections."""
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []
    xyxy = _to_list(getattr(boxes, "xyxy", None))
    confs = _to_list(getattr(boxes, "conf", None))
    clss = _to_list(getattr(boxes, "cls", None))
    cmap = _class_index_map(getattr(result, "names", None))
    out: list[Detection] = []
    for coords, c, k in zip(xyxy, confs, clss):
        c = float(c)
        if c < conf:
            continue
        cid = cmap.get(int(k))
        if cid is None:
            continue
        x1, y1, x2, y2 = (float(v) for v in coords)
        x1, x2 = max(0.0, min(x1, width)), max(0.0, min(x2, width))
        y1, y2 = max(0.0, min(y1, height)), max(0.0, min(y2, height))
        if x2 <= x1 or y2 <= y1:
            continue
        ptype, grade = class_to_type_grade(cid)
        out.append(
            Detection(
                id=0,
                box=Box(x1=round(x1, 1), y1=round(y1, 1), x2=round(x2, 1), y2=round(y2, 1)),
                type=ptype,
                grade=grade,
                confidence=round(min(1.0, max(0.0, c)), 4),
            )
        )
    return sort_and_number(out)


def _mock_detect(image: Image.Image) -> list[Detection]:
    """MOCK: deterministic, plausible side-view stacks derived from the image content."""
    w, h = image.size
    thumb = image.convert("L").resize((32, 32))
    digest = hashlib.sha256(thumb.tobytes() + f"{w}x{h}".encode()).digest()

    n_stacks = 1 + digest[0] % 3
    margin_x = w * 0.05
    gap = w * 0.03
    stack_w = (w - 2 * margin_x - gap * (n_stacks - 1)) / n_stacks
    bottom = h * 0.92
    out: list[Detection] = []
    for s in range(n_stacks):
        n = 4 + digest[1 + s] % 9  # 4..12 pallets per stack
        pallet_h = min(h * 0.8 / n, stack_w * 0.18)
        x1 = margin_x + s * (stack_w + gap)
        for i in range(n):
            b = digest[(4 + s * 13 + i) % len(digest)]
            y2 = bottom - i * pallet_h
            cid = b % len(config.CLASS_NAMES)
            ptype, grade = class_to_type_grade(cid)
            out.append(
                Detection(
                    id=0,
                    box=Box(
                        x1=round(x1, 1),
                        y1=round(y2 - pallet_h * 0.95, 1),
                        x2=round(x1 + stack_w, 1),
                        y2=round(y2, 1),
                    ),
                    type=ptype,
                    grade=grade,
                    confidence=round(0.55 + (b % 40) / 100, 2),
                )
            )
    return sort_and_number(out)


def detect(image: Image.Image) -> list[Detection]:
    """Detect pallets. Boxes are absolute pixels in `image`."""
    _resolve()
    model = _state["model"]
    if image.mode != "RGB":
        image = image.convert("RGB")
    if model is None:
        return _mock_detect(image)
    conf = config.conf_threshold()
    # Ultralytics predictors keep per-call state and are not thread-safe; FastAPI runs
    # requests in a thread pool, so concurrent uploads must not share predict().
    with _predict_lock:
        # Class-agnostic NMS: one pallet predicted as two classes (e.g. grade 1 and
        # grade 2) must stay one box, otherwise it is counted twice.
        results = model.predict(image, conf=conf, agnostic_nms=True, verbose=False)
    if not results:
        return []
    w, h = image.size
    return parse_yolo_result(results[0], w, h, conf)
