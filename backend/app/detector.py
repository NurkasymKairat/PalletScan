"""Pallet detector.

Uses fine-tuned Ultralytics YOLO weights from PALLET_MODEL_PATH. When the weights
file or the `ultralytics` package is unavailable, a deterministic MOCK detector is
used instead (meta.detector == "mock") so the app runs end to end before training.

Three kinds of weights are accepted:
  classified   the 6 PalletScan classes (type x grade), mapped by name;
  count_only   a single-class model (pallet, or edge block): every detection is type/grade
               "unknown", one box = one pallet;
  stack_block  two classes `stack` + `block` (aliases, any order, mapped by name): detections are
               the edge blocks (type/grade "unknown"); stacks are returned separately and counted
               by app/stacks.py.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from dataclasses import dataclass, field
from typing import Any

from PIL import Image

from . import config, stacks
from .schemas import Box, Detection

log = logging.getLogger(__name__)

_lock = threading.Lock()
_predict_lock = threading.Lock()
_state: dict[str, Any] = {"resolved": False, "model": None, "version": "mock",
                          "mode": "classified", "class_names": None, "imgsz": None}


MAX_PREDICT_SIDE = 4096  # longer side of the picture handed to the model


@dataclass
class RawDetections:
    """Detector output for one photo. `stacks` (box, confidence) only in stack_block mode."""

    detections: list[Detection] = field(default_factory=list)
    stacks: list[tuple[Box, float]] | None = None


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


def _normal_name(name: Any) -> str:
    return " ".join(str(name).strip().lower().replace("_", " ").replace("-", " ").split())


def class_role(name: Any) -> str | None:
    """'stack' / 'block' when a class name is one of the stack_block aliases, else None."""
    n = _normal_name(name)
    if n in config.STACK_CLASS_ALIASES:
        return "stack"
    if n in config.BLOCK_CLASS_ALIASES:
        return "block"
    return None


def stack_block_ids(names: Any) -> tuple[int, int] | None:
    """(stack class id, block class id) when the model has exactly the two stack_block classes."""
    if isinstance(names, (list, tuple)):
        names = dict(enumerate(names))
    if not isinstance(names, dict) or len(names) != 2:
        return None
    roles = {class_role(n): int(i) for i, n in names.items()}
    if set(roles) != {"stack", "block"}:
        return None
    return roles["stack"], roles["block"]


def names_mode(names: Any) -> str:
    """'classified', 'count_only' or 'stack_block' for a model's class names; ValueError for
    foreign models.

    * no names: trust the index order (classified, as before);
    * any PalletScan class name: classified (mapped by name);
    * exactly two classes that are a stack and a block (aliases, any order): stack_block;
    * exactly one class with any other name: count_only (a one-class pallet or block model);
    * anything else (stock COCO weights, other multi-class models): rejected.
    """
    if isinstance(names, (list, tuple)):
        names = dict(enumerate(names))
    if not isinstance(names, dict) or not names:
        return "classified"
    values = [str(n) for n in names.values()]
    if any(n in config.CLASS_NAMES for n in values):
        return "classified"
    if stack_block_ids(names) is not None:
        return "stack_block"
    if len(values) == 1:
        return "count_only"
    shown = values[:6]
    raise ValueError(
        f"weights have classes {shown}{' ...' if len(values) > 6 else ''}, none of which is a "
        f"PalletScan class {config.CLASS_NAMES}, they are not the two classes stack + block, and it is "
        "not a single-class pallet model; train them with ml/train.py"
    )


def check_model(model: Any) -> str:
    """Reject weights that cannot be the PalletScan detector (raises ValueError).

    Returns the model mode ("classified", "count_only" or "stack_block"). Catches the realistic
    mistakes: a classification/segmentation checkpoint, or stock COCO weights
    (``yolo11n.pt``) copied to models/pallet.pt, whose class 0 "person" would otherwise
    be reported as a pallet.
    """
    task = getattr(model, "task", "detect")
    if task != "detect":
        raise ValueError(f"weights are a {task!r} model, expected a 'detect' model")
    names = _model_names(model)
    mode = names_mode(names)
    if mode == "count_only":
        name = str(next(iter(names.values())))
        if _normal_name(name) not in config.COUNT_ONLY_CLASS_NAMES:
            log.warning(
                "Single-class weights with class name %r (expected e.g. 'pallet'); using them as a "
                "count-only pallet model. Check that these are the team's pallet weights.", name,
            )
    return mode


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
                mode = check_model(model)
                version = _file_version(path)
                log.info("Loaded YOLO weights %s (%s, classes %s)", version, mode,
                         list(_model_names(model).values()))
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
        _state.update(resolved=True, model=model, version=version, imgsz=_sidecar_imgsz(path) if model else None,
                      **_mode_state(model))


def _sidecar_imgsz(path) -> int | None:
    """Training image size recorded by ml/train.py in <weights>.json (top-level `imgsz`, or
    `args.imgsz` in older sidecars); None when absent or unreadable."""
    side = path.with_suffix(".json")
    try:
        info = json.loads(side.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    value = info.get("imgsz") if isinstance(info, dict) else None
    if value is None and isinstance(info, dict) and isinstance(info.get("args"), dict):
        value = info["args"].get("imgsz")
    if isinstance(value, (list, tuple)) and value:
        value = max(value)
    try:
        value = int(value)
    except (TypeError, ValueError):
        return None
    if 32 <= value <= 4096:
        log.info("Inference image size %d (from %s)", value, side.name)
        return value
    return None


def inference_imgsz() -> int | None:
    """PALLET_IMGSZ, else the sidecar's training size, else None (Ultralytics' own default,
    which for a .pt checkpoint is also the training size)."""
    return config.imgsz_override() or _state.get("imgsz")


def _mode_state(model: Any) -> dict:
    if model is None:
        return {"mode": "classified", "class_names": None}
    names = _model_names(model)
    try:
        mode = names_mode(names)
    except ValueError:
        mode = "classified"
    return {"mode": mode, "class_names": [str(n) for n in names.values()] or None}


def reset_detector() -> None:
    """Forget the loaded model (used by tests or after replacing weights)."""
    with _lock:
        _state.update(resolved=False, model=None, version="mock", mode="classified", class_names=None,
                      imgsz=None)


def set_model(model: Any, version: str = "custom") -> None:
    """Inject a YOLO-like model object (tests / notebooks)."""
    with _lock:
        _state.update(resolved=True, model=model, version=version, **_mode_state(model))


def detector_info() -> dict:
    """detector (yolo|mock), model_version, model_mode (count_only|classified|stack_block), class_names.

    class_names are the loaded model's class names (e.g. ["pallet"], ["stack", "block"] or the 6
    classes); None for the mock detector. The mock reports "classified" unless PALLET_MOCK_MODE is
    count_only or stack_block.
    """
    _resolve()
    if _state["model"] is None:
        return {"detector": "mock", "model_version": "mock", "model_mode": config.mock_mode(),
                "class_names": None}
    return {"detector": "yolo", "model_version": _state["version"], "model_mode": _state["mode"],
            "class_names": _state["class_names"]}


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


_UNKNOWN_PAIR = (config.UNKNOWN, config.UNKNOWN)


def _class_index_map(names: Any) -> dict[int, tuple[str, str]]:
    """Map model class ids to (type, grade), by name when the model provides names."""
    if isinstance(names, (list, tuple)):
        names = dict(enumerate(names))
    if not isinstance(names, dict) or not names:  # no names -> trust the index order
        return {i: class_to_type_grade(i) for i in range(len(config.CLASS_NAMES))}
    try:
        mode = names_mode(names)
    except ValueError:
        return {}  # foreign multi-class model: nothing is a pallet
    if mode == "count_only":  # one-class pallet model: count only
        return {int(idx): _UNKNOWN_PAIR for idx in names}
    if mode == "stack_block":  # only the blocks are detections; stacks are parsed separately
        _, block_id = stack_block_ids(names)
        return {block_id: _UNKNOWN_PAIR}
    # Names present: map by name only. Classes that are not PalletScan classes are
    # dropped (never guess by index: COCO class 0 "person" is not euro_grade_1).
    return {int(idx): class_to_type_grade(config.CLASS_NAMES.index(name))
            for idx, name in names.items() if name in config.CLASS_NAMES}


def sort_and_number(detections: list[Detection]) -> list[Detection]:
    """Order left-to-right by stack, then top-to-bottom, and assign ids from 1."""
    if not detections:
        return []
    widths = [d.box.x2 - d.box.x1 for d in detections]
    col = max(1.0, sorted(widths)[len(widths) // 2] / 2)
    ordered = sorted(detections, key=lambda d: (round(((d.box.x1 + d.box.x2) / 2) / col), d.box.y1))
    return [d.model_copy(update={"id": i}) for i, d in enumerate(ordered, start=1)]


def _clip_box(coords, width: int, height: int) -> Box | None:
    x1, y1, x2, y2 = (float(v) for v in coords)
    x1, x2 = max(0.0, min(x1, width)), max(0.0, min(x2, width))
    y1, y2 = max(0.0, min(y1, height)), max(0.0, min(y2, height))
    if x2 <= x1 or y2 <= y1:
        return None
    return Box(x1=round(x1, 1), y1=round(y1, 1), x2=round(x2, 1), y2=round(y2, 1))


def _as_tuple(b: Box) -> tuple[float, float, float, float]:
    return (b.x1, b.y1, b.x2, b.y2)


def order_stack_block(blocks: list[Detection], stack_list: list[tuple[Box, float]]
                      ) -> tuple[list[Detection], list[tuple[Box, float]]]:
    """Stacks left to right; blocks stack by stack (in that order), top to bottom, then the blocks
    that are in no stack. Block ids 1..n in that order."""
    stack_list = sorted(stack_list, key=lambda s: ((s[0].x1 + s[0].x2) / 2, s[0].y1))
    per_stack, loose = stacks.assign_blocks([_as_tuple(b) for b, _ in stack_list],
                                            [_as_tuple(d.box) for d in blocks])
    order = [j for idx in per_stack for j in sorted(idx, key=lambda j: (blocks[j].box.y1, blocks[j].box.x1))]
    order += sorted(loose, key=lambda j: ((blocks[j].box.x1 + blocks[j].box.x2) / 2, blocks[j].box.y1))
    return [blocks[j].model_copy(update={"id": i}) for i, j in enumerate(order, start=1)], stack_list


def parse_yolo_raw(result: Any, width: int, height: int, conf: float = 0.0,
                   scale: float = 1.0) -> RawDetections:
    """One Ultralytics `Results` object -> detections (+ stacks for a stack_block model).

    `scale` multiplies the model's coordinates (the photo was shrunk before predict)."""
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return RawDetections()
    xyxy = _to_list(getattr(boxes, "xyxy", None))
    confs = _to_list(getattr(boxes, "conf", None))
    clss = _to_list(getattr(boxes, "cls", None))
    names = getattr(result, "names", None)
    cmap = _class_index_map(names)
    sb = stack_block_ids(names)
    out: list[Detection] = []
    stack_list: list[tuple[Box, float]] = []
    for coords, c, k in zip(xyxy, confs, clss):
        c = float(c)
        if c < conf:
            continue
        if scale != 1.0:
            coords = [float(v) * scale for v in coords]
        c = round(min(1.0, max(0.0, c)), 4)
        if sb is not None and int(k) == sb[0]:
            box = _clip_box(coords, width, height)
            if box is not None:
                stack_list.append((box, c))
            continue
        pair = cmap.get(int(k))
        if pair is None:
            continue
        box = _clip_box(coords, width, height)
        if box is None:
            continue
        out.append(Detection(id=0, box=box, type=pair[0], grade=pair[1], confidence=c))
    if sb is not None:
        blocks, stack_list = order_stack_block(out, stack_list)
        return RawDetections(detections=blocks, stacks=stack_list)
    return RawDetections(detections=sort_and_number(out))


def parse_yolo_result(result: Any, width: int, height: int, conf: float = 0.0) -> list[Detection]:
    """Turn one Ultralytics `Results` object into contract Detections (blocks for stack_block)."""
    return parse_yolo_raw(result, width, height, conf).detections


def _mock_detect(image: Image.Image) -> list[Detection]:
    """MOCK: deterministic, plausible side-view stacks derived from the image content.

    PALLET_MOCK_MODE=count_only: same boxes, every detection unknown/unknown.
    """
    count_only = config.mock_mode() == "count_only"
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
            ptype, grade = _UNKNOWN_PAIR if count_only else class_to_type_grade(cid)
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


def _mock_layers(n: int, flag: int) -> list[int]:
    """Pallets per layer, bottom up, for a stack of n nested pairs (see app/stacks.py): an odd stack
    has one single pallet (on top or at the bottom), an even one either none or one at each end."""
    pairs, single = divmod(n, 2)
    if single:
        return [2] * pairs + [1] if flag % 2 else [1] + [2] * pairs
    if flag % 3 == 0 and pairs >= 2:
        return [1] + [2] * (pairs - 1) + [1]
    return [2] * pairs


def _mock_stack_block(image: Image.Image) -> RawDetections:
    """MOCK stack_block: a row of 2-4 stacks receding from the camera, deterministic per image.

    Stacks are nested pairs (20 = 1 + 9 pairs + 1, 25 = 12 pairs + 1, ...). The one or two nearest
    stacks get the blocks of one vertical edge: seen from the short face/corner, the two blocks of a
    pair stand side by side in each layer (method `blocks`; now and then the detector "misses" one
    partner); about one in three is seen from the long side, one block per layer (method `pairs`).
    The far ones get no blocks, so they are estimated by height; about one photo in five has no
    blocks at all, so every stack falls back to the `default` method.
    """
    w, h = image.size
    thumb = image.convert("L").resize((32, 32))
    digest = hashlib.sha256(thumb.tobytes() + f"{w}x{h}:stack_block".encode()).digest()
    n_stacks = 2 + digest[0] % 3
    no_blocks = digest[1] % 5 == 0
    k = 0.25 + (digest[2] % 30) / 100
    scales = [1 / (1 + k * i) for i in range(n_stacks)]
    near_left = digest[3] % 2 == 0
    sizes = [(20, 25, 20, 10 + digest[4 + i] % 15)[digest[4 + i] % 4] for i in range(n_stacks)]
    gap = w * 0.02
    unit_w = (w * 0.9 - gap * (n_stacks - 1)) / sum(scales)
    p0 = h * 0.85 / 25  # pixel height of one pallet in the nearest stack
    x = w * 0.05
    placed = []
    order = range(n_stacks) if near_left else reversed(range(n_stacks))
    for i in order:
        s = scales[i]
        sw = unit_w * s
        bottom = h * 0.96 - (1 - s) * h * 0.6
        top = max(0.0, bottom - sizes[i] * p0 * s)
        placed.append((i, x, top, x + sw, bottom))
        x += sw + gap
    stack_list: list[tuple[Box, float]] = []
    blocks: list[Detection] = []
    for i, x1, y1, x2, y2 in placed:
        s = scales[i]
        stack_list.append((Box(x1=round(x1, 1), y1=round(y1, 1), x2=round(x2, 1), y2=round(y2, 1)),
                           round(0.6 + digest[10 + i] % 35 / 100, 2)))
        if no_blocks or s < 0.75:
            continue
        flag = digest[14 + i]
        layers = _mock_layers(sizes[i], flag >> 2)
        long_side = flag % 3 == 0  # one block per layer: the partner is hidden behind it
        missed = (flag >> 4) % 4 == 0 and len(layers) > 4  # one partner block missed in a middle layer
        step = (y2 - y1) / len(layers)
        bw = (x2 - x1) * 0.07
        bh = step * 0.45
        left = flag & 2 == 0  # which vertical edge was labelled
        for n, seen in enumerate(layers):
            if long_side or (missed and n == len(layers) // 2):
                seen = 1
            cy = y2 - (n + 0.5) * step
            for m in range(seen):
                off = (x2 - x1) * 0.01 + m * bw * 1.2  # the two blocks of a pair stand side by side
                bx1 = x1 + off if left else x2 - off - bw
                blocks.append(Detection(
                    id=0, box=Box(x1=round(bx1, 1), y1=round(cy - bh / 2, 1), x2=round(bx1 + bw, 1),
                                  y2=round(cy + bh / 2, 1)),
                    type=config.UNKNOWN, grade=config.UNKNOWN,
                    confidence=round(0.5 + digest[(2 * n + m + i) % len(digest)] % 45 / 100, 2)))
    blocks, stack_list = order_stack_block(blocks, stack_list)
    return RawDetections(detections=blocks, stacks=stack_list)


def detect_raw(image: Image.Image) -> RawDetections:
    """Detections (+ stack boxes in stack_block mode). Boxes are absolute pixels in `image`."""
    _resolve()
    model = _state["model"]
    if image.mode != "RGB":
        image = image.convert("RGB")
    if model is None:
        if config.mock_mode() == "stack_block":
            return _mock_stack_block(image)
        return RawDetections(detections=_mock_detect(image))
    conf = config.conf_threshold()
    kwargs: dict[str, Any] = {}
    imgsz = inference_imgsz()
    if imgsz:
        kwargs["imgsz"] = imgsz
    if _state["mode"] == "stack_block":
        conf = config.stack_block_conf_threshold()
        kwargs["max_det"] = 1000  # 4 stacks x 25 blocks is already 100 boxes
    # Ultralytics predictors keep per-call state and are not thread-safe; FastAPI runs
    # requests in a thread pool, so concurrent uploads must not share predict().
    w, h = image.size
    scale = 1.0
    if max(w, h) > MAX_PREDICT_SIDE:
        # The model works at `imgsz` anyway; shrinking a 48 MP photo first saves several
        # hundred MB of temporary arrays. Boxes are scaled back to the original size.
        scale = max(w, h) / MAX_PREDICT_SIDE
        image = image.resize((max(1, round(w / scale)), max(1, round(h / scale))),
                             Image.Resampling.BILINEAR)
    with _predict_lock:
        # Class-agnostic NMS: one pallet predicted as two classes (e.g. grade 1 and grade 2)
        # must stay one box, otherwise it is counted twice. NMS compares IoU, so a small block
        # inside a big stack box (IoU = block area / stack area) is never suppressed by it.
        results = model.predict(image, conf=conf, agnostic_nms=True, verbose=False, **kwargs)
    if not results:
        return RawDetections(stacks=[] if _state["mode"] == "stack_block" else None)
    return parse_yolo_raw(results[0], w, h, conf, scale)


def detect(image: Image.Image) -> list[Detection]:
    """Detect pallets (blocks for a stack_block model). Boxes are absolute pixels in `image`."""
    return detect_raw(image).detections
