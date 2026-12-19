#!/usr/bin/env python3
"""Build grouped train/val/test splits from a Roboflow YOLO export or a flat folder.

Photos of the same pallet stack (same session) are kept in ONE split so the test
set never contains a stack the model has already seen during training.

Class modes:
  --classes auto (default)    an export with exactly the two classes stack + block (aliases such as
                              stacks/blocks/стопка/штабель/кубик/кубики, any order) -> stack_block;
                              anything else -> single (the 6 type x grade classes too: pass
                              --classes six to keep them). The choice and the reason are printed.
  --classes stack_block       `0 stack`, `1 block` (remapped by name); the team's default model.
  --classes single            ONE class `pallet`: every box becomes class 0, whatever the
                              export's classes are. The model only counts boxes.
  --classes six               the 6 PalletScan classes (type x grade), validated/remapped.

An optional `counts.csv` (columns photo,count) in the export holds the trader's true
pallet count per photo; it is carried through to <out>/counts.csv and compared with the
labels (number of boxes; in stack_block mode the count the server's stack counting reads from
the labelled edges - not the number of block boxes, see ml/README.md).

Examples
--------
    # Roboflow "YOLOv11" export: the zip itself or the unzipped folder
    python ml/prepare_dataset.py --src ~/Downloads/pallets.v1i.yolov11.zip --out ml/datasets/pallets
    python ml/prepare_dataset.py --src ~/Downloads/pallets-rf --out ml/datasets/pallets

    # Flat folder (images/ + labels/), group id taken from a CSV
    python ml/prepare_dataset.py --src raw/ --group-csv raw/groups.csv --overwrite

    # 6-class dataset (type x grade)
    python ml/prepare_dataset.py --src export.zip --classes six --overwrite
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

ML_DIR = Path(__file__).resolve().parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from pallet_classes import (BLOCK_ID, CLASS_NAMES, COUNT_BUCKETS, DEFAULT_CLASS_MODE,  # noqa: E402
                           NUM_CLASSES, PREPARE_MODES, STACK_ID, class_names, count_bucket, stack_block_remap)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLITS = ("train", "val", "test")
# Photos are expected to be named "<stack id>_<photo no>", e.g. "stack012_03.jpg"
# or "2024-03-01-yard-a_7.jpg". Override with --group-regex or --group-csv.
DEFAULT_GROUP_REGEX = r"^(?P<group>.+?)[_\-]\d+$"
MIN_CLASS_SHARE = 0.10
EDGE_TOL = 1e-3


# --------------------------------------------------------------------------- #
# Label validation
# --------------------------------------------------------------------------- #
@dataclass
class LabelReport:
    path: Path
    boxes: list[tuple[int, float, float, float, float]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def parse_label_text(text: str, path: Path | str = "<text>", num_classes: int | None = NUM_CLASSES) -> LabelReport:
    """Validate the content of one YOLO detection label file.

    Errors: wrong number of fields (polygons are rejected), non-numeric values,
    class id outside 0..num_classes-1 (any non-negative id when num_classes is None),
    centre/size outside [0, 1], non-positive width/height.
    Warnings: box edges sticking out of the image by more than EDGE_TOL.
    """
    rep = LabelReport(path=Path(path))
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        where = f"{path}:{lineno}"
        if len(parts) != 5:
            kind = " (looks like a polygon/segmentation label)" if len(parts) > 5 else ""
            rep.errors.append(f"{where}: expected 5 values 'cls xc yc w h', got {len(parts)}{kind}")
            continue
        try:
            cls_f = float(parts[0])
            xc, yc, w, h = (float(p) for p in parts[1:])
        except ValueError:
            rep.errors.append(f"{where}: non-numeric value in {line!r}")
            continue
        if not cls_f.is_integer() or cls_f < 0 or (num_classes is not None and cls_f >= num_classes):
            rng = f"0..{num_classes - 1}" if num_classes is not None else ">= 0"
            rep.errors.append(f"{where}: class id {parts[0]} not in {rng}")
            continue
        cls = int(cls_f)
        if not all(0.0 <= v <= 1.0 for v in (xc, yc, w, h)):
            rep.errors.append(f"{where}: coordinates must be normalized to [0, 1]: {line!r}")
            continue
        if w <= 0 or h <= 0:
            rep.errors.append(f"{where}: zero-size box: {line!r}")
            continue
        if (xc - w / 2 < -EDGE_TOL or xc + w / 2 > 1 + EDGE_TOL
                or yc - h / 2 < -EDGE_TOL or yc + h / 2 > 1 + EDGE_TOL):
            rep.warnings.append(f"{where}: box extends outside the image: {line!r}")
        rep.boxes.append((cls, xc, yc, w, h))
    return rep


def validate_label_file(path: Path, num_classes: int | None = NUM_CLASSES) -> LabelReport:
    if not path.exists():
        rep = LabelReport(path=path)
        rep.errors.append(f"{path}: label file missing")
        return rep
    return parse_label_text(path.read_text(encoding="utf-8"), path, num_classes)


def collapse_to_single_class(text: str) -> str:
    """Rewrite every box line of a (validated) label file to class 0, coordinates untouched."""
    lines = []
    for ln in text.splitlines():
        parts = ln.split()
        if len(parts) == 5:
            lines.append(" ".join(["0"] + parts[1:]))
    return "\n".join(lines) + ("\n" if lines else "")


# --------------------------------------------------------------------------- #
# Discovering image/label pairs
# --------------------------------------------------------------------------- #
@dataclass
class Sample:
    image: Path
    label: Path | None
    group: str = ""


def _label_candidates(img: Path) -> list[Path]:
    cands = []
    parts = list(img.parts)
    # .../images/xxx.jpg -> .../labels/xxx.txt (last "images" component)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            cands.append(Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt"))
            break
    cands.append(img.with_suffix(".txt"))
    return cands


def find_samples(src: Path) -> list[Sample]:
    """All images under `src` (recursively) with their YOLO label file, if any."""
    samples = []
    for img in sorted(p for p in src.rglob("*") if p.suffix.lower() in IMAGE_EXTS and p.is_file()):
        if any(part.startswith(".") for part in img.relative_to(src).parts):
            continue
        label = next((c for c in _label_candidates(img) if c.exists()), None)
        samples.append(Sample(image=img, label=label))
    return samples


def find_export_yaml(src: Path) -> Path | None:
    """The export's data.yaml: at the top of `src`, or one folder down (zip with a top folder)."""
    for pattern in ("data.y*ml", "*/data.y*ml"):
        hits = sorted(p for p in src.glob(pattern) if p.suffix in (".yaml", ".yml"))
        if len(hits) > 1:
            raise SystemExit(f"ERROR: several data.yaml files under {src}: {[str(h) for h in hits]}. "
                             "Point --src at a single export.")
        if hits:
            return hits[0]
    return None


def read_names_from_export(src: Path) -> list[str] | None:
    """Class names from a Roboflow export's data.yaml, if present."""
    p = find_export_yaml(src)
    if p is None:
        return None
    import yaml

    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    names = data.get("names")
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    return [str(n) for n in names] if names else None


def class_remap(export_names: list[str] | None) -> dict[int, int] | None:
    """Map export class ids to PalletScan ids; None when no remap is needed."""
    if export_names is None or list(export_names) == CLASS_NAMES:
        return None
    if sorted(export_names) != sorted(CLASS_NAMES):
        raise SystemExit(
            f"ERROR: export classes {export_names} do not match the PalletScan classes {CLASS_NAMES}. "
            "Rename the classes in Roboflow and export again."
        )
    return {i: CLASS_NAMES.index(n) for i, n in enumerate(export_names)}


# --------------------------------------------------------------------------- #
# Grouping
# --------------------------------------------------------------------------- #
_RF_SUFFIX = re.compile(r"\.rf\.[0-9a-zA-Z]+$")
_RF_EXT = re.compile(r"_(jpe?g|png|bmp|webp|tiff?|heic)$", re.IGNORECASE)


def clean_stem(stem: str) -> str:
    """Undo Roboflow renaming: 'stack3_01_jpg.rf.9f8e7d' -> 'stack3_01'."""
    return _RF_EXT.sub("", _RF_SUFFIX.sub("", stem))


def load_group_csv(path: Path) -> dict[str, str]:
    """CSV with header 'filename,group'. filename may be with or without extension."""
    mapping = {}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not {"filename", "group"} <= set(reader.fieldnames):
            raise SystemExit(f"ERROR: {path} must have a header with columns 'filename,group'")
        for row in reader:
            fn = row["filename"].strip()
            mapping[fn] = row["group"].strip()
            mapping[Path(fn).stem] = row["group"].strip()
    return mapping


def group_of(image: Path, regex: re.Pattern | None, csv_map: dict[str, str] | None) -> tuple[str, bool]:
    """Return (group id, matched). Unmatched photos become their own group."""
    stem = clean_stem(image.stem)
    if csv_map is not None:
        for key in (image.name, image.stem, stem):
            if key in csv_map:
                return csv_map[key], True
        return stem, False
    if regex is not None:
        m = regex.search(stem)
        if m:
            g = m.groupdict().get("group") or (m.group(1) if m.groups() else m.group(0))
            return g, True
    return stem, False


def assign_groups(samples: list[Sample], regex: str | None, csv_path: Path | None) -> list[str]:
    """Fill Sample.group in place; returns the list of photo names that matched nothing."""
    csv_map = load_group_csv(csv_path) if csv_path else None
    pattern = re.compile(regex) if (regex and csv_map is None) else None
    unmatched = []
    for s in samples:
        s.group, ok = group_of(s.image, pattern, csv_map)
        if not ok:
            unmatched.append(s.image.name)
    return unmatched


# --------------------------------------------------------------------------- #
# Grouped split
# --------------------------------------------------------------------------- #
def grouped_split(groups: dict[str, int], val: float, test: float, seed: int) -> dict[str, list[str]]:
    """Assign whole groups to splits.

    `groups` maps group id -> number of photos. Groups are shuffled with a fixed
    seed, then test and val are filled until they reach their target share of
    photos; the rest goes to train. Deterministic for a given seed and input.
    """
    if val < 0 or test < 0 or val + test >= 1:
        raise ValueError("val and test fractions must be >= 0 and sum to < 1")
    ids = sorted(groups)
    random.Random(seed).shuffle(ids)
    total = sum(groups.values())
    out: dict[str, list[str]] = {s: [] for s in SPLITS}
    targets = [("test", test * total), ("val", val * total)]
    i = 0
    for split, target in targets:
        if target <= 0:
            continue
        got = 0
        # always leave at least one group for train
        while i < len(ids) - 1 and (got < target and (got == 0 or got + groups[ids[i]] / 2 <= target)):
            out[split].append(ids[i])
            got += groups[ids[i]]
            i += 1
    out["train"].extend(ids[i:])
    for s in SPLITS:
        out[s].sort()
    return out

# --------------------------------------------------------------------------- #
# Trader counts (counts.csv: photo,count)
# --------------------------------------------------------------------------- #
COUNTS_FILE = "counts.csv"


def find_counts_csv(src: Path) -> Path | None:
    """counts.csv at the top of `src` or one folder down (zip with a top folder)."""
    for pattern in (COUNTS_FILE, f"*/{COUNTS_FILE}"):
        hits = sorted(src.glob(pattern))
        if len(hits) > 1:
            raise SystemExit(f"ERROR: several {COUNTS_FILE} files under {src}: {[str(h) for h in hits]}")
        if hits:
            return hits[0]
    return None


def load_counts_csv(path: Path) -> dict[str, int]:
    """Trader ground truth: CSV with header 'photo,count' -> {photo file name: count}.

    Raises SystemExit with a readable message on a missing header, a non-integer or
    negative count, or the same photo listed twice with different counts.
    """
    out: dict[str, int] = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields = [h.strip().lower() for h in (reader.fieldnames or [])]
        if not {"photo", "count"} <= set(fields):
            raise SystemExit(f"ERROR: {path} must have a header with columns 'photo,count'")
        reader.fieldnames = fields
        for lineno, row in enumerate(reader, start=2):
            photo = (row.get("photo") or "").strip()
            raw = (row.get("count") or "").strip()
            if not photo and not raw:
                continue
            try:
                n = int(raw)
                if n < 0:
                    raise ValueError
            except ValueError:
                raise SystemExit(f"ERROR: {path}:{lineno}: count must be a whole number >= 0, got {raw!r}") from None
            if photo in out and out[photo] != n:
                raise SystemExit(f"ERROR: {path}:{lineno}: {photo} listed twice with different counts")
            out[photo] = n
    return out


def lookup_count(counts: dict[str, int], image: Path | str) -> int | None:
    """Trader count of a photo: by file name, stem, or the Roboflow-cleaned stem
    (Roboflow renames stack012_01.jpg to stack012_01_jpg.rf.<hash>.jpg)."""
    image = Path(image)
    stem = clean_stem(image.stem)
    for key in (image.name, image.stem, stem):
        if key in counts:
            return counts[key]
    by_stem = {clean_stem(Path(k).stem): v for k, v in counts.items()}
    return by_stem.get(stem)


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def class_counts(label_files: list[Path | None]) -> Counter:
    c: Counter = Counter()
    for lf in label_files:
        if lf is None or not lf.exists():
            continue
        for cls, *_ in parse_label_text(lf.read_text(encoding="utf-8"), lf, None).boxes:
            c[cls] += 1
    return c


def balance_table(per_split: dict[str, Counter], images: dict[str, int]) -> str:
    header = ["class"] + [f"{s} (n, %)" for s in per_split] + ["all (n, %)"]
    total_c: Counter = sum(per_split.values(), Counter())
    rows = []
    for cid, name in enumerate(CLASS_NAMES):
        row = [f"{cid} {name}"]
        for c in list(per_split.values()) + [total_c]:
            n = sum(c.values())
            row.append(f"{c[cid]} ({100 * c[cid] / n:.1f}%)" if n else "0 (-)")
        rows.append(row)
    rows.append(["boxes"] + [str(sum(c.values())) for c in per_split.values()] + [str(sum(total_c.values()))])
    rows.append(["images"] + [str(images.get(s, 0)) for s in per_split] + [str(sum(images.values()))])
    return _table(header, rows)


def _table(header: list[str], rows: list[list[str]]) -> str:
    widths = [max(len(r[i]) for r in rows + [header]) for i in range(len(header))]
    fmt = lambda r: "  ".join(v.ljust(w) for v, w in zip(r, widths))  # noqa: E731
    return "\n".join([fmt(header), fmt(["-" * w for w in widths])] + [fmt(r) for r in rows])


def imbalance_warnings(per_split: dict[str, Counter], min_share: float = MIN_CLASS_SHARE) -> list[str]:
    warns = []
    scopes = {"all splits": sum(per_split.values(), Counter()), **per_split}
    for scope, c in scopes.items():
        n = sum(c.values())
        if not n:
            warns.append(f"{scope}: no boxes at all")
            continue
        for cid, name in enumerate(CLASS_NAMES):
            share = c[cid] / n
            if share < min_share:
                warns.append(f"{scope}: class '{name}' is {100 * share:.1f}% of boxes (< {100 * min_share:.0f}%)")
    return warns


def boxes_per_photo_stats(counts: list[int]) -> dict:
    """min/median/max/mean boxes per photo and a histogram by stack size bucket."""
    if not counts:
        return {"photos": 0, "min": None, "median": None, "max": None, "mean": None,
                "buckets": {b: 0 for b in COUNT_BUCKETS}}
    import statistics

    buckets = Counter(count_bucket(n) for n in counts)
    return {"photos": len(counts), "min": min(counts), "median": statistics.median(counts), "max": max(counts),
            "mean": round(sum(counts) / len(counts), 2), "buckets": {b: buckets[b] for b in COUNT_BUCKETS}}


def count_stats_table(per_split: dict[str, list[int]]) -> str:
    """Boxes-per-photo table (single-class mode): what matters for counting."""
    scopes = {**per_split, "all": [n for v in per_split.values() for n in v]}
    stats = {k: boxes_per_photo_stats(v) for k, v in scopes.items()}
    header = ["pallets per photo"] + list(scopes)
    rows = [["photos"] + [str(stats[k]["photos"]) for k in scopes],
            ["boxes"] + [str(sum(scopes[k])) for k in scopes]]
    for key in ("min", "median", "max", "mean"):
        rows.append([key] + [("-" if stats[k][key] is None else f"{stats[k][key]:g}") for k in scopes])
    for b in COUNT_BUCKETS:
        rows.append([f"photos with {b}"] + [str(stats[k]["buckets"][b]) for k in scopes])
    return _table(header, rows)


def dataset_counts(root: Path, names: list[str] | None = None) -> dict:
    """Images/boxes per split of a prepared dataset (used by train.py sidecar).

    `names` defaults to the class names in <root>/data.yaml (6 classes if absent).
    """
    if names is None:
        names = read_names_from_export(root) if (root / "data.yaml").exists() else None
        names = names or CLASS_NAMES
    out = {}
    for s in SPLITS:
        img_dir, lab_dir = root / s / "images", root / s / "labels"
        if not img_dir.exists():
            continue
        imgs = [p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS]
        c = class_counts([lab_dir / (p.stem + ".txt") for p in imgs])
        out[s] = {"images": len(imgs), "boxes": sum(c.values()),
                  "per_class": {n: c[k] for k, n in enumerate(names)}}
        extra = sorted(k for k in c if k >= len(names))
        if extra:
            out[s]["unknown_class_ids"] = extra
    return out


# --------------------------------------------------------------------------- #
# stack_block: per-photo label statistics
# --------------------------------------------------------------------------- #
def choose_class_mode(requested: str, export_names: list[str] | None) -> tuple[str, str]:
    """(mode, reason) for --classes; 'auto' looks at the export's class names."""
    if requested not in PREPARE_MODES:
        raise SystemExit(f"ERROR: --classes must be one of {PREPARE_MODES}, got {requested!r}")
    sb = stack_block_remap(export_names)
    if requested == "stack_block":
        if sb is None:
            raise SystemExit(f"ERROR: --classes stack_block needs an export with exactly two classes, a stack and a "
                             f"block (e.g. 'stack', 'block', 'стопка', 'кубик'); this export has {export_names}")
        return "stack_block", "requested with --classes stack_block"
    if requested != "auto":
        return requested, f"requested with --classes {requested}"
    if sb is not None:
        return "stack_block", f"auto: the export has exactly the classes stack + block ({export_names})"
    if export_names and sorted(export_names) == sorted(CLASS_NAMES):
        return "single", ("auto: the export has the 6 type x grade classes; they are collapsed to one class "
                          "'pallet' (pass --classes six to keep them)")
    shown = export_names if export_names else "unknown, no data.yaml"
    return "single", f"auto: export classes {shown} are not stack + block; every box becomes 'pallet'"


def stack_block_photo(boxes: list[tuple[int, float, float, float, float]], width: int, height: int) -> dict:
    """Label statistics of one stack_block photo: stacks, blocks per stack (assigned like the
    server does), blocks in no stack, block sizes in pixels (shorter side), label pallet count.

    `label_count` is the server's count_photo on the labels (each labelled edge read as layers:
    pairs side by side, or one block per layer from the long side; eval/stack_block.py); the
    number of block boxes is not the pallet count. `countable` is False when a stack has no blocks
    (its pallets cannot be read from the labels; label_count then holds the server's estimate)."""
    from eval import stack_block as sb

    to_px = lambda b: ((b[1] - b[3] / 2) * width, (b[2] - b[4] / 2) * height,  # noqa: E731
                       (b[1] + b[3] / 2) * width, (b[2] + b[4] / 2) * height)
    items = [{"cls": b[0], "box": to_px(b)} for b in boxes if b[0] in (STACK_ID, BLOCK_ID)]
    lab = sb.label_counts(items, (width, height))
    per_stack = lab["blocks_per_stack"]
    return {"stacks": len(lab["stacks"]), "blocks_per_stack": per_stack, "unassigned": lab["unassigned"],
            "stacks_without_blocks": sum(n == 0 for n in per_stack),
            "block_sizes": [round(min(b[2] - b[0], b[3] - b[1]), 1) for b in lab["blocks"]],
            "counts_per_stack": lab["counts_per_stack"], "label_count": lab["label_count"],
            "countable": lab["count"] is not None}


def _dist(values: list[float]) -> dict:
    import statistics

    if not values:
        return {"n": 0, "min": None, "median": None, "max": None}
    return {"n": len(values), "min": min(values), "median": statistics.median(values), "max": max(values)}


def stack_block_table(per_split: dict[str, list[dict]]) -> str:
    scopes = {**per_split, "all": [p for v in per_split.values() for p in v]}
    rows = []
    def cell(d, digits=0):
        return "-" if d["n"] == 0 else "/".join(f"{d[k]:.{digits}f}" for k in ("min", "median", "max"))
    stats = {}
    for k, photos in scopes.items():
        bps = [n for p in photos for n in p["blocks_per_stack"]]
        stats[k] = {
            "photos": str(len(photos)),
            "stacks per photo (min/med/max)": cell(_dist([p["stacks"] for p in photos])),
            "blocks per stack (min/med/max)": cell(_dist(bps)),
            "stacks without blocks": (f"{sum(n == 0 for n in bps)} ({100 * sum(n == 0 for n in bps) / len(bps):.0f}%)"
                                      if bps else "-"),
            "blocks in no stack": str(sum(p["unassigned"] for p in photos)),
            "block size px (min/med/max)": cell(_dist([s for p in photos for s in p["block_sizes"]]), 1),
        }
    header = ["stack_block labels"] + list(scopes)
    for key in next(iter(stats.values())):
        rows.append([key] + [stats[k][key] for k in scopes])
    return _table(header, rows)


def stack_block_summary(photos: list[dict]) -> dict:
    bps = [n for p in photos for n in p["blocks_per_stack"]]
    return {"photos": len(photos), "stacks_per_photo": _dist([p["stacks"] for p in photos]),
            "blocks_per_stack": _dist(bps),
            "stacks_without_blocks": sum(n == 0 for n in bps),
            "stacks_without_blocks_share": (sum(n == 0 for n in bps) / len(bps)) if bps else None,
            "blocks_in_no_stack": sum(p["unassigned"] for p in photos),
            "block_size_px": _dist([s for p in photos for s in p["block_sizes"]])}


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def write_data_yaml(out: Path, names: list[str] | None = None) -> Path:
    import yaml

    names = list(names or CLASS_NAMES)
    p = out / "data.yaml"
    data = {"path": str(out.resolve()), "train": "train/images", "val": "val/images",
            "test": "test/images", "nc": len(names), "names": dict(enumerate(names))}
    p.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return p


def prepare(src: Path, out: Path, *, val: float = 0.15, test: float = 0.15, seed: int = 42,
            group_regex: str | None = DEFAULT_GROUP_REGEX, group_csv: Path | None = None,
            overwrite: bool = False, skip_invalid: bool = False, allow_unlabeled: bool = False,
            link: bool = False, classes: str = DEFAULT_CLASS_MODE, log=print) -> dict:
    if classes not in PREPARE_MODES:
        raise SystemExit(f"ERROR: --classes must be one of {PREPARE_MODES}, got {classes!r}")
    src, out = src.expanduser().resolve(), out.expanduser().resolve()
    if src.is_file() and src.suffix.lower() == ".zip":
        if link:
            raise SystemExit("ERROR: --link cannot be used with a zip file (images would point into a temp folder)")
        import tempfile
        import zipfile

        with tempfile.TemporaryDirectory(prefix="palletscan-src-") as tmp:
            log(f"Extracting {src.name} ...")
            with zipfile.ZipFile(src) as zf:
                zf.extractall(tmp)
            summary = prepare(Path(tmp), out, val=val, test=test, seed=seed, group_regex=group_regex,
                              group_csv=group_csv, overwrite=overwrite, skip_invalid=skip_invalid,
                              allow_unlabeled=allow_unlabeled, link=False, classes=classes, log=log)
        summary["src"] = str(src)
        (out / "splits.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return summary
    if not src.is_dir():
        raise SystemExit(f"ERROR: source folder not found: {src}")
    if out == src or src in out.parents:
        raise SystemExit("ERROR: --out must not be inside --src")
    if out.exists() and any(out.iterdir()):
        if not overwrite:
            raise SystemExit(f"ERROR: {out} is not empty (use --overwrite to replace it)")
        shutil.rmtree(out)

    export_names = read_names_from_export(src)
    classes, reason = choose_class_mode(classes, export_names)
    log(f"Class mode: {classes} - {reason}")
    names_out = class_names(classes)
    remap = None
    if classes == "stack_block":
        remap = stack_block_remap(export_names)
        log(f"  remapping export classes by name: "
            + ", ".join(f"{i} {export_names[i]!r} -> {t} {names_out[t]}" for i, t in sorted(remap.items())))
        if all(i == t for i, t in remap.items()):
            remap = None
        num_classes: int | None = 2
    elif classes == "six":
        remap = class_remap(export_names)
        if remap:
            log(f"NOTE: export class order differs from PalletScan order; remapping ids {remap}")
        num_classes = NUM_CLASSES
    else:
        # single: any class id of the export becomes 0 `pallet`; ids are only checked
        # against the export's own class list when it has one.
        num_classes = len(export_names) if export_names else None
        log(f"  every box becomes class 0 'pallet' "
            f"(export classes: {export_names if export_names else 'unknown, no data.yaml'})")

    counts_path = find_counts_csv(src)
    trader_counts = load_counts_csv(counts_path) if counts_path else {}
    if counts_path:
        log(f"Trader counts: {counts_path.name} with {len(trader_counts)} photo(s)")

    samples = find_samples(src)
    if not samples:
        raise SystemExit(f"ERROR: no images found under {src}")

    # ---- validate labels
    kept, n_err, n_warn = [], 0, 0
    label_text: dict[Path, str] = {}
    source_class_boxes: Counter = Counter()
    for s in samples:
        if s.label is None:
            n_trader = lookup_count(trader_counts, s.image)
            if n_trader:
                log(f"WARNING: no label file for {s.image.name} (trader count {n_trader}) - skipped. To score it "
                    f"before labelling, copy it into {out / 'test' / 'images'} without a label file "
                    "(eval_detection.py --counts scores it against the trader count).")
            elif allow_unlabeled:
                kept.append(s)
            else:
                log(f"WARNING: no label file for {s.image} - skipped (use --allow-unlabeled for background photos)")
            continue
        text = s.label.read_text(encoding="utf-8")
        if remap:
            lines = []
            for ln in text.splitlines():
                parts = ln.split()
                if parts and parts[0].lstrip("-").isdigit() and int(parts[0]) in remap:
                    parts[0] = str(remap[int(parts[0])])
                lines.append(" ".join(parts))
            text = "\n".join(lines) + ("\n" if lines else "")
        rep = parse_label_text(text, s.label, num_classes)
        for w in rep.warnings:
            log(f"WARNING: {w}")
        n_warn += len(rep.warnings)
        if rep.errors:
            n_err += len(rep.errors)
            for e in rep.errors:
                log(f"ERROR: {e}")
            if not skip_invalid:
                continue
            log(f"  -> dropping {s.image.name}")
            continue
        if classes == "single":
            source_class_boxes.update(b[0] for b in rep.boxes)
            text = collapse_to_single_class(text)
        label_text[s.label] = text
        kept.append(s)
    if n_err and not skip_invalid:
        raise SystemExit(f"ERROR: {n_err} invalid label line(s). Fix them or pass --skip-invalid to drop those photos.")

    mapping: list[dict] = []
    if classes == "single":
        for cid in sorted(source_class_boxes):
            src_name = export_names[cid] if export_names and cid < len(export_names) else f"class {cid}"
            mapping.append({"source_id": cid, "source_name": src_name, "target": "0 pallet",
                            "boxes": source_class_boxes[cid]})
        log("Class mapping (everything -> 0 pallet):")
        for m in mapping:
            log(f"  {m['source_id']} {m['source_name']!r:30s} -> 0 pallet   {m['boxes']} boxes")
        if not mapping:
            log("  (no boxes)")

    # ---- duplicate names (Roboflow train/valid/test may contain the same name)
    names = Counter(s.image.name for s in kept)
    dups = [n for n, k in names.items() if k > 1]
    if dups:
        raise SystemExit(f"ERROR: duplicate image file names: {dups[:5]} ...")

    # ---- group + split
    unmatched = assign_groups(kept, group_regex, group_csv)
    if unmatched:
        log(f"WARNING: {len(unmatched)} photo(s) did not match the grouping rule and form their own group "
            f"(e.g. {unmatched[:3]}). Check --group-regex / --group-csv.")
    group_sizes = Counter(s.group for s in kept)
    split_groups = grouped_split(dict(group_sizes), val, test, seed)
    group_to_split = {g: s for s, gs in split_groups.items() for g in gs}

    # ---- write
    per_split_counts: dict[str, Counter] = {s: Counter() for s in SPLITS}
    per_split_photo_boxes: dict[str, list[int]] = {s: [] for s in SPLITS}
    images: dict[str, int] = Counter()
    manifest: dict[str, list] = {s: [] for s in SPLITS}
    counts_rows: list[tuple[str, int, str]] = []
    mismatches: list[str] = []
    unverifiable: list[str] = []
    sb_photos: dict[str, list[dict]] = {s: [] for s in SPLITS}
    sb_warnings: list[str] = []
    used_count_keys: set[str] = set()
    for s in kept:
        split = group_to_split[s.group]
        img_dst = out / split / "images" / s.image.name
        lab_dst = out / split / "labels" / (s.image.stem + ".txt")
        img_dst.parent.mkdir(parents=True, exist_ok=True)
        lab_dst.parent.mkdir(parents=True, exist_ok=True)
        if link:
            img_dst.symlink_to(s.image)
        else:
            shutil.copy2(s.image, img_dst)
        text = label_text.get(s.label, "") if s.label else ""
        lab_dst.write_text(text, encoding="utf-8")
        boxes = parse_label_text(text, lab_dst, None).boxes
        for cls, *_ in boxes:
            per_split_counts[split][cls] += 1
        per_split_photo_boxes[split].append(len(boxes))
        images[split] += 1
        entry = {"image": s.image.name, "group": s.group}
        sb = None
        if classes == "stack_block" and s.label is not None:
            from eval.common import image_size

            sb = stack_block_photo(boxes, *image_size(s.image))
            sb_photos[split].append(sb)
            entry.update(stacks=sb["stacks"], blocks_per_stack=sb["blocks_per_stack"],
                         label_count=sb["label_count"])
            if sb["unassigned"]:
                sb_warnings.append(f"{s.image.name}: {sb['unassigned']} block(s) whose centre is in no stack box "
                                   "(missing stack box, or a block of a back-row stack)")
        n_trader = lookup_count(trader_counts, s.image)
        if n_trader is not None:
            entry["trader_count"] = n_trader
            counts_rows.append((s.image.name, n_trader, split))
            used_count_keys.add(clean_stem(s.image.stem))
            if sb is not None:
                read = [n for n in sb["counts_per_stack"] if n is not None]
                if not sb["countable"]:
                    unverifiable.append(f"{s.image.name}: {sb['stacks_without_blocks']} of {sb['stacks']} stack(s) "
                                        f"without blocks (labelled edges read {sum(read)}, trader count {n_trader})")
                    if sum(read) > n_trader:
                        mismatches.append(f"{s.image.name}: the labelled edges already read {sum(read)}, more than "
                                          f"the trader count {n_trader}")
                elif n_trader != sb["label_count"]:
                    extra = sb["label_count"] - sum(read)
                    mismatches.append(f"{s.image.name}: labelled edges read {read}"
                                      + (f" + {extra} in a column outside stacks" if extra else "")
                                      + f" = {sb['label_count']}, trader count {n_trader}")
            elif s.label is not None and n_trader != len(boxes):
                mismatches.append(f"{s.image.name}: {len(boxes)} labelled boxes, trader count {n_trader}")
        manifest[split].append(entry)
    for s in SPLITS:
        (out / s / "images").mkdir(parents=True, exist_ok=True)
        (out / s / "labels").mkdir(parents=True, exist_ok=True)

    if counts_path:
        # One file for all splits; photo = output file name, so eval_detection.py --counts
        # can use it directly for the test split (other rows are ignored there).
        with open(out / COUNTS_FILE, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["photo", "count", "split"])
            w.writerows(sorted(counts_rows, key=lambda r: (r[2], r[0])))
        unused = sorted(k for k in trader_counts if clean_stem(Path(k).stem) not in used_count_keys)
        if unused:
            log(f"WARNING: {len(unused)} row(s) of {counts_path.name} match no kept photo, e.g. {unused[:3]}")

    summary = {
        "src": str(src), "seed": seed, "val_fraction": val, "test_fraction": test,
        "classes": classes, "names": names_out,
        "group_regex": None if group_csv else group_regex,
        "group_csv": str(group_csv) if group_csv else None,
        "groups": {s: split_groups[s] for s in SPLITS},
        "images": {s: images[s] for s in SPLITS},
        "boxes": {s: sum(per_split_counts[s].values()) for s in SPLITS},
        "files": manifest,
    }
    summary["class_mode_reason"] = reason
    if classes == "six":
        summary["per_class"] = {s: {CLASS_NAMES[k]: per_split_counts[s][k] for k in range(NUM_CLASSES)}
                                for s in SPLITS}
    elif classes == "stack_block":
        summary["per_class"] = {s: {n: per_split_counts[s][k] for k, n in enumerate(names_out)} for s in SPLITS}
        summary["stack_block"] = {s: stack_block_summary(sb_photos[s]) for s in SPLITS}
        summary["stack_block"]["all"] = stack_block_summary([p for s in SPLITS for p in sb_photos[s]])
        summary["stack_block"]["warnings"] = sb_warnings
    else:
        summary["class_mapping"] = mapping
        summary["boxes_per_photo"] = {s: boxes_per_photo_stats(per_split_photo_boxes[s]) for s in SPLITS}
        summary["boxes_per_photo"]["all"] = boxes_per_photo_stats(
            [n for s in SPLITS for n in per_split_photo_boxes[s]])
    if counts_path:
        summary["trader_counts"] = {"file": str(counts_path), "photos": len(counts_rows),
                                    "label_mismatches": mismatches, "not_verifiable": unverifiable}
    (out / "splits.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    yaml_path = write_data_yaml(out, names_out)

    log("")
    log(f"Groups: train={len(split_groups['train'])} val={len(split_groups['val'])} test={len(split_groups['test'])} "
        f"(total {len(group_sizes)})")
    if classes == "six":
        log(balance_table(per_split_counts, dict(images)))
        log("")
        for w in imbalance_warnings(per_split_counts):
            log(f"WARNING: {w}")
    elif classes == "stack_block":
        log(stack_block_table(sb_photos))
        allb = summary["stack_block"]["all"]
        if allb["stacks_without_blocks"]:
            log(f"NOTE: {allb['stacks_without_blocks']} stack(s) have no blocks (far/small stacks): the server "
                "estimates them by height; their true count can only be checked with counts.csv.")
        for w in sb_warnings[:20]:
            log(f"WARNING: {w}")
        if len(sb_warnings) > 20:
            log(f"  ... and {len(sb_warnings) - 20} more (see splits.json)")
    else:
        log(count_stats_table(per_split_photo_boxes))
    if unverifiable:
        log("")
        log(f"NOTE: {len(unverifiable)} photo(s) with a trader count cannot be checked against the labels, because "
            "some stacks have no blocks (estimated stacks):")
        for m in unverifiable[:10]:
            log(f"  {m}")
    if mismatches:
        log("")
        what = ("the count read from the labelled edges (layers of pairs, as the server counts)"
                if classes == "stack_block" else "the number of labelled boxes")
        log(f"WARNING: {len(mismatches)} photo(s) where {what} differs from the trader "
            "count (check for missed or extra boxes" + (", an edge not labelled top to bottom, or a "
            "long-side stack - read as 2 x layers - 1, it can be one off" if classes == "stack_block" else "")
            + "):")
        for m in mismatches[:20]:
            log(f"  {m}")
        if len(mismatches) > 20:
            log(f"  ... and {len(mismatches) - 20} more (see splits.json)")
    log(f"\nWrote {sum(images.values())} photos to {out}  (classes: {classes} {names_out}, "
        f"label warnings: {n_warn})")
    log(f"Ultralytics data file: {yaml_path}")
    if counts_path:
        log(f"Trader counts: {out / COUNTS_FILE} ({len(counts_rows)} photos)")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True,
                    help="Roboflow YOLO export (unzipped folder or the .zip itself) or flat images+labels folder")
    ap.add_argument("--out", type=Path, default=ML_DIR / "datasets" / "pallets")
    ap.add_argument("--classes", choices=PREPARE_MODES, default=DEFAULT_CLASS_MODE,
                    help="'auto' (default): stack_block when the export has exactly the classes stack + block, "
                         "else single; 'stack_block'; 'single': one class 'pallet'; 'six': type x grade")
    ap.add_argument("--val", type=float, default=0.15, help="fraction of photos for val (default 0.15)")
    ap.add_argument("--test", type=float, default=0.15, help="fraction of photos for test (default 0.15)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--group-regex", default=DEFAULT_GROUP_REGEX,
                    help="regex applied to the (Roboflow-cleaned) file stem; named group 'group' or "
                         f"first group is the stack id (default: {DEFAULT_GROUP_REGEX!r})")
    ap.add_argument("--group-csv", type=Path, help="CSV 'filename,group' (overrides --group-regex)")
    ap.add_argument("--overwrite", action="store_true", help="delete --out first if it is not empty")
    ap.add_argument("--skip-invalid", action="store_true", help="drop photos with invalid labels instead of failing")
    ap.add_argument("--allow-unlabeled", action="store_true", help="keep photos without label file as background")
    ap.add_argument("--link", action="store_true", help="symlink images instead of copying")
    a = ap.parse_args(argv)
    prepare(a.src, a.out, val=a.val, test=a.test, seed=a.seed, group_regex=a.group_regex,
            group_csv=a.group_csv, overwrite=a.overwrite, skip_invalid=a.skip_invalid,
            allow_unlabeled=a.allow_unlabeled, link=a.link, classes=a.classes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
