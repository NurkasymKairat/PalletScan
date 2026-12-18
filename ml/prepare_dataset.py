#!/usr/bin/env python3
"""Build grouped train/val/test splits from a Roboflow YOLO export or a flat folder.

Photos of the same pallet stack (same session) are kept in ONE split so the test
set never contains a stack the model has already seen during training.

Examples
--------
    # Roboflow "YOLOv11" export: the zip itself or the unzipped folder
    python ml/prepare_dataset.py --src ~/Downloads/pallets.v1i.yolov11.zip --out ml/datasets/pallets
    python ml/prepare_dataset.py --src ~/Downloads/pallets-rf --out ml/datasets/pallets

    # Flat folder (images/ + labels/), group id taken from a CSV
    python ml/prepare_dataset.py --src raw/ --group-csv raw/groups.csv --overwrite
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

from pallet_classes import CLASS_NAMES, NUM_CLASSES  # noqa: E402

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


def parse_label_text(text: str, path: Path | str = "<text>") -> LabelReport:
    """Validate the content of one YOLO detection label file.

    Errors: wrong number of fields (polygons are rejected), non-numeric values,
    class id outside 0..5, centre/size outside [0, 1], non-positive width/height.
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
        if not cls_f.is_integer() or not 0 <= int(cls_f) < NUM_CLASSES:
            rep.errors.append(f"{where}: class id {parts[0]} not in 0..{NUM_CLASSES - 1}")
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


def validate_label_file(path: Path) -> LabelReport:
    if not path.exists():
        rep = LabelReport(path=path)
        rep.errors.append(f"{path}: label file missing")
        return rep
    return parse_label_text(path.read_text(encoding="utf-8"), path)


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
# Statistics
# --------------------------------------------------------------------------- #
def class_counts(label_files: list[Path | None]) -> Counter:
    c: Counter = Counter()
    for lf in label_files:
        if lf is None or not lf.exists():
            continue
        for cls, *_ in parse_label_text(lf.read_text(encoding="utf-8"), lf).boxes:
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


def dataset_counts(root: Path) -> dict:
    """Images/boxes per split of a prepared dataset (used by train.py sidecar)."""
    out = {}
    for s in SPLITS:
        img_dir, lab_dir = root / s / "images", root / s / "labels"
        if not img_dir.exists():
            continue
        imgs = [p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS]
        c = class_counts([lab_dir / (p.stem + ".txt") for p in imgs])
        out[s] = {"images": len(imgs), "boxes": sum(c.values()),
                  "per_class": {CLASS_NAMES[k]: c[k] for k in range(NUM_CLASSES)}}
    return out


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def write_data_yaml(out: Path) -> Path:
    import yaml

    p = out / "data.yaml"
    data = {"path": str(out.resolve()), "train": "train/images", "val": "val/images",
            "test": "test/images", "nc": NUM_CLASSES, "names": dict(enumerate(CLASS_NAMES))}
    p.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return p


def prepare(src: Path, out: Path, *, val: float = 0.15, test: float = 0.15, seed: int = 42,
            group_regex: str | None = DEFAULT_GROUP_REGEX, group_csv: Path | None = None,
            overwrite: bool = False, skip_invalid: bool = False, allow_unlabeled: bool = False,
            link: bool = False, log=print) -> dict:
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
                              allow_unlabeled=allow_unlabeled, link=False, log=log)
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

    remap = class_remap(read_names_from_export(src))
    if remap:
        log(f"NOTE: export class order differs from PalletScan order; remapping ids {remap}")

    samples = find_samples(src)
    if not samples:
        raise SystemExit(f"ERROR: no images found under {src}")

    # ---- validate labels
    kept, n_err, n_warn = [], 0, 0
    remapped_text: dict[Path, str] = {}
    for s in samples:
        if s.label is None:
            if allow_unlabeled:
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
            remapped_text[s.label] = text
        rep = parse_label_text(text, s.label)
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
        kept.append(s)
    if n_err and not skip_invalid:
        raise SystemExit(f"ERROR: {n_err} invalid label line(s). Fix them or pass --skip-invalid to drop those photos.")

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
    images: dict[str, int] = Counter()
    manifest: dict[str, list] = {s: [] for s in SPLITS}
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
        text = remapped_text.get(s.label) if s.label else None
        if text is None:
            text = s.label.read_text(encoding="utf-8") if s.label else ""
        lab_dst.write_text(text, encoding="utf-8")
        for cls, *_ in parse_label_text(text).boxes:
            per_split_counts[split][cls] += 1
        images[split] += 1
        manifest[split].append({"image": s.image.name, "group": s.group})
    for s in SPLITS:
        (out / s / "images").mkdir(parents=True, exist_ok=True)
        (out / s / "labels").mkdir(parents=True, exist_ok=True)

    summary = {
        "src": str(src), "seed": seed, "val_fraction": val, "test_fraction": test,
        "group_regex": None if group_csv else group_regex,
        "group_csv": str(group_csv) if group_csv else None,
        "groups": {s: split_groups[s] for s in SPLITS},
        "images": {s: images[s] for s in SPLITS},
        "boxes": {s: sum(per_split_counts[s].values()) for s in SPLITS},
        "per_class": {s: {CLASS_NAMES[k]: per_split_counts[s][k] for k in range(NUM_CLASSES)} for s in SPLITS},
        "files": manifest,
    }
    (out / "splits.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    yaml_path = write_data_yaml(out)

    log("")
    log(f"Groups: train={len(split_groups['train'])} val={len(split_groups['val'])} test={len(split_groups['test'])} "
        f"(total {len(group_sizes)})")
    log(balance_table(per_split_counts, dict(images)))
    log("")
    for w in imbalance_warnings(per_split_counts):
        log(f"WARNING: {w}")
    log(f"\nWrote {sum(images.values())} photos to {out}  (label warnings: {n_warn})")
    log(f"Ultralytics data file: {yaml_path}")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True,
                    help="Roboflow YOLO export (unzipped folder or the .zip itself) or flat images+labels folder")
    ap.add_argument("--out", type=Path, default=ML_DIR / "datasets" / "pallets")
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
            allow_unlabeled=a.allow_unlabeled, link=a.link)
    return 0


if __name__ == "__main__":
    sys.exit(main())
