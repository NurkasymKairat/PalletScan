"""Offline count errors by photo group for saved zero_shot.py responses."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

ML_DIR = Path(__file__).resolve().parents[1]
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from eval.metrics import counting_metrics  # noqa: E402

RESULTS = ML_DIR / "eval" / "results"
GROUPS = {
    "overall": ("all",),
    "stacks": ("1", "2-3", "4+"),
    "orientation": ("face", "side", "mixed"),
    "scene": ("yard", "truck"),
}
COLUMNS = ("dimension", "group", "photos", "mae", "bias", "exact_pct", "within_1_pct")


def csv_labels(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"photo", "count", "stacks", "orientation", "scene"} <= set(reader.fieldnames or []):
            raise ValueError("expected CSV headers: photo,count,stacks,orientation,scene")
        for row in reader:
            yield (row["photo"].strip(), int(row["count"]), int(row["stacks"]),
                   row["orientation"].strip(), row["scene"].strip())


def synth_labels(directory: Path, names: set[str]):
    for name in sorted(names):
        path = directory / (Path(name).stem + ".json")
        if not path.is_file():
            continue
        meta = json.loads(path.read_text(encoding="utf-8"))
        kept = [s for s in meta["stacks"] if s.get("keep", True)]
        views = {s["orientation"] for s in kept}
        if not views or not views <= {"face", "side"}:
            raise ValueError(f"{name}: expected visible stacks with face/side orientation")
        kind = meta["kind"]
        if kind not in {"single", "corner", "row", "yard", "truck"}:
            raise ValueError(f"{name}: unknown scene {kind}")
        yield (name, meta["total_front_row"], len(kept),
               "mixed" if len(views) > 1 else views.pop(), "truck" if kind == "truck" else "yard")


def grouped_rows(images: dict, labels):
    buckets = {(dim, group): [] for dim, groups in GROUPS.items() for group in groups}
    seen = set()
    for name, count, stacks, view, scene in labels:
        if not name or name in seen:
            raise ValueError(f"empty or duplicate photo name: {name}")
        seen.add(name)
        if type(count) is not int or count < 0 or stacks < 1:
            raise ValueError(f"{name}: invalid count or number of stacks")
        if view not in GROUPS["orientation"] or scene not in GROUPS["scene"]:
            raise ValueError(f"{name}: invalid orientation or scene")
        if name not in images:
            continue
        detections = images[name]
        if not isinstance(detections, list) or not all(isinstance(d, dict) for d in detections):
            raise ValueError(f"{name}: expected a list of baseline detections")
        size = "1" if stacks == 1 else "2-3" if stacks <= 3 else "4+"
        for key in (("overall", "all"), ("stacks", size), ("orientation", view), ("scene", scene)):
            buckets[key].append((count, len(detections)))

    if not buckets["overall", "all"]:
        raise ValueError("no saved predictions matched labelled photos")
    rows = []
    for (dim, group), pairs in buckets.items():
        metrics = counting_metrics([gt for gt, _ in pairs], [pred for _, pred in pairs])
        values = []
        for key in ("mae", "bias", "exact_rate", "within_1_rate"):
            value = metrics[key]
            scale = 100 if key.endswith("_rate") else 1
            values.append("" if value is None else f"{value * scale:.2f}")
        rows.append((dim, group, str(len(pairs)), *values))
    return rows, len(seen - images.keys()), len(images.keys() - seen)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=RESULTS / "zero_shot_predictions.json")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--labels", type=Path, help="CSV: photo,count,stacks,orientation,scene")
    source.add_argument("--meta", type=Path, help="Directory of synthetic scene JSON files")
    parser.add_argument("--out-dir", type=Path, default=RESULTS)
    args = parser.parse_args(argv)
    if not args.predictions.is_file():
        missing = " OPENAI_API_KEY is not set." if not os.getenv("OPENAI_API_KEY") else ""
        parser.error(f"No saved responses at {args.predictions}.{missing} Supply zero_shot.py output.")
    try:
        payload = json.loads(args.predictions.read_text(encoding="utf-8"))
        images = payload["images"]
        failed = payload.get("failed", {})
        if not isinstance(images, dict) or not isinstance(failed, dict) or images.keys() & failed.keys():
            raise ValueError("expected disjoint images and failed mappings")
        labels = (csv_labels(args.labels) if args.labels else
                  synth_labels(args.meta, images.keys() | failed.keys()))
        rows, missing, unlabelled = grouped_rows(images, labels)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, csv.Error) as exc:
        parser.error(f"Cannot score saved responses: {exc}")

    coverage = (f"Failed requests: {len(failed)}. Labels without a response: {missing}. "
                f"Responses without labels: {unlabelled}. Only matched responses are scored.")
    lines = ["# Zero-shot count errors", "", f"Model: {payload.get('model_version', 'unknown')}",
             "", coverage, "", "Bias = predicted minus true pallets per photo.", "",
             "| " + " | ".join(COLUMNS) + " |", "| " + " | ".join(["---"] * len(COLUMNS)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(cell or "—" for cell in row) + " |")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "baseline_groups.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (args.out_dir / "baseline_groups.csv").open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows([COLUMNS, *rows])
    print(coverage)
    print(f"Reports written to {args.out_dir}")


if __name__ == "__main__":
    main()
