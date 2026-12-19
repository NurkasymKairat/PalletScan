#!/usr/bin/env python3
"""Fine-tune an Ultralytics YOLO detector on the PalletScan dataset.

After training, the best checkpoint is copied to backend/models/pallet.pt and a
sidecar backend/models/pallet.json records date, class mode and names, the image size
(the backend predicts at that size), dataset counts, arguments and validation metrics.

The classes come from the prepared dataset (<dataset>/data.yaml written by
prepare_dataset.py): `stack` + `block` (team default), one class `pallet` (count-only
model) or the 6 type x grade classes (`prepare_dataset.py --classes six`).

Image size: blocks are small, so a stack_block dataset trains at --imgsz 1280 by default
(the others at 640). On a Colab T4 (16 GB) yolo11n at 1280 fits --batch 8 (16 may run out of
memory; --batch -1 lets Ultralytics pick); yolo11s at 1280 needs --batch 4. If CUDA runs out of
memory, halve --batch; if it still does, use --imgsz 960 and expect more missed far blocks.

Examples
--------
    python ml/train.py                                  # yolo11n, 100 epochs, auto device
    python ml/train.py --epochs 150 --batch 8 --device cpu
    python ml/train.py --device 0 --batch 8             # Colab GPU, stack_block at 1280
    python ml/train.py --dry-run                        # check paths/dataset without training
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import shutil
import sys
from pathlib import Path

ML_DIR = Path(__file__).resolve().parent
REPO_DIR = ML_DIR.parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from pallet_classes import CLASS_NAMES, MODEL_MODE, mode_of_names  # noqa: E402
from prepare_dataset import dataset_counts  # noqa: E402

DEFAULT_OUT = REPO_DIR / "backend" / "models" / "pallet.pt"


def _names_list(names) -> list[str] | None:
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    return [str(n) for n in names] if names else None


def resolve_data_yaml(data: Path, run_root: Path) -> tuple[Path, Path, list[str]]:
    """Write a copy of the data yaml with an absolute dataset path.

    Relative `path:` values are resolved against the repository root, then the
    yaml's own folder. The class names are taken from the prepared dataset's own
    data.yaml when it exists (prepare_dataset.py decides the class mode), else from
    `data`. They must be one class (count-only) or the 6 PalletScan classes.
    Returns (resolved yaml path, dataset root, class names).
    """
    import yaml

    cfg = yaml.safe_load(data.read_text(encoding="utf-8")) or {}
    root = Path(cfg.get("path") or data.parent)
    if not root.is_absolute():
        for base in (REPO_DIR, data.parent, Path.cwd()):
            if (base / root).exists():
                root = base / root
                break
        else:
            root = REPO_DIR / root
    root = root.resolve()
    names = _names_list(cfg.get("names"))
    ds_yaml = root / "data.yaml"
    if ds_yaml.is_file() and ds_yaml.resolve() != data.resolve():
        ds_names = _names_list((yaml.safe_load(ds_yaml.read_text(encoding="utf-8")) or {}).get("names"))
        if ds_names and ds_names != names:
            print(f"Classes from the prepared dataset {ds_yaml}: {ds_names}"
                  + (f" (overrides {names} in {data.name})" if names else ""))
            names = ds_names
    names = names or list(CLASS_NAMES)
    if mode_of_names(names) is None:
        raise SystemExit(f"ERROR: class names in {data} ({names}) are neither one class (count-only), "
                         f"stack + block, nor the 6 PalletScan classes {CLASS_NAMES}. Run prepare_dataset.py again.")
    cfg.update({"path": str(root), "names": dict(enumerate(names)), "nc": len(names)})
    run_root.mkdir(parents=True, exist_ok=True)
    out = run_root / "data.resolved.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out, root, names


def resolve_model(model: str) -> str:
    """Return an absolute path for local weights, or download official weights to a cache.

    Ultralytics downloads a bare official name such as ``yolo11n.pt`` into the
    *current directory*, which would drop a 5 MB file into the repository root.
    Official names are fetched into the Ultralytics config dir instead and reused.
    Model yaml files (training from scratch, e.g. ``yolo11n.yaml``) are passed through.
    """
    p = Path(model).expanduser()
    if p.is_file():
        return str(p.resolve())
    if p.suffix != ".pt" or p.name != model:  # yaml config, or a path that does not exist
        if p.suffix == ".pt":
            raise SystemExit(f"ERROR: weights file not found: {model}")
        return model
    from ultralytics.utils import USER_CONFIG_DIR
    from ultralytics.utils.downloads import attempt_download_asset

    cache = Path(USER_CONFIG_DIR) / "pretrained"
    cache.mkdir(parents=True, exist_ok=True)
    try:
        return str(Path(attempt_download_asset(cache / p.name)).resolve())
    except Exception as e:  # network blocked, unknown name, ...
        raise SystemExit(
            f"ERROR: could not download pretrained weights {model!r} ({type(e).__name__}: {e}).\n"
            f"Download it manually from https://github.com/ultralytics/assets/releases and pass "
            f"--model /path/to/{p.name}, or train from scratch with --model {p.stem}.yaml (much worse "
            "on a small dataset)."
        ) from e


def extract_metrics(results, trainer) -> dict:
    """Pull final validation metrics out of whatever this Ultralytics version returns."""
    raw = {}
    if results is not None and getattr(results, "results_dict", None):
        raw = dict(results.results_dict)
    elif trainer is not None and getattr(trainer, "metrics", None):
        raw = dict(trainer.metrics)
    pretty = {
        "precision": raw.get("metrics/precision(B)"),
        "recall": raw.get("metrics/recall(B)"),
        "mAP50": raw.get("metrics/mAP50(B)"),
        "mAP50-95": raw.get("metrics/mAP50-95(B)"),
    }
    out = {k: round(float(v), 4) for k, v in pretty.items() if v is not None}
    out["raw"] = {k: float(v) for k, v in raw.items() if isinstance(v, (int, float))}
    return out


DEFAULT_IMGSZ = {"stack_block": 1280, "single": 640, "six": 640}


def default_imgsz(mode: str | None) -> int:
    return DEFAULT_IMGSZ.get(mode or "six", 640)


def write_sidecar(path: Path, *, args: dict, counts: dict, metrics: dict, best: Path | None, run_dir: Path | None,
                  names: list[str] | None = None, imgsz: int | None = None):
    names = list(names or CLASS_NAMES)
    mode = mode_of_names(names) or "six"
    info = {
        "created": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "class_mode": mode,
        "model_mode": MODEL_MODE[mode],
        "classes": names,
        # the backend predicts at this size (env PALLET_IMGSZ overrides)
        "imgsz": int(imgsz if imgsz is not None else args.get("imgsz") or default_imgsz(mode)),
        "dataset": counts,
        "args": args,
        "val_metrics": metrics,
        "source_checkpoint": str(best) if best else None,
        "run_dir": str(run_dir) if run_dir else None,
        "python": platform.python_version(),
    }
    try:
        import ultralytics

        info["ultralytics"] = ultralytics.__version__
    except Exception:  # pragma: no cover - only absent in dry runs
        pass
    path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ML_DIR / "data.yaml")
    ap.add_argument("--model", default="yolo11n.pt", help="pretrained weights or model yaml (default yolo11n.pt)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=None,
                    help="training (and inference) image size; default 1280 for stack_block, else 640")
    ap.add_argument("--batch", type=int, default=16, help="batch size (-1 = auto)")
    ap.add_argument("--device", default=None, help="'cpu', '0', '0,1', 'mps'; default: auto")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--patience", type=int, default=30, help="early-stopping patience in epochs")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--project", type=Path, default=ML_DIR / "runs", help="folder for training runs")
    ap.add_argument("--name", default=None, help="run name (default: timestamp)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="where to copy best weights")
    ap.add_argument("--no-copy", action="store_true", help="do not copy weights to --out")
    ap.add_argument("--dry-run", action="store_true", help="validate config and dataset, do not train")
    a = ap.parse_args(argv)

    name = a.name or dt.datetime.now().strftime("pallets-%Y%m%d-%H%M%S")
    project = a.project.resolve()
    data_yaml, root, names = resolve_data_yaml(a.data.resolve(), project / "_configs" / name)
    counts = dataset_counts(root, names)
    if not counts.get("train", {}).get("images"):
        raise SystemExit(f"ERROR: no training images under {root}/train/images. Run prepare_dataset.py first.")
    bad = {s: c["unknown_class_ids"] for s, c in counts.items() if c.get("unknown_class_ids")}
    if bad:
        raise SystemExit(f"ERROR: labels use class ids {bad} but the dataset has {len(names)} class(es) {names}. "
                         "Run prepare_dataset.py again (default: one class 'pallet').")
    mode = mode_of_names(names)
    kind = {"single": "count-only model", "six": "type x grade model", "stack_block": "stack + edge-block model"}[mode]
    print(f"Classes: {names} ({kind})")
    if a.imgsz is None:
        a.imgsz = default_imgsz(mode)
        print(f"Image size: {a.imgsz} (default for {mode}; --imgsz to change)")
    print(f"Dataset: {root}")
    for split, c in counts.items():
        print(f"  {split:5s} images={c['images']:4d} boxes={c['boxes']:5d}")

    train_args = {"data": str(data_yaml), "epochs": a.epochs, "imgsz": a.imgsz, "batch": a.batch,
                  "seed": a.seed, "deterministic": True, "patience": a.patience, "workers": a.workers,
                  "project": str(project), "name": name, "exist_ok": False, "plots": True}
    if a.device is not None:
        train_args["device"] = a.device
    record_args = {"model": a.model, **train_args}

    if a.dry_run:
        print("Dry run - would call YOLO(%r).train(**%s)" % (a.model, json.dumps(train_args)))
        return 0

    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit("ERROR: ultralytics is not installed. Run: pip install -r ml/requirements.txt")

    model_path = resolve_model(a.model)
    record_args["model_path"] = model_path
    model = YOLO(model_path)
    results = model.train(**train_args)
    trainer = getattr(model, "trainer", None)
    run_dir = Path(trainer.save_dir) if trainer is not None else project / name
    best = Path(trainer.best) if trainer is not None and getattr(trainer, "best", None) else run_dir / "weights" / "best.pt"
    metrics = extract_metrics(results, trainer)
    print(f"Run saved to {run_dir}")
    print(f"Validation metrics: { {k: v for k, v in metrics.items() if k != 'raw'} }")

    write_sidecar(run_dir / "pallet.json", args=record_args, counts=counts, metrics=metrics, best=best, run_dir=run_dir,
                  names=names, imgsz=a.imgsz)
    if not a.no_copy:
        if not best.exists():
            raise SystemExit(f"ERROR: best checkpoint not found at {best}")
        a.out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, a.out)
        shutil.copy2(run_dir / "pallet.json", a.out.with_suffix(".json"))
        print(f"Copied {best} -> {a.out} (+ {a.out.with_suffix('.json').name})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
