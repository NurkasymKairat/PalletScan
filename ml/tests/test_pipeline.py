"""Zip input, model resolution, mock-detector guard and (when ultralytics is installed)
a real train -> backend inference round trip on a tiny synthetic dataset."""
import json
import shutil
import sys
import types
import zipfile
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

import prepare_dataset as pdset
import train
from eval import common
from tests.test_prepare_dataset import _make_export


# --------------------------------------------------------------------------- #
# prepare_dataset: zip input and a top-level folder inside the zip
# --------------------------------------------------------------------------- #
def _zip_dir(src: Path, zpath: Path, prefix: str = "") -> Path:
    with zipfile.ZipFile(zpath, "w") as z:
        for f in sorted(src.rglob("*")):
            if f.is_file():
                z.write(f, prefix + f.relative_to(src).as_posix())
    return zpath


def test_prepare_accepts_zip(tmp_path):
    src = _make_export(tmp_path / "rf", n_stacks=6)
    z = _zip_dir(src, tmp_path / "export.zip")
    from_zip = pdset.prepare(z, tmp_path / "out_zip", seed=3, log=lambda *_: None)
    from_dir = pdset.prepare(src, tmp_path / "out_dir", seed=3, log=lambda *_: None)
    assert from_zip["groups"] == from_dir["groups"]
    assert from_zip["src"] == str(z.resolve())
    assert json.loads((tmp_path / "out_zip" / "splits.json").read_text())["src"] == str(z.resolve())
    assert sum(from_zip["images"].values()) == 18


def test_prepare_zip_with_top_folder_still_remaps_classes(tmp_path):
    names = list(reversed(pdset.CLASS_NAMES))
    src = _make_export(tmp_path / "rf", n_stacks=3, names=names)
    z = _zip_dir(src, tmp_path / "export.zip", prefix="My Pallets.v2i.yolov11/")
    pdset.prepare(z, tmp_path / "out", classes="six", log=lambda *_: None)
    label = next((tmp_path / "out").rglob("labels/stack00_01*.txt")).read_text().split()
    assert label[0] == "5"  # export id 0 == standard_needs_repair


def test_prepare_zip_rejects_link(tmp_path):
    src = _make_export(tmp_path / "rf", n_stacks=3)
    with pytest.raises(SystemExit, match="--link"):
        pdset.prepare(_zip_dir(src, tmp_path / "e.zip"), tmp_path / "out", link=True, log=lambda *_: None)


# --------------------------------------------------------------------------- #
# train.resolve_model
# --------------------------------------------------------------------------- #
def test_resolve_model_local_file_and_yaml(tmp_path, monkeypatch):
    w = tmp_path / "custom.pt"
    w.write_bytes(b"x")
    monkeypatch.chdir(tmp_path)
    assert train.resolve_model("custom.pt") == str(w.resolve())
    assert train.resolve_model("yolo11n.yaml") == "yolo11n.yaml"
    with pytest.raises(SystemExit, match="not found"):
        train.resolve_model("some/dir/missing.pt")


def test_resolve_model_downloads_official_weights_outside_cwd(tmp_path, monkeypatch):
    """A bare 'yolo11n.pt' must not be downloaded into the current directory (= repo root)."""
    cfg = tmp_path / "cfg"
    seen = []

    def fake_download(target):
        seen.append(Path(target))
        Path(target).write_bytes(b"w")
        return str(target)

    utils = types.ModuleType("ultralytics.utils")
    utils.USER_CONFIG_DIR = cfg
    downloads = types.ModuleType("ultralytics.utils.downloads")
    downloads.attempt_download_asset = fake_download
    monkeypatch.setitem(sys.modules, "ultralytics", types.ModuleType("ultralytics"))
    monkeypatch.setitem(sys.modules, "ultralytics.utils", utils)
    monkeypatch.setitem(sys.modules, "ultralytics.utils.downloads", downloads)
    workdir = tmp_path / "repo"
    workdir.mkdir()
    monkeypatch.chdir(workdir)

    path = Path(train.resolve_model("yolo11n.pt"))
    assert path.parent == (cfg / "pretrained").resolve()
    assert seen == [cfg / "pretrained" / "yolo11n.pt"]
    assert not any(workdir.iterdir())

    def offline(target):
        raise ConnectionError("blocked")

    downloads.attempt_download_asset = offline
    with pytest.raises(SystemExit, match="yolo11s.yaml"):
        train.resolve_model("yolo11s.pt")


# --------------------------------------------------------------------------- #
# Eval refuses to score the mock detector
# --------------------------------------------------------------------------- #
def test_backend_detect_refuses_mock(monkeypatch, tmp_path):
    fake_det = types.SimpleNamespace(detector_info=lambda: {"detector": "mock", "model_version": "mock"},
                                     detect=lambda img: [])
    fake_cfg = types.SimpleNamespace(model_path=lambda: tmp_path / "pallet.pt")
    monkeypatch.setattr(common, "_backend_import",
                        lambda name: {"app.detector": fake_det, "app.config": fake_cfg}[name])
    with pytest.raises(SystemExit, match="MOCK"):
        common.backend_detect()
    assert common.backend_detect(allow_mock=True) is fake_det.detect


# --------------------------------------------------------------------------- #
# Real Ultralytics round trip (skipped without the full toolchain)
# --------------------------------------------------------------------------- #
COLORS = [(230, 210, 150), (160, 135, 90), (90, 70, 60), (210, 110, 50), (140, 75, 40), (70, 40, 30)]


def _synthetic_export(root: Path, n_stacks=6, photos=2):
    for s in range(n_stacks):
        sub = root / ("train" if s < 4 else "valid")
        (sub / "images").mkdir(parents=True, exist_ok=True)
        (sub / "labels").mkdir(parents=True, exist_ok=True)
        for p in range(photos):
            im = Image.new("RGB", (160, 120), (150, 150, 150))
            d = ImageDraw.Draw(im)
            lines = []
            for k in range(4):
                c = (s + k) % 6
                y1, y2 = 100 - (k + 1) * 20, 100 - k * 20 - 2
                d.rectangle([20 + p * 5, y1, 130 + p * 5, y2], fill=COLORS[c])
                lines.append(f"{c} {(75 + p * 5) / 160:.5f} {(y1 + y2) / 2 / 120:.5f} {110 / 160:.5f} {(y2 - y1) / 120:.5f}")
            im.save(sub / "images" / f"stack{s:02d}_{p + 1:02d}.jpg")
            (sub / "labels" / f"stack{s:02d}_{p + 1:02d}.txt").write_text("\n".join(lines) + "\n")
    return root


def _synthetic_stack_block_export(root: Path, n_stacks=6, photos=2):
    """One stack per photo with zigzag edge blocks; classes named like a Roboflow export: kubik, stopka."""
    (root).mkdir(parents=True, exist_ok=True)
    (root / "data.yaml").write_text(json.dumps({"nc": 2, "names": ["кубик", "стопка"]}))
    for s in range(n_stacks):
        sub = root / ("train" if s < 4 else "valid")
        (sub / "images").mkdir(parents=True, exist_ok=True)
        (sub / "labels").mkdir(parents=True, exist_ok=True)
        for p in range(photos):
            im = Image.new("RGB", (160, 120), (150, 150, 150))
            d = ImageDraw.Draw(im)
            x1, x2, top, bottom = 30 + p * 5, 120 + p * 5, 20, 110
            d.rectangle([x1, top, x2, bottom], fill=COLORS[s % 6])
            lines = [f"1 {(x1 + x2) / 2 / 160:.5f} {(top + bottom) / 2 / 120:.5f} {(x2 - x1) / 160:.5f} {(bottom - top) / 120:.5f}"]
            n, ph = 6, (bottom - top) / 6
            for k in range(n):
                bx = x1 + (3 if k % 2 else 0)
                y2 = bottom - k * ph
                d.rectangle([bx, y2 - ph + 1, bx + 8, y2], fill=(40, 30, 20))
                lines.append(f"0 {(bx + 4) / 160:.5f} {(y2 - ph / 2) / 120:.5f} {8 / 160:.5f} {(ph - 1) / 120:.5f}")
            im.save(sub / "images" / f"stack{s:02d}_{p + 1:02d}.jpg")
            (sub / "labels" / f"stack{s:02d}_{p + 1:02d}.txt").write_text("\n".join(lines) + "\n")
    return root


@pytest.mark.parametrize("classes", ["single", "six", "stack_block"])
def test_real_train_and_backend_inference(tmp_path, monkeypatch, classes):
    pytest.importorskip("ultralytics")
    pytest.importorskip("pydantic")
    if classes == "stack_block":
        src = _synthetic_stack_block_export(tmp_path / "rf")
    else:
        src = _synthetic_export(tmp_path / "rf")
    ds = tmp_path / "ds"
    pdset.prepare(src, ds, val=0.2, test=0.2, seed=0, classes="auto" if classes == "stack_block" else classes,
                  log=lambda *_: None)
    out = tmp_path / "models" / "pallet.pt"
    monkeypatch.chdir(tmp_path)
    # yaml = from scratch: no network needed
    rc = train.main(["--data", str(ds / "data.yaml"), "--model", "yolo11n.yaml", "--epochs", "1", "--imgsz", "64",
                     "--batch", "4", "--device", "cpu", "--workers", "0", "--project", str(tmp_path / "runs"),
                     "--name", "t", "--out", str(out)])
    assert rc == 0 and out.is_file()
    side = json.loads(out.with_suffix(".json").read_text())
    expected = {"single": ["pallet"], "six": pdset.CLASS_NAMES, "stack_block": ["stack", "block"]}[classes]
    assert side["classes"] == expected and "mAP50" in side["val_metrics"] and side["imgsz"] == 64
    assert side["model_mode"] == {"single": "count_only", "six": "classified", "stack_block": "stack_block"}[classes]
    assert not list(tmp_path.glob("*.pt"))  # nothing dropped into the working directory

    backend = Path(__file__).resolve().parents[2] / "backend"
    monkeypatch.syspath_prepend(str(backend))
    from app import config, detector

    monkeypatch.setenv("PALLET_MODEL_PATH", str(out))
    monkeypatch.setenv("PALLET_CONF", "0.0")
    detector.reset_detector()
    try:
        info = detector.detector_info()
        assert info["detector"] == "yolo" and info["class_names"] == expected
        assert info["model_mode"] == side["model_mode"]
        img = Image.open(next((ds / "train" / "images").iterdir())).convert("RGB")
        raw = detector.detect_raw(img)  # 1 epoch from scratch: only the contract is checked, not quality
        dets = raw.detections
        assert (raw.stacks is not None) == (classes == "stack_block")
        assert detector.inference_imgsz() == 64  # from the sidecar
        for d in dets:
            assert 0 <= d.box.x1 < d.box.x2 <= img.width and 0 <= d.box.y1 < d.box.y2 <= img.height
            if classes in ("single", "stack_block"):
                assert (d.type, d.grade) == ("unknown", "unknown")
            else:
                assert f"{d.type}_{d.grade}" in config.CLASS_NAMES
    finally:
        detector.reset_detector()
    shutil.rmtree(tmp_path / "runs", ignore_errors=True)
