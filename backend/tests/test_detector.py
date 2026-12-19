from types import SimpleNamespace

import pytest
from PIL import Image

from app import config, detector


class FakeTensor:
    """Mimics a torch tensor's .cpu().tolist() chain."""

    def __init__(self, data):
        self.data = data

    def cpu(self):
        return self

    def tolist(self):
        return self.data


def fake_result(xyxy, conf, cls, names=None):
    boxes = SimpleNamespace(xyxy=FakeTensor(xyxy), conf=FakeTensor(conf), cls=FakeTensor(cls))
    return SimpleNamespace(boxes=boxes, names=names if names is not None else dict(enumerate(config.CLASS_NAMES)))


class FakeYOLO:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def predict(self, image, conf, verbose, **kwargs):
        self.calls.append((image.size, conf))
        return [self.result]


def test_parse_yolo_result_maps_classes_and_clips():
    r = fake_result(
        xyxy=[[100, 300, 500, 360], [100, 240, 500, 300], [-5, 10, 700, 50], [10, 10, 20, 20]],
        conf=[0.91, 0.8, 0.6, 0.2],
        cls=[0, 5, 3, 1],
    )
    out = detector.parse_yolo_result(r, width=640, height=480, conf=0.35)
    assert len(out) == 3  # low-confidence box dropped
    assert [d.id for d in out] == [1, 2, 3]
    # clipped to the image
    clipped = [d for d in out if d.type == "standard" and d.grade == "grade_1"][0]
    assert clipped.box.x1 == 0 and clipped.box.x2 == 640
    kinds = {(d.type, d.grade) for d in out}
    assert kinds == {("euro", "grade_1"), ("standard", "needs_repair"), ("standard", "grade_1")}


def test_parse_yolo_result_maps_by_name_when_order_differs():
    names = {0: "standard_grade_2", 1: "euro_needs_repair"}
    r = fake_result([[0, 0, 10, 10], [0, 20, 10, 30]], [0.9, 0.9], [0, 1], names=names)
    out = detector.parse_yolo_result(r, 100, 100)
    assert [(d.type, d.grade) for d in out] == [("standard", "grade_2"), ("euro", "needs_repair")]


def test_parse_empty_result():
    assert detector.parse_yolo_result(SimpleNamespace(boxes=None), 10, 10) == []


def test_detect_with_injected_yolo_model(monkeypatch):
    monkeypatch.setenv("PALLET_CONF", "0.5")
    model = FakeYOLO(fake_result([[0, 0, 50, 20]], [0.7], [2]))
    detector.set_model(model, version="pallet.pt:abc")
    out = detector.detect(Image.new("RGB", (64, 48)))
    assert model.calls == [((64, 48), 0.5)]
    assert len(out) == 1 and out[0].type == "euro" and out[0].grade == "needs_repair"
    assert detector.detector_info() == {"detector": "yolo", "model_version": "pallet.pt:abc",
                                        "model_mode": "classified", "class_names": None}


def test_falls_back_to_mock_when_weights_missing():
    assert detector.detector_info() == {"detector": "mock", "model_version": "mock",
                                        "model_mode": "classified", "class_names": None}


def test_falls_back_to_mock_when_ultralytics_missing(monkeypatch, tmp_path):
    weights = tmp_path / "pallet.pt"
    weights.write_bytes(b"not really weights")
    monkeypatch.setenv("PALLET_MODEL_PATH", str(weights))

    def no_ultralytics(path):
        raise ImportError("No module named 'ultralytics'")

    monkeypatch.setattr(detector, "_load_yolo", no_ultralytics)
    detector.reset_detector()
    assert detector.detector_info()["detector"] == "mock"


def test_loads_yolo_when_weights_present(monkeypatch, tmp_path):
    weights = tmp_path / "pallet.pt"
    weights.write_bytes(b"weights")
    monkeypatch.setenv("PALLET_MODEL_PATH", str(weights))
    monkeypatch.setattr(detector, "_load_yolo", lambda p: FakeYOLO(fake_result([], [], [])))
    detector.reset_detector()
    info = detector.detector_info()
    assert info["detector"] == "yolo"
    assert info["model_version"].startswith("pallet.pt:")


@pytest.mark.parametrize("size", [(640, 480), (1280, 960), (480, 800)])
def test_mock_is_deterministic_and_in_bounds(size):
    img = Image.new("RGB", size, (120, 90, 40))
    a = detector.detect(img)
    b = detector.detect(img.copy())
    assert a == b
    assert 4 <= len(a) <= 36
    for d in a:
        assert 0 <= d.box.x1 < d.box.x2 <= size[0]
        assert 0 <= d.box.y1 < d.box.y2 <= size[1]
        assert 0 <= d.confidence <= 1


# --------------------------------------------------------------------------- #
# Wrong / broken weights
# --------------------------------------------------------------------------- #
class NamedFakeYOLO(FakeYOLO):
    def __init__(self, result, names, task="detect"):
        super().__init__(result)
        self.names = names
        self.task = task


def _use_fake_weights(monkeypatch, tmp_path, loader):
    weights = tmp_path / "pallet.pt"
    weights.write_bytes(b"weights")
    monkeypatch.setenv("PALLET_MODEL_PATH", str(weights))
    monkeypatch.setattr(detector, "_load_yolo", loader)
    detector.reset_detector()


def test_stock_coco_weights_are_rejected(monkeypatch, tmp_path, caplog):
    coco = {0: "person", 1: "bicycle", 2: "car"}
    _use_fake_weights(monkeypatch, tmp_path, lambda p: NamedFakeYOLO(fake_result([], [], []), coco))
    assert detector.detector_info()["detector"] == "mock"
    assert "none of which is a PalletScan class" in caplog.text


def test_non_detect_weights_are_rejected(monkeypatch, tmp_path, caplog):
    names = dict(enumerate(config.CLASS_NAMES))
    _use_fake_weights(monkeypatch, tmp_path, lambda p: NamedFakeYOLO(fake_result([], [], []), names, task="classify"))
    assert detector.detector_info()["detector"] == "mock"
    assert "'classify'" in caplog.text


def test_corrupt_weights_fall_back_to_mock_once(monkeypatch, tmp_path, caplog):
    calls = []

    def broken(path):
        calls.append(path)
        raise RuntimeError("PytorchStreamReader failed reading zip archive")

    _use_fake_weights(monkeypatch, tmp_path, broken)
    for _ in range(3):
        out = detector.detect(Image.new("RGB", (320, 240)))
        assert out  # mock detections, no exception
    assert detector.detector_info() == {"detector": "mock", "model_version": "mock",
                                        "model_mode": "classified", "class_names": None}
    assert len(calls) == 1  # not retried (and not logged) on every request
    assert caplog.text.count("Cannot use YOLO weights") == 1


def test_unknown_class_names_are_dropped_not_guessed():
    # A foreign multi-class model: never guess by index (a 1-class model is count-only,
    # see test_count_only.py).
    r = fake_result([[0, 0, 10, 10], [0, 20, 10, 30]], [0.9, 0.9], [0, 1], names={0: "person", 1: "car"})
    assert detector.parse_yolo_result(r, 100, 100) == []


def test_predict_is_serialised_across_threads():
    import threading
    import time

    active, peak = [0], [0]

    class SlowYOLO(FakeYOLO):
        def predict(self, image, conf, verbose, **kwargs):
            active[0] += 1
            peak[0] = max(peak[0], active[0])
            time.sleep(0.02)
            active[0] -= 1
            return [self.result]

    detector.set_model(SlowYOLO(fake_result([[0, 0, 10, 10]], [0.9], [0])))
    threads = [threading.Thread(target=detector.detect, args=(Image.new("RGB", (32, 32)),)) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert peak[0] == 1


# --------------------------------------------------------------------------- #
# Real Ultralytics (skipped when the `ml` extra is not installed)
# --------------------------------------------------------------------------- #
def test_real_ultralytics_corrupt_file_falls_back(monkeypatch, tmp_path):
    pytest.importorskip("ultralytics")
    weights = tmp_path / "pallet.pt"
    weights.write_bytes(b"\x80\x02 this is not a torch checkpoint" * 100)
    monkeypatch.setenv("PALLET_MODEL_PATH", str(weights))
    detector.reset_detector()
    assert detector.detector_info()["detector"] == "mock"
    assert detector.detect(Image.new("RGB", (64, 48)))


def test_real_ultralytics_truncated_checkpoint_falls_back(monkeypatch, tmp_path):
    """A half-downloaded best.pt (valid zip header, cut off) must not crash requests."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    full = tmp_path / "full.pt"
    torch.save({"model": None, "x": torch.zeros(10000)}, full)
    weights = tmp_path / "pallet.pt"
    weights.write_bytes(full.read_bytes()[:5000])
    monkeypatch.setenv("PALLET_MODEL_PATH", str(weights))
    detector.reset_detector()
    assert detector.detector_info()["detector"] == "mock"
