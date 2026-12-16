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

    def predict(self, image, conf, verbose):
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
    assert detector.detector_info() == {"detector": "yolo", "model_version": "pallet.pt:abc"}


def test_falls_back_to_mock_when_weights_missing():
    assert detector.detector_info() == {"detector": "mock", "model_version": "mock"}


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
