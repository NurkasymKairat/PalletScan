"""Offline pytest tests for ml/baseline/zero_shot.py with a mocked OpenAI client."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from baseline import zero_shot
from eval import eval_detection


class FakeCompletions:
    def __init__(self, responses_by_call: list[dict], model_version: str = "gpt-4.1-mini-2025-04-14"):
        self._responses = list(responses_by_call)
        self.model_version = model_version
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        idx = min(len(self.calls) - 1, len(self._responses) - 1)
        payload = self._responses[idx]
        msg = SimpleNamespace(content=json.dumps(payload), refusal=None)
        return SimpleNamespace(
            model=self.model_version,
            choices=[SimpleNamespace(message=msg)],
        )


class FakeOpenAIClient:
    def __init__(self, responses_by_call: list[dict], model_version: str = "gpt-4.1-mini-2025-04-14"):
        self.completions = FakeCompletions(responses_by_call, model_version=model_version)
        self.chat = SimpleNamespace(completions=self.completions)


def _make_test_dir(tmp_path: Path, count: int = 3) -> Path:
    test_dir = tmp_path / "test"
    img_dir = test_dir / "images"
    lab_dir = test_dir / "labels"
    img_dir.mkdir(parents=True)
    lab_dir.mkdir(parents=True)
    for i in range(1, count + 1):
        name = f"stack0{i}_01.jpg"
        Image.new("RGB", (400, 200), color=(i * 40, 100, 150)).save(img_dir / name)
        (lab_dir / f"stack0{i}_01.txt").write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
    return test_dir


def test_parse_detections_converts_normalized_boxes_and_filters_invalid():
    raw = [
        {"x1": 0.1, "y1": 0.2, "x2": 0.6, "y2": 0.7, "type": "euro", "grade": "grade_1", "confidence": 0.92},
        # Swapped coordinates and out-of-bounds values are clamped and normalized
        {"x1": 1.2, "y1": 0.8, "x2": 0.5, "y2": 0.4, "type": "standard", "grade": "needs_repair", "confidence": 1.5},
        # Degenerate zero-width box -> skipped
        {"x1": 0.3, "y1": 0.2, "x2": 0.3, "y2": 0.8, "type": "euro", "grade": "grade_2", "confidence": 0.5},
        # Invalid class -> skipped
        {"x1": 0.1, "y1": 0.1, "x2": 0.5, "y2": 0.5, "type": "plastic", "grade": "grade_1", "confidence": 0.9},
    ]

    dets = zero_shot.parse_detections(raw, width=1000, height=500)
    assert len(dets) == 2
    assert dets[0] == {
        "id": 1,
        "box": {"x1": 100.0, "y1": 100.0, "x2": 600.0, "y2": 350.0},
        "type": "euro",
        "grade": "grade_1",
        "confidence": 0.92,
    }
    assert dets[1] == {
        "id": 2,
        "box": {"x1": 500.0, "y1": 200.0, "x2": 1000.0, "y2": 400.0},
        "type": "standard",
        "grade": "needs_repair",
        "confidence": 1.0,
    }


def test_resolve_model_name_prefers_cli_then_env(monkeypatch):
    monkeypatch.delenv("OPENAI_VISION_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    assert zero_shot.resolve_model_name() == zero_shot.DEFAULT_MODEL

    monkeypatch.setenv("OPENAI_MODEL", "gpt-4o-mini")
    assert zero_shot.resolve_model_name() == "gpt-4o-mini"

    monkeypatch.setenv("OPENAI_VISION_MODEL", "gpt-4.1")
    assert zero_shot.resolve_model_name() == "gpt-4.1"
    assert zero_shot.resolve_model_name("custom-model") == "custom-model"


def test_run_baseline_writes_eval_compatible_json_and_caches_on_disk(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_VISION_MODEL", "gpt-4.1-mini")
    test_dir = _make_test_dir(tmp_path, count=2)
    cache_dir = tmp_path / "cache"
    out_path = tmp_path / "preds.json"

    fake_client = FakeOpenAIClient(
        [
            {
                "pallets": [
                    {
                        "x1": 0.25,
                        "y1": 0.25,
                        "x2": 0.75,
                        "y2": 0.75,
                        "type": "euro",
                        "grade": "grade_1",
                        "confidence": 0.88,
                    }
                ]
            }
        ],
        model_version="gpt-4.1-mini-2025-04-14",
    )

    payload = zero_shot.run_baseline(
        test_dir=test_dir,
        out_path=out_path,
        cache_dir=cache_dir,
        client=fake_client,
        log=None,
    )

    assert len(fake_client.completions.calls) == 2
    call = fake_client.completions.calls[0]
    assert call["response_format"]["type"] == "json_schema"
    assert call["response_format"]["json_schema"]["strict"] is True

    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["model"] == "gpt-4.1-mini"
    assert saved["model_version"] == "gpt-4.1-mini-2025-04-14"
    assert list(saved["images"].keys()) == ["stack01_01.jpg", "stack02_01.jpg"]
    assert payload == saved

    # Verify compatibility with ml/eval/eval_detection.py
    loaded = eval_detection.load_predictions_file(out_path)
    predict, cov = eval_detection.predictor_from_file(loaded, ["stack01_01.jpg", "stack02_01.jpg"])
    metrics = eval_detection.run(test_dir, predict, iou_thr=0.5)
    assert cov["missing"] == []
    assert metrics["boxes"]["matched"] == 2
    assert metrics["classification"]["joint_accuracy"] == 1.0

    # Second run hits disk cache even with no OPENAI_API_KEY and no API calls
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    second_client = FakeOpenAIClient([{"pallets": []}])
    zero_shot.run_baseline(
        test_dir=test_dir,
        out_path=out_path,
        cache_dir=cache_dir,
        client=second_client,
        log=None,
    )
    assert len(second_client.completions.calls) == 0


def test_run_baseline_limit_and_no_cache(tmp_path):
    test_dir = _make_test_dir(tmp_path, count=4)
    cache_dir = tmp_path / "cache"
    out_path = tmp_path / "limited.json"

    fake_client = FakeOpenAIClient([{"pallets": []}], model_version="gpt-4o-2024-08-06")
    payload = zero_shot.run_baseline(
        test_dir=test_dir,
        out_path=out_path,
        model="gpt-4o",
        limit=2,
        cache_dir=cache_dir,
        client=fake_client,
        log=None,
    )
    assert len(fake_client.completions.calls) == 2
    assert list(payload["images"].keys()) == ["stack01_01.jpg", "stack02_01.jpg"]

    # --no-cache forces fresh API calls
    zero_shot.run_baseline(
        test_dir=test_dir,
        out_path=out_path,
        model="gpt-4o",
        limit=2,
        cache_dir=cache_dir,
        use_cache=False,
        client=fake_client,
        log=None,
    )
    assert len(fake_client.completions.calls) == 4


def test_missing_api_key_fails_cleanly_on_cache_miss(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    test_dir = _make_test_dir(tmp_path, count=1)
    with pytest.raises(SystemExit, match="OPENAI_API_KEY"):
        zero_shot.run_baseline(
            test_dir=test_dir,
            out_path=tmp_path / "out.json",
            cache_dir=tmp_path / "empty_cache",
            log=None,
        )
