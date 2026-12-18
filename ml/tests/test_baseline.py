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


class FakeUsage(SimpleNamespace):
    pass


class RecordingClient:
    """Fake client that answers per image and records the uploaded image size."""

    def __init__(self, answer, fail_on_call: int | None = None):
        self.answer = answer
        self.fail_on_call = fail_on_call
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail_on_call is not None and len(self.calls) == self.fail_on_call:
            raise RuntimeError("simulated API error")
        msg = SimpleNamespace(content=json.dumps(self.answer), refusal=None)
        return SimpleNamespace(
            model="gpt-test-2026",
            choices=[SimpleNamespace(message=msg)],
            usage=FakeUsage(prompt_tokens=1000, completion_tokens=50, total_tokens=1050),
        )


def _uploaded_size(call: dict) -> tuple[int, int]:
    import base64
    import io

    url = call["messages"][1]["content"][1]["image_url"]["url"]
    raw = base64.b64decode(url.split(",", 1)[1])
    with Image.open(io.BytesIO(raw)) as im:
        return im.size


def test_downscales_upload_and_maps_boxes_to_exif_oriented_original(tmp_path):
    test_dir = tmp_path / "test"
    (test_dir / "images").mkdir(parents=True)
    (test_dir / "labels").mkdir()
    # Stored 4000x1000 with EXIF orientation 6 -> displayed (and labelled) as 1000x4000.
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("RGB", (4000, 1000), (10, 20, 30)).save(test_dir / "images" / "rot_01.jpg", exif=exif.tobytes())
    (test_dir / "labels" / "rot_01.txt").write_text("3 0.5 0.25 0.5 0.1\n", encoding="utf-8")

    client = RecordingClient({"pallets": [
        {"x1": 0.25, "y1": 0.2, "x2": 0.75, "y2": 0.3, "type": "standard", "grade": "grade_1", "confidence": 0.7}]})
    payload = zero_shot.run_baseline(test_dir, tmp_path / "out.json", cache_dir=tmp_path / "c",
                                     client=client, log=None, max_side=1024)

    assert _uploaded_size(client.calls[0]) == (256, 1024)  # oriented and downscaled
    assert "256x1024" in client.calls[0]["messages"][1]["content"][0]["text"]
    det = payload["images"]["rot_01.jpg"][0]
    assert det["box"] == {"x1": 250.0, "y1": 800.0, "x2": 750.0, "y2": 1200.0}  # original pixels

    predict, _ = eval_detection.predictor_from_file(
        eval_detection.load_predictions_file(tmp_path / "out.json"), ["rot_01.jpg"])
    metrics = eval_detection.run(test_dir, predict)
    assert metrics["boxes"]["matched"] == 1
    assert metrics["classification"]["joint_accuracy"] == 1.0


def test_per_image_failure_is_skipped_and_resume_uses_cache(tmp_path):
    test_dir = _make_test_dir(tmp_path, count=3)
    answer = {"pallets": [{"x1": 0.25, "y1": 0.25, "x2": 0.75, "y2": 0.75,
                           "type": "euro", "grade": "grade_1", "confidence": 0.9}]}
    client = RecordingClient(answer, fail_on_call=2)
    out = tmp_path / "out.json"
    payload = zero_shot.run_baseline(test_dir, out, cache_dir=tmp_path / "c", client=client, log=None)
    assert list(payload["failed"]) == ["stack02_01.jpg"]
    assert sorted(payload["images"]) == ["stack01_01.jpg", "stack03_01.jpg"]
    assert payload["usage_this_run"]["prompt_tokens"] == 2000
    assert payload["model_version"] == "gpt-test-2026"

    # Resume: only the failed photo is requested again.
    retry = RecordingClient(answer)
    payload = zero_shot.run_baseline(test_dir, out, cache_dir=tmp_path / "c", client=retry, log=None)
    assert len(retry.calls) == 1
    assert payload["failed"] == {}
    assert len(payload["images"]) == 3


def test_cache_key_depends_on_model_prompt_and_image(monkeypatch):
    base = zero_shot.make_cache_key("a" * 64, "m1")
    assert zero_shot.make_cache_key("b" * 64, "m1") != base
    assert zero_shot.make_cache_key("a" * 64, "m2") != base
    assert zero_shot.make_cache_key("a" * 64, "m1", max_side=1024) != base
    monkeypatch.setattr(zero_shot, "SYSTEM_PROMPT", zero_shot.SYSTEM_PROMPT + " changed")
    assert zero_shot.make_cache_key("a" * 64, "m1") != base


def test_estimate_cost():
    usage = {"prompt_tokens": 2_000_000, "completion_tokens": 500_000, "total_tokens": 0}
    assert zero_shot.estimate_cost(usage, 0.4, 1.6) == pytest.approx(1.6)
    assert zero_shot.estimate_cost(usage, None, 1.6) is None


def test_request_is_accepted_by_the_real_openai_sdk(tmp_path):
    """Sends the baseline's request through the real SDK over a mocked HTTP transport."""
    openai = pytest.importorskip("openai")
    try:  # newer SDK releases ship on httpx2, older ones on httpx
        import httpx2 as httpx
    except ImportError:
        httpx = pytest.importorskip("httpx")
    seen: list[dict] = []

    def handler(request):
        seen.append({"path": request.url.path, "body": json.loads(request.content)})
        content = json.dumps({"pallets": [{"x1": 0.1, "y1": 0.1, "x2": 0.5, "y2": 0.5,
                                           "type": "euro", "grade": "grade_2", "confidence": 0.5}]})
        return httpx.Response(200, json={
            "id": "x", "object": "chat.completion", "created": 0, "model": "gpt-4.1-mini-2025-04-14",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": content, "refusal": None}}],
            "usage": {"prompt_tokens": 812, "completion_tokens": 40, "total_tokens": 852},
        })

    client = openai.OpenAI(api_key="sk-test", base_url="http://test.invalid/v1",
                           http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    test_dir = _make_test_dir(tmp_path, count=1)
    payload = zero_shot.run_baseline(test_dir, tmp_path / "o.json", model="gpt-4.1-mini",
                                     cache_dir=tmp_path / "c", client=client, log=None)

    body = seen[0]["body"]
    assert seen[0]["path"].endswith("/chat/completions")
    assert body["model"] == "gpt-4.1-mini"
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["strict"] is True
    image_part = body["messages"][1]["content"][1]
    assert image_part["type"] == "image_url"
    assert image_part["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert payload["model_version"] == "gpt-4.1-mini-2025-04-14"
    assert payload["usage_this_run"]["prompt_tokens"] == 812
    assert payload["images"]["stack01_01.jpg"][0]["box"] == {"x1": 40.0, "y1": 20.0, "x2": 200.0, "y2": 100.0}
