"""Offline fixtures only. No photos, SDK calls or API credentials."""
import csv
import json

import pytest

from baseline.group_report import grouped_rows, main


def test_saved_predictions_and_coverage(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    predictions = tmp_path / "predictions.json"
    predictions.write_text(json.dumps({
        "model_version": "fixture",
        "images": {"a.jpg": [], "b.jpg": [{}] * 4, "c.jpg": [{}] * 3,
                   "d.jpg": [{}] * 5, "extra.jpg": []},
        "failed": {"missing.jpg": "timeout"},
    }))
    labels = tmp_path / "labels.csv"
    labels.write_text("photo,count,stacks,orientation,scene\n"
                      "a.jpg,2,1,face,yard\n"
                      "b.jpg,3,2,side,truck\n"
                      "c.jpg,3,3,side,yard\n"
                      "d.jpg,4,4,face,truck\n"
                      "missing.jpg,25,1,face,truck\n")
    main(["--predictions", str(predictions), "--labels", str(labels), "--out-dir", str(tmp_path)])
    with (tmp_path / "baseline_groups.csv").open(encoding="utf-8") as stream:
        rows = {(r["dimension"], r["group"]): r for r in csv.DictReader(stream)}
    assert rows["overall", "all"]["photos"] == "4"
    assert rows["overall", "all"]["mae"] == "1.00"
    assert rows["overall", "all"]["bias"] == "0.00"
    assert rows["stacks", "1"]["bias"] == "-2.00"
    assert rows["stacks", "2-3"]["exact_pct"] == "50.00"
    assert rows["stacks", "4+"]["photos"] == "1"
    assert rows["orientation", "side"]["mae"] == "0.50"
    assert rows["orientation", "face"]["mae"] == "1.50"
    assert rows["orientation", "mixed"]["mae"] == ""
    assert rows["scene", "truck"]["within_1_pct"] == "100.00"
    assert rows["scene", "yard"]["bias"] == "-1.00"
    md = (tmp_path / "baseline_groups.md").read_text(encoding="utf-8")
    assert "| stacks | 2-3 | 2 | 0.50 |" in md
    assert "Failed requests: 1" in md
    assert "Labels without a response: 1" in md
    assert "Responses without labels: 1" in md


def test_synthetic_mixed_view_counts_one_photo(tmp_path):
    predictions = tmp_path / "results.json"
    predictions.write_text(json.dumps({"images": {"lot.jpg": [{}] * 3}}))
    (tmp_path / "lot.json").write_text(json.dumps({
        "kind": "row", "total_front_row": 5,
        "stacks": [{"orientation": "face"}, {"orientation": "side"},
                   {"keep": False}, {"keep": False}],
    }))
    main(["--predictions", str(predictions), "--meta", str(tmp_path), "--out-dir", str(tmp_path)])
    md = (tmp_path / "baseline_groups.md").read_text(encoding="utf-8")
    assert "| orientation | mixed | 1 | 2.00 |" in md
    assert "| orientation | face | 0 | — |" in md
    assert "| stacks | 2-3 | 1 |" in md
    assert "| scene | yard | 1 |" in md


def test_no_key_or_responses(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        main(["--predictions", str(tmp_path / "absent.json"),
              "--meta", str(tmp_path), "--out-dir", str(tmp_path)])
    assert "OPENAI_API_KEY is not set" in capsys.readouterr().err
    assert not list(tmp_path.glob("baseline_groups.*"))


def test_invalid_data_is_not_scored():
    label = ("a.jpg", 1, 1, "face", "yard")
    with pytest.raises(ValueError, match="duplicate"):
        grouped_rows({"a.jpg": []}, [label, label])
    with pytest.raises(ValueError, match="no saved predictions"):
        grouped_rows({}, [label])
    with pytest.raises(ValueError, match="orientation"):
        grouped_rows({"a.jpg": []}, [("a.jpg", 1, 1, "unknown", "yard")])
