import json
from pathlib import Path

import pytest
from PIL import Image

import prepare_dataset as pdset


# --------------------------------------------------------------------------- #
# Label validation
# --------------------------------------------------------------------------- #
def test_valid_label():
    rep = pdset.parse_label_text("0 0.5 0.5 0.2 0.1\n5 0.1 0.9 0.1 0.1\n\n")
    assert rep.ok and len(rep.boxes) == 2 and rep.boxes[1][0] == 5


@pytest.mark.parametrize("line, fragment", [
    ("6 0.5 0.5 0.2 0.2", "class id"),
    ("-1 0.5 0.5 0.2 0.2", "class id"),
    ("1.5 0.5 0.5 0.2 0.2", "class id"),
    ("0 1.5 0.5 0.2 0.2", "normalized"),
    ("0 0.5 0.5 0.2", "expected 5"),
    ("0 0.1 0.1 0.2 0.1 0.3 0.3 0.1 0.3", "polygon"),
    ("0 a 0.5 0.2 0.2", "non-numeric"),
    ("0 0.5 0.5 0 0.2", "zero-size"),
    ("0 320 240 50 40", "normalized"),
])
def test_invalid_labels(line, fragment):
    rep = pdset.parse_label_text(line, "x.txt")
    assert not rep.ok
    assert fragment in rep.errors[0]


def test_box_outside_image_is_warning():
    rep = pdset.parse_label_text("0 0.95 0.5 0.3 0.2")
    assert rep.ok and rep.warnings


def test_missing_label_file(tmp_path):
    assert not pdset.validate_label_file(tmp_path / "nope.txt").ok


# --------------------------------------------------------------------------- #
# Grouping
# --------------------------------------------------------------------------- #
def test_clean_roboflow_stem():
    assert pdset.clean_stem("stack3_01_jpg.rf.9f8e7d6c5b4a") == "stack3_01"
    assert pdset.clean_stem("IMG-20240301_0005_JPEG.rf.abc") == "IMG-20240301_0005"
    assert pdset.clean_stem("plain_2") == "plain_2"


def test_group_regex_default():
    import re

    rx = re.compile(pdset.DEFAULT_GROUP_REGEX)
    assert pdset.group_of(Path("stack12_03_jpg.rf.abc.jpg"), rx, None) == ("stack12", True)
    assert pdset.group_of(Path("yard-a-2024_7.png"), rx, None) == ("yard-a-2024", True)
    assert pdset.group_of(Path("lonely.jpg"), rx, None) == ("lonely", False)


def test_group_csv(tmp_path):
    csv_path = tmp_path / "g.csv"
    csv_path.write_text("filename,group\nIMG_1.jpg,A\nIMG_2,A\nIMG_3.jpg,B\n")
    m = pdset.load_group_csv(csv_path)
    assert pdset.group_of(Path("IMG_1.jpg"), None, m) == ("A", True)
    assert pdset.group_of(Path("IMG_2_jpg.rf.123.jpg"), None, m) == ("A", True)
    assert pdset.group_of(Path("IMG_9.jpg"), None, m)[1] is False


# --------------------------------------------------------------------------- #
# Grouped split
# --------------------------------------------------------------------------- #
def _groups(n=40):
    return {f"g{i:02d}": 1 + (i % 4) for i in range(n)}


def test_grouped_split_partitions_groups_without_leakage():
    groups = _groups()
    split = pdset.grouped_split(groups, 0.15, 0.15, seed=42)
    sets = [set(split[s]) for s in pdset.SPLITS]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])
    assert set().union(*sets) == set(groups)
    total = sum(groups.values())
    for s, frac in (("val", 0.15), ("test", 0.15)):
        n = sum(groups[g] for g in split[s])
        assert abs(n / total - frac) < 0.06


def test_grouped_split_is_deterministic():
    g = _groups()
    assert pdset.grouped_split(g, 0.15, 0.15, 1) == pdset.grouped_split(g, 0.15, 0.15, 1)
    assert pdset.grouped_split(g, 0.15, 0.15, 1) != pdset.grouped_split(g, 0.15, 0.15, 2)


def test_grouped_split_keeps_train_nonempty():
    split = pdset.grouped_split({"a": 1, "b": 1}, 0.4, 0.4, 0)
    assert split["train"]


def test_grouped_split_rejects_bad_fractions():
    with pytest.raises(ValueError):
        pdset.grouped_split({"a": 1}, 0.6, 0.5, 0)


# --------------------------------------------------------------------------- #
# End to end on a tiny synthetic Roboflow-style export
# --------------------------------------------------------------------------- #
def _make_export(root: Path, n_stacks=12, photos=3, names=None):
    root.mkdir(parents=True)
    if names is not None:
        (root / "data.yaml").write_text(json.dumps({"names": names}))  # JSON is valid YAML
    for s in range(n_stacks):
        sub = ["train", "valid", "test"][s % 3]
        (root / sub / "images").mkdir(parents=True, exist_ok=True)
        (root / sub / "labels").mkdir(parents=True, exist_ok=True)
        for p in range(photos):
            stem = f"stack{s:02d}_{p + 1:02d}_jpg.rf.{s:02x}{p:02x}ff"
            Image.new("RGB", (64, 48), (s * 10, p * 50, 100)).save(root / sub / "images" / f"{stem}.jpg")
            lines = [f"{(s + k) % 6} 0.5 {0.15 + 0.2 * k:.2f} 0.8 0.15" for k in range(4)]
            (root / sub / "labels" / f"{stem}.txt").write_text("\n".join(lines) + "\n")
    return root


def test_prepare_end_to_end_no_leakage(tmp_path):
    src = _make_export(tmp_path / "rf")
    out = tmp_path / "out"
    logs = []
    summary = pdset.prepare(src, out, seed=7, log=logs.append)
    stack_of = {}
    for split in pdset.SPLITS:
        for img in (out / split / "images").iterdir():
            stack = img.name.split("_")[0]
            assert stack_of.setdefault(stack, split) == split, f"{stack} leaked into {split}"
            assert (out / split / "labels" / (img.stem + ".txt")).exists()
    assert len(stack_of) == 12
    assert sum(summary["images"].values()) == 36
    assert all(summary["images"][s] > 0 for s in pdset.SPLITS)
    assert (out / "data.yaml").exists() and (out / "splits.json").exists()
    assert any("class" in line for line in logs)  # balance table printed
    # same seed -> same split
    summary2 = pdset.prepare(src, tmp_path / "out2", seed=7, log=lambda *_: None)
    assert summary2["groups"] == summary["groups"]


def test_prepare_rejects_invalid_labels(tmp_path):
    src = _make_export(tmp_path / "rf", n_stacks=3)
    bad = next((src / "train" / "labels").iterdir())
    bad.write_text("9 0.5 0.5 0.1 0.1\n")
    with pytest.raises(SystemExit):
        pdset.prepare(src, tmp_path / "out", classes="six", log=lambda *_: None)
    summary = pdset.prepare(src, tmp_path / "out", classes="six", skip_invalid=True, log=lambda *_: None)
    assert sum(summary["images"].values()) == 8


def test_prepare_remaps_export_class_order(tmp_path):
    names = list(reversed(pdset.CLASS_NAMES))
    src = _make_export(tmp_path / "rf", n_stacks=3, names=names)
    summary = pdset.prepare(src, tmp_path / "out", classes="six", log=lambda *_: None)
    # export id 0 == 'standard_needs_repair' -> PalletScan id 5
    label = next((tmp_path / "out").rglob("labels/stack00_01*.txt")).read_text().split()
    assert label[0] == "5"
    assert sum(summary["boxes"].values()) == 36


def test_imbalance_warning():
    from collections import Counter

    warns = pdset.imbalance_warnings({"train": Counter({0: 50, 1: 50, 2: 1})})
    assert any("euro_needs_repair" in w for w in warns)
    assert any("standard_grade_1" in w for w in warns)
