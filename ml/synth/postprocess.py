"""Turn raw renders + metadata into a Roboflow-YOLO-like dataset.

    python ml/synth/postprocess.py RENDER_DIR [RENDER_DIR ...] --out DATASET_DIR \
        [--blocks all|edge] [--side-class] [--val 0.12] [--sheet sheet.jpg] [--zip export.zip]

RENDER_DIR is the --out of render_scenes.py (raw/*.png, meta/*.json). Writes

    DATASET_DIR/train/images/stackNNNNN_01.jpg, DATASET_DIR/train/labels/stackNNNNN_01.txt
    DATASET_DIR/valid/...                 (grouped split: one scene = one group)
    DATASET_DIR/meta/*.json               exact counts, orientation per stack, all visible blocks
    DATASET_DIR/counts.csv                photo,count (total of the labelled front-row stacks)
    DATASET_DIR/data.yaml                 names: [stack, block] or [stack, block, stack_side]

Label designs (one render set serves all of them):
  --blocks all   every visible block of the front-row stacks (default; what a detector finds anyway,
                 the server's column rule picks the edge)
  --blocks edge  only the blocks of the best visible corner column (the manual labelling rule)
  --side-class   stacks seen from the long side (only one block per nested pair visible) get class
                 `stack_side` (id 2) instead of `stack`

`--zip` also writes the dataset as a zip that `ml/prepare_dataset.py --src` accepts (needs the two-class
names, i.e. no --side-class).

Images get a phone-like degradation: mild denoise of the path-tracing noise, random blur,
auto exposure, colour/white-balance jitter, vignetting, sensor noise and JPEG compression.
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import random
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance


def auto_gain(im, rng, max_gain=2.2):
    """Phone-like auto exposure: scale the render so its mean luminance lands in a typical phone range
    (renders of overcast/snow scenes come out too dark, harsh-sun scenes are left as they are).
    max_gain 1.05 for renders exposed for the bright top of the stacks (fourth run, meta `expose_top`):
    the shaded base must stay dark."""
    a = np.asarray(im).astype(np.float32)
    lum = float((a @ np.array([0.299, 0.587, 0.114], np.float32)).mean())
    target = rng.uniform(95, 145)
    gain = min(max(target / max(lum, 1.0), 0.8), max_gain)
    if abs(gain - 1) < 0.05:
        return im
    # gain in a gamma-ish way so highlights do not all clip
    a = 255 * (np.clip(a / 255, 0, 1) ** (1 / gain ** 0.55)) * gain ** 0.25
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def degrade(im, rng, max_gain=2.2):
    im = auto_gain(im, rng, max_gain)
    im = im.filter(ImageFilter.MedianFilter(3))
    if rng.random() < 0.5:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.2)))
    im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.85, 1.3))
    im = ImageEnhance.Color(im).enhance(rng.uniform(0.7, 1.3))
    im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.85, 1.25))
    a = np.asarray(im).astype(np.float32)
    wb = np.array([rng.uniform(0.92, 1.08), 1.0, rng.uniform(0.88, 1.1)], np.float32)
    a = a * wb
    if rng.random() < 0.5:  # vignetting
        h, w = a.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        r = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
        a = a * (1 - rng.uniform(0.05, 0.25) * r / 2)[..., None]
    a = a + np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(1, 5), a.shape)
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if rng.random() < 0.4:
        im = im.filter(ImageFilter.UnsharpMask(radius=1.5, percent=rng.randint(40, 140)))
    return im


def stack_class(s, side_class):
    return 2 if side_class and s["orientation"] == "side" else 0


def apply_keep_cut(meta, min_edge_blocks):
    """Third run: a front-row stack that is cut by the frame (< 30% of its projected box in frame) is still
    labelled when its visible edge column has >= min_edge_blocks blocks (same rule as render_scenes.py
    KEEP_CUT_EDGE_BLOCKS; re-applied here for renders made before the rule). Returns the number changed."""
    if not min_edge_blocks:
        return 0
    n = 0
    for s in meta["stacks"]:
        if (not s.get("keep", True) and s.get("role", "front") != "behind" and s["pix_vis"] >= 0.12
                and len(s["edge_blocks"]) >= min_edge_blocks):
            s["keep"] = True
            s["keep_cut"] = True
            n += 1
    if n:
        meta["total_front_row"] = sum(s["n_pallets"] for s in meta["stacks"] if s.get("keep", True))
    return n


def label_boxes(meta, blocks_mode, side_class):
    """[(cls, x0, y0, x1, y1)] for one image."""
    out = []
    for s in meta["stacks"]:
        if not s.get("keep", True):
            continue
        out.append((stack_class(s, side_class), *s["box"]))
        if blocks_mode == "all":
            bl = s["blocks"]
        else:
            bl = [s["blocks"][k] for k in s["edge_blocks"]]
        for b in bl:
            out.append((1, *b["box"]))
    return out


def yolo_lines(boxes, W, H):
    return [f"{c} {(a + b) / 2 / W:.6f} {(y + z) / 2 / H:.6f} {(b - a) / W:.6f} {(z - y) / H:.6f}"
            for c, a, y, b, z in boxes]


COLOURS = {0: (255, 40, 40), 1: (40, 255, 40), 2: (60, 140, 255)}


def draw(im, meta, boxes, scale=1.0):
    d = ImageDraw.Draw(im)
    for c, *b in boxes:
        d.rectangle([v * scale for v in b], outline=COLOURS[c], width=2 if c != 1 else 1)
    for s in meta["stacks"]:
        if s.get("keep", True):
            d.text((s["box"][0] * scale + 3, s["box"][1] * scale + 3),
                   f"{s['n_pallets']} {s['orientation'][0]} b{s['n_visible_blocks']}", fill=(255, 255, 0))
    return im


def contact_sheet(items, path, cols=6, w=320):
    ims = []
    for img_path, meta, boxes in items:
        im = Image.open(img_path).convert("RGB")
        sc = w / im.width
        im = im.resize((w, int(im.height * sc)))
        ims.append(draw(im, meta, boxes, sc))
    h = max(i.height for i in ims)
    rows = (len(ims) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w, rows * h))
    for k, i in enumerate(ims):
        sheet.paste(i, ((k % cols) * w, (k // cols) * h))
    sheet.save(path, quality=90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("render_dirs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--blocks", choices=["all", "edge"], default="all")
    ap.add_argument("--side-class", action="store_true")
    ap.add_argument("--val", type=float, default=0.12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sheet", default="")
    ap.add_argument("--sheet-n", type=int, default=24)
    ap.add_argument("--zip", default="")
    ap.add_argument("--keep-cut", type=int, default=0,
                    help="also label front-row stacks cut by the frame when >= N edge blocks are visible "
                         "(third run: 4; 0 = off, as in the second run)")
    args = ap.parse_args()
    metas = sorted(f for d in args.render_dirs for f in glob.glob(os.path.join(d, "meta", "*.json")))
    rows, sheet_items = [], []
    os.makedirs(os.path.join(args.out, "meta"), exist_ok=True)
    n_stacks = n_blocks = n_cut = 0
    for f in metas:
        meta = json.load(open(f))
        name = meta["name"]
        raw = os.path.join(os.path.dirname(os.path.dirname(f)), "raw", name + ".png")
        if not os.path.exists(raw):
            continue
        group = name.rsplit("_", 1)[0]
        h = int(hashlib.md5(group.encode()).hexdigest(), 16) % 10000 / 10000
        split = "valid" if h < args.val else "train"
        rng = random.Random(f"{args.seed}-{name}")
        im = Image.open(raw).convert("RGB")
        W, H = im.size
        n_cut += apply_keep_cut(meta, args.keep_cut)
        boxes = label_boxes(meta, args.blocks, args.side_class)
        n_stacks += sum(1 for b in boxes if b[0] != 1)
        n_blocks += sum(1 for b in boxes if b[0] == 1)
        out_jpg = os.path.join(args.out, split, "images", name + ".jpg")
        for sub in ("images", "labels"):
            os.makedirs(os.path.join(args.out, split, sub), exist_ok=True)
        if not os.path.exists(out_jpg):  # degradation is deterministic per name: reuse across label designs
            degrade(im, rng, 1.05 if meta.get("expose_top") else 2.2).save(out_jpg, quality=rng.randint(70, 95))
        with open(os.path.join(args.out, split, "labels", name + ".txt"), "w") as fh:
            fh.write("\n".join(yolo_lines(boxes, W, H)) + "\n")
        meta["split"] = split
        with open(os.path.join(args.out, "meta", name + ".json"), "w") as fh:
            json.dump(meta, fh, indent=1)
        rows.append((name + ".jpg", meta["total_front_row"]))
        if len(sheet_items) < args.sheet_n:
            sheet_items.append((out_jpg, meta, boxes))
    with open(os.path.join(args.out, "counts.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["photo", "count"])
        w.writerows(rows)
    names = ["stack", "block", "stack_side"] if args.side_class else ["stack", "block"]
    with open(os.path.join(args.out, "data.yaml"), "w") as fh:
        fh.write(f"path: {os.path.abspath(args.out)}\ntrain: train/images\nval: valid/images\n"
                 f"nc: {len(names)}\nnames: [{', '.join(names)}]\n")
    if args.sheet and sheet_items:
        contact_sheet(sheet_items, args.sheet)
    if args.zip:
        # Roboflow-like zip: data.yaml with relative paths, train/ valid/, counts.csv
        with zipfile.ZipFile(args.zip, "w", zipfile.ZIP_STORED) as z:
            z.writestr("data.yaml", f"train: ../train/images\nval: ../valid/images\nnc: {len(names)}\n"
                                    f"names: [{', '.join(names)}]\n")
            z.write(os.path.join(args.out, "counts.csv"), "counts.csv")
            for split in ("train", "valid"):
                for sub in ("images", "labels"):
                    for p in sorted(glob.glob(os.path.join(args.out, split, sub, "*"))):
                        z.write(p, f"{split}/{sub}/{os.path.basename(p)}")
    print(f"{len(rows)} images, {n_stacks} stack boxes, {n_blocks} block boxes -> {args.out}"
          + (f" ({n_cut} cut stacks labelled by --keep-cut)" if n_cut else ""))


if __name__ == "__main__":
    main()
