"""Turn raw renders + metadata into a Roboflow-YOLO-like dataset.

    python ml/synth/postprocess.py RENDER_DIR DATASET_DIR [--val 0.15] [--sheet sheet.jpg]

RENDER_DIR is the --out of render_scenes.py (raw/*.png, meta/*.json). Writes

    DATASET_DIR/train/images/stackNNNNN_01.jpg, DATASET_DIR/train/labels/stackNNNNN_01.txt
    DATASET_DIR/valid/...                 (grouped split: one scene = one group)
    DATASET_DIR/meta/*.json               exact counts, orientation, pairs per stack
    DATASET_DIR/counts.csv                photo,count (total of front-row stacks)
    DATASET_DIR/data.yaml                 names: [stack, block]

Images get a phone-like degradation: mild denoise of the path-tracing noise, random blur,
colour/white-balance jitter, sensor noise and JPEG compression.
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance


def degrade(im, rng):
    im = im.filter(ImageFilter.MedianFilter(3))
    if rng.random() < 0.5:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
    im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.85, 1.25))
    im = ImageEnhance.Color(im).enhance(rng.uniform(0.7, 1.3))
    im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.85, 1.2))
    a = np.asarray(im).astype(np.float32)
    wb = np.array([rng.uniform(0.92, 1.08), 1.0, rng.uniform(0.9, 1.1)], np.float32)
    a = a * wb + np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(1, 5), a.shape)
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if rng.random() < 0.3:
        im = im.filter(ImageFilter.UnsharpMask(radius=1.5, percent=rng.randint(40, 120)))
    return im


def yolo_lines(meta, W, H):
    out = []
    for s in meta["stacks"]:
        x0, y0, x1, y1 = s["box"]
        out.append((0, x0, y0, x1, y1))
        for b in s["blocks"]:
            out.append((1, *b["box"]))
    return [f"{c} {(a + b) / 2 / W:.6f} {(y + z) / 2 / H:.6f} {(b - a) / W:.6f} {(z - y) / H:.6f}"
            for c, a, y, b, z in out]


def draw(im, meta, scale=1.0):
    d = ImageDraw.Draw(im)
    for s in meta["stacks"]:
        d.rectangle([v * scale for v in s["box"]], outline=(255, 40, 40), width=2)
        d.text((s["box"][0] * scale + 3, s["box"][1] * scale + 3),
               f"{s['n_pallets']} {s['orientation'][0]} b{s['n_visible_edge_blocks']}", fill=(255, 255, 0))
        for b in s["blocks"]:
            d.rectangle([v * scale for v in b["box"]], outline=(40, 255, 40), width=1)
    return im


def contact_sheet(items, path, cols=6, w=300):
    ims = []
    for img_path, meta in items:
        im = Image.open(img_path).convert("RGB")
        sc = w / im.width
        im = im.resize((w, int(im.height * sc)))
        ims.append(draw(im, meta, sc))
    h = max(i.height for i in ims)
    rows = (len(ims) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w, rows * h))
    for k, i in enumerate(ims):
        sheet.paste(i, ((k % cols) * w, (k // cols) * h))
    sheet.save(path, quality=90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("render_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sheet", default="")
    ap.add_argument("--sheet-n", type=int, default=24)
    args = ap.parse_args()
    metas = sorted(glob.glob(os.path.join(args.render_dir, "meta", "*.json")))
    rows = []
    sheet_items = []
    os.makedirs(os.path.join(args.out_dir, "meta"), exist_ok=True)
    for f in metas:
        meta = json.load(open(f))
        name = meta["name"]
        raw = os.path.join(args.render_dir, "raw", name + ".png")
        if not os.path.exists(raw):
            continue
        group = name.rsplit("_", 1)[0]
        h = int(hashlib.md5(group.encode()).hexdigest(), 16) % 10000 / 10000
        split = "valid" if h < args.val else "train"
        rng = random.Random(f"{args.seed}-{name}")
        im = Image.open(raw).convert("RGB")
        W, H = im.size
        im = degrade(im, rng)
        for sub in ("images", "labels"):
            os.makedirs(os.path.join(args.out_dir, split, sub), exist_ok=True)
        img_path = os.path.join(args.out_dir, split, "images", name + ".jpg")
        im.save(img_path, quality=rng.randint(70, 95))
        with open(os.path.join(args.out_dir, split, "labels", name + ".txt"), "w") as fh:
            fh.write("\n".join(yolo_lines(meta, W, H)) + "\n")
        meta["split"] = split
        with open(os.path.join(args.out_dir, "meta", name + ".json"), "w") as fh:
            json.dump(meta, fh, indent=1)
        rows.append((name + ".jpg", meta["total_front_row"]))
        if len(sheet_items) < args.sheet_n:
            sheet_items.append((img_path, meta))
    with open(os.path.join(args.out_dir, "counts.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["photo", "count"])
        w.writerows(rows)
    with open(os.path.join(args.out_dir, "data.yaml"), "w") as fh:
        fh.write(f"path: {os.path.abspath(args.out_dir)}\ntrain: train/images\nval: valid/images\n"
                 f"nc: 2\nnames: [stack, block]\n")
    if args.sheet and sheet_items:
        contact_sheet(sheet_items, args.sheet)
    print(f"{len(rows)} images -> {args.out_dir}")


if __name__ == "__main__":
    main()
