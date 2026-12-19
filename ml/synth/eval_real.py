"""Evaluate counting approaches A and B on real photos with known counts.

    python ml/synth/eval_real.py --det best.pt --reg reg.pt --truth truth.csv --images DIR --out OUT_DIR

truth.csv: photo,count. Writes OUT_DIR/<photo>_annot.jpg and prints a table.

A: detect stacks + edge blocks, count the blocks inside each stack box. Orientation is guessed from
   the block spacing: mean vertical gap between consecutive blocks / median block height is about 1.2
   in the face view (one block per pallet) and about 2.4 in the side view (one block per pair);
   above --side-ratio the count is doubled (side view, +-1 for an odd stack).
B: detect stacks, predict the count of each stack crop with the synthetic-trained regressor.
"""
import argparse
import csv
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import count_regressor as CR  # noqa: E402


def contains(sb, c):
    return sb[0] <= c[0] <= sb[2] and sb[1] <= c[1] <= sb[3]


def approach_a(stacks, blocks, side_ratio, edge_frac=0.0):
    out = []
    for sb in stacks:
        inside = [b for b in blocks if contains(sb, ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2))]
        # each block belongs to the smallest stack box containing it
        inside = [b for b in inside if min((s for s in stacks if contains(s, ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2))),
                                           key=lambda s: (s[2] - s[0]) * (s[3] - s[1])) is sb]
        if edge_frac and inside:
            # keep only blocks on one vertical edge of the stack box (left or right band, whichever has more)
            w = sb[2] - sb[0]
            left = [b for b in inside if (b[0] + b[2]) / 2 < sb[0] + edge_frac * w]
            right = [b for b in inside if (b[0] + b[2]) / 2 > sb[2] - edge_frac * w]
            inside = max(left, right, key=len)
        n = len(inside)
        view = "face"
        if n >= 3:
            ys = sorted((b[1] + b[3]) / 2 for b in inside)
            gap = (ys[-1] - ys[0]) / (n - 1)
            bh = float(np.median([b[3] - b[1] for b in inside]))
            if gap / max(bh, 1) > side_ratio:
                view = "side"
        out.append((n * 2 if view == "side" else n, n, view, inside))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", required=True)
    ap.add_argument("--reg", default="")
    ap.add_argument("--truth", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--side-ratio", type=float, default=1.8)
    ap.add_argument("--tag", default="")
    ap.add_argument("--edge-frac", type=float, default=0.0,
                    help="if > 0, count only blocks whose centre lies in the outer band of this width fraction")
    a = ap.parse_args()
    from ultralytics import YOLO
    det = YOLO(a.det)
    reg = CR.load(a.reg) if a.reg else None
    os.makedirs(a.out, exist_ok=True)
    rows = list(csv.DictReader(open(a.truth)))
    print(f"| photo | true | A (blocks, view per stack) | B (crop regressor per stack) | stacks found |")
    print("|---|---|---|---|---|")
    for r in rows:
        im = ImageOps.exif_transpose(Image.open(os.path.join(a.images, r["photo"]))).convert("RGB")
        res = det.predict(im, imgsz=a.imgsz, conf=a.conf, verbose=False, max_det=600)[0]
        names = res.names
        boxes = res.boxes.xyxy.numpy().tolist()
        cls = [names[int(c)] for c in res.boxes.cls.numpy()]
        stacks = [b for b, c in zip(boxes, cls) if c == "stack"]
        blocks = [b for b, c in zip(boxes, cls) if c == "block"]
        A = approach_a(stacks, blocks, a.side_ratio, a.edge_frac)
        B = [CR.predict(reg, im, s) for s in stacks] if reg else []
        d = ImageDraw.Draw(im)
        lw = max(2, im.width // 400)
        for k, s in enumerate(stacks):
            d.rectangle(s, outline=(255, 40, 40), width=lw)
            txt = f"A={A[k][0]}({A[k][1]}{A[k][2][0]})" + (f" B={B[k]:.1f}" if B else "")
            d.rectangle([s[0], s[1], s[0] + len(txt) * im.width / 110, s[1] + im.width / 40], fill=(0, 0, 0))
            d.text((s[0] + 4, s[1] + 2), txt, fill=(255, 255, 0), font_size=im.width // 50)
            for b in A[k][3]:
                d.rectangle(b, outline=(40, 255, 40), width=max(1, lw // 2))
        stem = os.path.splitext(r["photo"])[0]
        im.save(os.path.join(a.out, f"{stem}_{a.tag}annot.jpg"), quality=85)
        ta = sum(x[0] for x in A)
        tb = sum(B) if B else float("nan")
        print(f"| {r['photo']} | {r['count']} | {ta} ({', '.join(f'{x[0]}{x[2][0]}' for x in A)}) | "
              f"{tb:.0f} ({', '.join(f'{v:.1f}' for v in B)}) | {len(stacks)} |")


if __name__ == "__main__":
    main()
