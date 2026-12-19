"""Evaluate a stack/block detector + counting rules on real photos with known counts.

    python ml/synth/eval_real.py --det best.pt --truth truth.csv --images DIR --out OUT_DIR \
        [--imgsz 1280 1920] [--tile 0 2] [--conf 0.25]

truth.csv: photo,count[,stacks] where `stacks` lists the true per-stack counts left to right, e.g. "25;25".
For every photo, image size and tiling setting it runs the detector, counts with every rule of
count_rules.py (production function included), prints a table and writes OUT_DIR/<photo>_<tag>.jpg:
red = `stack`, blue = `stack_side`, green = the blocks of the counted column, thin grey = other blocks,
magenta = blocks outside every stack box (production counts them as extra pallets).

Tiling (--tile N): stacks come from the whole image; blocks from N x N overlapping tiles, each run at
--imgsz (so blocks are effectively upscaled), merged with NMS; boxes touching an inner tile border
are dropped (the overlapping tile has them whole).
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import count_rules as CRL  # noqa: E402


def nms(boxes, scores, iou=0.5):
    import torch
    import torchvision
    if not boxes:
        return []
    keep = torchvision.ops.nms(torch.tensor(boxes, dtype=torch.float32), torch.tensor(scores, dtype=torch.float32), iou)
    return keep.tolist()


def detect(det, im, imgsz, conf, tile=0, overlap=0.2):
    """-> stacks [(box, is_side, score)], blocks [(box, score)]"""
    res = det.predict(im, imgsz=imgsz, conf=conf, verbose=False, max_det=1500)[0]
    names = res.names
    stacks, blocks = [], []
    for b, c, s in zip(res.boxes.xyxy.numpy().tolist(), res.boxes.cls.numpy(), res.boxes.conf.numpy()):
        n = names[int(c)]
        if n in ("stack", "stack_side"):
            stacks.append((b, n == "stack_side", float(s)))
        elif n == "block" and not tile:
            blocks.append((b, float(s)))
    if tile:
        W, H = im.size
        tw, th = W / (tile - (tile - 1) * overlap), H / (tile - (tile - 1) * overlap)
        cand = []
        for i in range(tile):
            for j in range(tile):
                x0, y0 = int(i * tw * (1 - overlap)), int(j * th * (1 - overlap))
                x1, y1 = min(W, int(x0 + tw)), min(H, int(y0 + th))
                r = det.predict(im.crop((x0, y0, x1, y1)), imgsz=imgsz, conf=conf, verbose=False, max_det=1500)[0]
                for b, c, s in zip(r.boxes.xyxy.numpy().tolist(), r.boxes.cls.numpy(), r.boxes.conf.numpy()):
                    if r.names[int(c)] != "block":
                        continue
                    # drop boxes cut by an inner tile border
                    if (b[0] < 2 and x0 > 0) or (b[1] < 2 and y0 > 0) or (b[2] > x1 - x0 - 2 and x1 < W) or (b[3] > y1 - y0 - 2 and y1 < H):
                        continue
                    cand.append(([b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0], float(s)))
        keep = nms([c[0] for c in cand], [c[1] for c in cand], 0.5)
        blocks = [cand[k] for k in keep]
    # stacks: class-agnostic NMS between stack and stack_side
    keep = nms([s[0] for s in stacks], [s[2] for s in stacks], 0.6)
    stacks = sorted((stacks[k] for k in keep), key=lambda s: (s[0][0] + s[0][2]) / 2)
    return stacks, blocks


def annotate(im, stacks, blocks, results, path, title=""):
    im = im.copy()
    d = ImageDraw.Draw(im)
    lw = max(2, im.width // 400)
    fs = max(14, im.width // 45)
    counted = set()
    for k, (box, side, sc) in enumerate(stacks):
        for j in results["env_sp"][0][k][2]:
            counted.add(j)
    for j, (b, s) in enumerate(blocks):
        d.rectangle(b, outline=(40, 255, 40) if j in counted else (170, 170, 170), width=max(1, lw // 2) if j not in counted else lw)
    for k, (box, side, sc) in enumerate(stacks):
        d.rectangle(box, outline=(60, 140, 255) if side else (255, 40, 40), width=lw)
        p = results["prod"][0][k]
        ps = results["prod_side"][0][k]
        ev = results["env_sp"][0][k]
        txt = f"#{k} prod={p[0]}({p[1][0]}) side={ps[0]} env={ev[0]} r={ev[3]['step_ratio']}"
        d.rectangle([box[0], box[1], box[0] + len(txt) * fs * 0.55, box[1] + fs * 1.3], fill=(0, 0, 0))
        d.text((box[0] + 3, box[1] + 2), txt, fill=(255, 255, 0), font_size=fs)
    if title:
        d.rectangle([0, 0, len(title) * fs * 0.55, fs * 1.4], fill=(0, 0, 0))
        d.text((3, 2), title, fill=(255, 255, 255), font_size=fs)
    im.save(path, quality=85)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, nargs="+", default=[1280])
    ap.add_argument("--tile", type=int, nargs="+", default=[0])
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--tag", default="")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    from ultralytics import YOLO
    det = YOLO(a.det)
    os.makedirs(a.out, exist_ok=True)
    rows = list(csv.DictReader(open(a.truth)))
    table = []
    print("| photo | setting | true (per stack) | prod (per stack; +unassigned) | prod_side | spacing | env_sp | env_lv | stacks (s=side) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        im = ImageOps.exif_transpose(Image.open(os.path.join(a.images, r["photo"]))).convert("RGB")
        for imgsz in a.imgsz:
            for tile in a.tile:
                stacks, blocks = detect(det, im, imgsz, a.conf, tile)
                sb = [s[0] for s in stacks]
                side = [s[1] for s in stacks]
                bb = [b[0] for b in blocks]
                results = {rule: CRL.count(rule, sb, side, bb, im.size) for rule in CRL.RULES}
                setting = f"{imgsz}" + (f" tile{tile}" if tile else "")
                per = {rule: [c[0] for c in results[rule][0]] for rule in CRL.RULES}
                un = results["prod"][1]
                stem = os.path.splitext(r["photo"])[0]
                tag = f"{a.tag}{imgsz}" + (f"_t{tile}" if tile else "")
                annotate(im, stacks, blocks, results, os.path.join(a.out, f"{stem}_{tag}.jpg"),
                         f"{a.tag} imgsz={imgsz} tile={tile} true={r['count']} ({r.get('stacks', '')})")
                print(f"| {r['photo'][:8]} | {setting} | {r['count']} ({r.get('stacks', '')}) | "
                      f"{sum(per['prod']) + un} ({', '.join(map(str, per['prod']))}; +{un}) | "
                      f"{sum(per['prod_side'])} ({', '.join(map(str, per['prod_side']))}) | "
                      f"{sum(per['spacing'])} ({', '.join(map(str, per['spacing']))}) | "
                      f"{sum(per['env_sp'])} ({', '.join(map(str, per['env_sp']))}) | "
                      f"{sum(per['env_lv'])} ({', '.join(map(str, per['env_lv']))}) | "
                      f"{len(stacks)} ({''.join('s' if s else 'f' for s in side)}) |")
                table.append({"photo": r["photo"], "imgsz": imgsz, "tile": tile, "true": int(r["count"]),
                              "true_stacks": r.get("stacks", ""), "per_stack": per, "unassigned": un,
                              "side": side, "n_blocks": len(blocks),
                              "cols": [c[3] for c in results["spacing"][0]]})
    if a.json:
        json.dump(table, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
