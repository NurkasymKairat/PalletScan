"""Approach B: predict the pallet count of ONE stack from its crop.

Trained only on synthetic crops (exact counts come from the renderer, no block labels needed).
Backbone: Ultralytics yolo11n-cls (ImageNet-pretrained), classification head replaced by one
regression output.

    python ml/synth/count_regressor.py train DATASET_DIR [DATASET_DIR ...] --out reg.pt [--epochs 12]
    python ml/synth/count_regressor.py predict reg.pt IMAGE x0 y0 x1 y1
"""
import argparse
import glob
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageEnhance

CROP_W, CROP_H = 192, 320  # portrait: stacks are tall


def crop(im, box, rng=None):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if rng:
        pads = [rng.uniform(-0.03, 0.08) for _ in range(4)]
    else:
        pads = [0.03] * 4
    b = (max(0, x0 - pads[0] * w), max(0, y0 - pads[1] * h), min(im.width, x1 + pads[2] * w), min(im.height, y1 + pads[3] * h))
    c = im.crop(tuple(int(v) for v in b)).resize((CROP_W, CROP_H), Image.BILINEAR)
    if rng:
        if rng.random() < 0.5:
            c = c.transpose(Image.FLIP_LEFT_RIGHT)
        c = ImageEnhance.Brightness(c).enhance(rng.uniform(0.7, 1.3))
        c = ImageEnhance.Contrast(c).enhance(rng.uniform(0.7, 1.3))
        c = ImageEnhance.Color(c).enhance(rng.uniform(0.6, 1.4))
    return c


def to_tensor(c):
    a = np.asarray(c, dtype=np.float32) / 255.0
    return torch.from_numpy(a).permute(2, 0, 1)


class Reg(nn.Module):
    """yolo11n-cls backbone (sequential layers) + its head's conv/pool, one linear regression output."""

    def __init__(self, cls_model):
        super().__init__()
        layers = list(cls_model.model)
        head = layers[-1]
        self.backbone = nn.Sequential(*layers[:-1])
        self.conv, self.pool = head.conv, head.pool
        self.drop = nn.Dropout(0.2)
        self.linear = nn.Linear(head.linear.in_features, 1)

    def forward(self, x):
        return self.linear(self.drop(self.pool(self.conv(self.backbone(x))).flatten(1))).squeeze(-1)


def make_model(weights):
    from ultralytics import YOLO
    reg = Reg(YOLO(weights).model)
    for p in reg.parameters():
        p.requires_grad = True
    return reg


def load_samples(dirs):
    out = []
    for d in dirs:
        for f in glob.glob(os.path.join(d, "meta", "*.json")):
            m = json.load(open(f))
            img = os.path.join(d, m.get("split", "train"), "images", m["name"] + ".jpg")
            for s in m["stacks"]:
                x0, y0, x1, y1 = s["box"]
                if s.get("truncated") or (y1 - y0) < 40 or s.get("n_visible_edge_blocks", 99) < 3:
                    continue
                out.append((img, s["box"], s["n_pallets"], m.get("split", "train")))
    return out


def train(args):
    torch.set_num_threads(args.threads)
    samples = load_samples(args.datasets)
    tr = [s for s in samples if s[3] == "train"]
    va = [s for s in samples if s[3] != "train"]
    print(f"crops: train {len(tr)} val {len(va)}")
    reg = make_model(args.weights)
    opt = torch.optim.AdamW(reg.parameters(), lr=1e-3, weight_decay=1e-4)
    rng = random.Random(0)
    cache = {}

    def img(p):
        if p not in cache:
            cache[p] = Image.open(p).convert("RGB")
        return cache[p]
    for ep in range(args.epochs):
        reg.train()
        rng.shuffle(tr)
        tot = 0.0
        for i in range(0, len(tr), args.batch):
            b = tr[i:i + args.batch]
            x = torch.stack([to_tensor(crop(img(p), box, rng)) for p, box, _, _ in b])
            y = torch.tensor([n for _, _, n, _ in b], dtype=torch.float32)
            pred = reg(x) * 10 + 15  # scale output around typical counts
            loss = nn.functional.smooth_l1_loss(pred, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        reg.eval()
        with torch.no_grad():
            errs = [abs(float(reg(to_tensor(crop(img(p), box))[None]) * 10 + 15) - n) for p, box, n, _ in va]
        print(f"epoch {ep + 1}: train loss {tot / max(1, len(tr)):.2f}  val MAE {np.mean(errs) if errs else float('nan'):.2f}")
    torch.save(reg, args.out)


def load(path):
    import __main__  # models saved by `python count_regressor.py train` pickle the class as __main__.Reg
    if not hasattr(__main__, "Reg"):
        __main__.Reg = Reg
    reg = torch.load(path, weights_only=False)
    reg.eval()
    return reg


def predict(reg, im, box):
    with torch.no_grad():
        return float(reg(to_tensor(crop(im, box))[None]) * 10 + 15)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("datasets", nargs="+")
    t.add_argument("--out", required=True)
    t.add_argument("--weights", default="yolo11n-cls.pt")
    t.add_argument("--epochs", type=int, default=12)
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--threads", type=int, default=2)
    p = sub.add_parser("predict")
    p.add_argument("model")
    p.add_argument("image")
    p.add_argument("box", nargs=4, type=float)
    a = ap.parse_args()
    if a.cmd == "train":
        train(a)
    else:
        print(predict(load(a.model), Image.open(a.image).convert("RGB"), a.box))


if __name__ == "__main__":
    main()
