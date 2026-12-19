"""Per-stack counting error of the counting rules on a synthetic validation split (exact counts known).

    python ml/synth/eval_synth.py --det best.pt --data DATASET_DIR [--split valid] [--imgsz 960]

Predicted stacks are matched to the labelled front-row stacks (IoU >= 0.5); for every rule of
count_rules.py it reports MAE / share exact / share within +-1 / within +-2 over matched stacks, the stack
recall, the number of spurious stacks, and (with a 3-class model) face/side accuracy.
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import count_rules as CRL  # noqa: E402
from eval_real import detect  # noqa: E402


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", default="")
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="valid")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--blocks", choices=["all", "edge"], default="all", help="oracle: which labelled blocks")
    ap.add_argument("--json", default="")
    ap.add_argument("--oracle", action="store_true", help="use the labels instead of a detector (rule check)")
    a = ap.parse_args()
    det = None
    if not a.oracle:
        from ultralytics import YOLO
        det = YOLO(a.det)
    imgs = sorted(glob.glob(os.path.join(a.data, a.split, "images", "*.jpg")))
    if a.limit:
        imgs = imgs[:a.limit]
    err = defaultdict(list)
    by_orient = defaultdict(list)
    n_gt = n_match = n_spurious = 0
    side_ok = side_n = 0
    rows = []
    for p in imgs:
        name = os.path.splitext(os.path.basename(p))[0]
        meta = json.load(open(os.path.join(a.data, "meta", name + ".json")))
        gts = [s for s in meta["stacks"] if s.get("keep", True)]
        im = Image.open(p) if a.oracle else Image.open(p).convert("RGB")
        if a.oracle:
            stacks = [(g["box"], g["orientation"] == "side", 1.0) for g in gts]
            blocks = [(b["box"], 1.0) for g in gts for b in (g["blocks"] if a.blocks == "all"
                                                             else [g["blocks"][k] for k in g["edge_blocks"]])]
        else:
            stacks, blocks = detect(det, im, a.imgsz, a.conf)
        sb = [s[0] for s in stacks]
        side = [s[1] for s in stacks]
        bb = [b[0] for b in blocks]
        res = {rule: CRL.count(rule, sb, side, bb, im.size)[0] for rule in CRL.RULES}
        used = set()
        n_gt += len(gts)
        for g in gts:
            best = max(range(len(sb)), key=lambda k: iou(sb[k], g["box"]), default=None)
            if best is None or best in used or iou(sb[best], g["box"]) < 0.5:
                continue
            used.add(best)
            n_match += 1
            side_n += 1
            side_ok += side[best] == (g["orientation"] == "side")
            row = {"img": name, "true": g["n_pallets"], "orient": g["orientation"], "kind": meta["kind"]}
            for rule in CRL.RULES:
                e = res[rule][best][0] - g["n_pallets"]
                err[rule].append(e)
                by_orient[(rule, g["orientation"])].append(e)
                row[rule] = res[rule][best][0]
            row["method"] = res["prod"][best][1]
            row["step_ratio"] = res["spacing"][best][3]["step_ratio"]
            rows.append(row)
        n_spurious += len(sb) - len(used)
    print(f"images {len(imgs)}, labelled stacks {n_gt}, matched {n_match} ({n_match / max(1, n_gt):.0%}), "
          f"spurious stack boxes {n_spurious}, face/side class accuracy {side_ok}/{side_n}")
    print("| rule | orientation | n | MAE | exact | +-1 | +-2 | mean signed |")
    print("|---|---|---|---|---|---|---|---|")
    for rule in CRL.RULES:
        for key, e in [("all", err[rule])] + [(o, by_orient[(rule, o)]) for o in ("face", "side")]:
            if not e:
                continue
            n = len(e)
            print(f"| {rule} | {key} | {n} | {sum(abs(x) for x in e) / n:.2f} | {sum(x == 0 for x in e) / n:.0%} | "
                  f"{sum(abs(x) <= 1 for x in e) / n:.0%} | {sum(abs(x) <= 2 for x in e) / n:.0%} | {sum(e) / n:+.2f} |")
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
