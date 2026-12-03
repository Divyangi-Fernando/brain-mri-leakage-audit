"""Report: are the 370 strictest hash matches really the same picture? CPU, about a minute, needs the data.
For every test image whose nearest Training image has hash distance 0, compare the two images
pixel by pixel (64x64 greyscale, correlation; also tried flipped) and save example pairs.
Outputs (in --results): distance0_pairs_checked.csv, pairs_most_similar.png, pairs_least_similar.png"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from common import base_parser

p = base_parser(__doc__)
p.add_argument("--near-dup", default="results/near_dup_test_vs_train.csv", help="file made by 02_duplicates.py")
args = p.parse_args()

nd = pd.read_csv(args.near_dup)
d0 = nd[nd.phash_distance == 0].copy()


def load(split, cls, f):
    with Image.open(os.path.join(args.data_root, split, cls, f)) as im:
        return np.asarray(im.convert("L").resize((64, 64)), dtype=np.float32)


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9))


scores = []
for _, r in d0.iterrows():
    a = load("Testing", r.test_class, r.test_file)
    b = load("Training", r.train_class, r.train_file)
    scores.append(max(corr(a, b), corr(a, b[:, ::-1]), corr(a, b[::-1, :])))
d0["pixel_corr"] = scores
d0.to_csv(f"{args.results}/distance0_pairs_checked.csv", index=False)
print("hash distance 0 pairs:", len(d0))
print("Pixel correlation:", {t: int((d0.pixel_corr > t).sum()) for t in [0.99, 0.95, 0.9, 0.8]})


def show(rows, name):
    fig, ax = plt.subplots(len(rows), 2, figsize=(5, 2.5 * len(rows)), squeeze=False)
    for i, (_, r) in enumerate(rows.iterrows()):
        for j, (sp, c, f) in enumerate([("Testing", r.test_class, r.test_file), ("Training", r.train_class, r.train_file)]):
            ax[i, j].imshow(Image.open(os.path.join(args.data_root, sp, c, f)).convert("L"), cmap="gray")
            ax[i, j].set_title(f"{sp[:2]} {c}\n{f[:18]} r={r.pixel_corr:.2f}", fontsize=6)
            ax[i, j].axis("off")
    plt.tight_layout()
    plt.savefig(f"{args.results}/{name}", dpi=120)
    plt.close()


show(d0.sort_values("pixel_corr", ascending=False, kind="stable").head(6), "pairs_most_similar.png")
show(d0.sort_values("pixel_corr", kind="stable").head(6), "pairs_least_similar.png")
print("saved pairs_most_similar.png and pairs_least_similar.png")
