"""Report: groups of near-identical images that carry different labels. CPU, seconds.
Reads results/pooled_groups_T2.csv (made by 06_grouped_split.py). Optional --data-root draws the images.
Outputs: results/mixed_class_groups.csv, results/mixed_groups.png (if --data-root exists)"""
import os

import pandas as pd

from common import base_parser

p = base_parser(__doc__)
p.add_argument("--threshold", type=int, default=2)
args = p.parse_args()
df = pd.read_csv(f"{args.results}/pooled_groups_T{args.threshold}.csv")
mixed = df.groupby("group")["label"].nunique()
mixed = mixed[mixed > 1].index.tolist()
out = df[df.group.isin(mixed)].sort_values(["group", "class"])
out.to_csv(f"{args.results}/mixed_class_groups.csv", index=False)
print("mixed-class groups:", len(mixed))
for g, sub in out.groupby("group"):
    print(f"group {g}: {dict(sub['class'].value_counts())}")
    print(sub[["orig_split", "class", "file"]].to_string(index=False))

if os.path.isdir(os.path.join(args.data_root, "Training")) and mixed:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    fig, ax = plt.subplots(len(mixed), 6, figsize=(12, 2.2 * len(mixed)), squeeze=False)
    for a in ax.ravel():
        a.axis("off")
    for i, g in enumerate(mixed):
        for j, (_, r) in enumerate(out[out.group == g].head(6).iterrows()):
            path = os.path.join(args.data_root, r.orig_split, r["class"], r.file)
            ax[i, j].imshow(Image.open(path).convert("L"), cmap="gray")
            ax[i, j].set_title(f"{r['class']}\n{r.file[:16]}", fontsize=6)
    plt.tight_layout()
    plt.savefig(f"{args.results}/mixed_groups.png", dpi=110)
