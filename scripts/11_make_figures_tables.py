"""Report: Table 1, Table 2 and Fig. 2, built only from files in results/. CPU, seconds.
Outputs: results/table1_evaluation_methods.csv, results/table2_image_regions.csv,
         results/fig2_accuracy_by_evaluation.png"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import base_parser

args = base_parser(__doc__).parse_args()
R = args.results
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "Liberation Serif", "DejaVu Serif"]


def ms(x):
    return 100 * x.mean(), 100 * x.std()          # sample standard deviation over seeds


tw = pd.read_csv(f"{R}/twin_analysis_by_seed.csv")
sp = pd.read_csv(f"{R}/split_protocols_by_seed.csv")
rows = []
for sub, name in [("1_all_test", "Original test set"), ("2_no_strict_twins", "Strict matches removed"),
                  ("3_no_twins_dist<=2", "Matches removed (distance ≤ 2)"),
                  ("4_strict_twins_only", "Strict matches only")]:
    s = tw[tw.subset == sub]
    m, sd = ms(s.acc)
    rows.append((name, f"{int(s.n.iloc[0]):,}", m, sd, "shipped"))
for prot, name in [("random", "Random 80/20 split"), ("grouped", "Grouped split")]:
    s = sp[sp.protocol == prot]
    m, sd = ms(s.acc)
    rows.append((name, f"≈{int(round(s.n_test.mean())):,}", m, sd, "pooled"))
t1 = pd.DataFrame(rows, columns=["Evaluation method", "Test images", "mean", "sd", "kind"])
t1["Accuracy (%)"] = t1.apply(lambda r: f"{r['mean']:.1f} ± {r['sd']:.1f}", axis=1)
t1[["Evaluation method", "Test images", "Accuracy (%)"]].to_csv(f"{R}/table1_evaluation_methods.csv", index=False, encoding="utf-8-sig")
print(t1[["Evaluation method", "Test images", "Accuracy (%)"]].to_string(index=False))

mk = pd.read_csv(f"{R}/trained_full_tested_masked_by_seed.csv")
rows2 = []
for k, name in [("full", "Full image"), ("border_blanked", "Border blanked during testing"),
                ("center_blanked", "Center blanked during testing")]:
    m, sd = ms(mk[mk.test_input == k].acc)
    rows2.append((name, f"{m:.1f} ± {sd:.1f}", 3))
for k, name in [("border_only", "Trained using borders only"), ("center_only", "Trained using center only")]:
    d = pd.read_csv(f"{R}/masked_{k}_seed0.csv")
    rows2.append((name, f"{100 * (d.pred == d.label).mean():.1f}", 1))
t2 = pd.DataFrame(rows2, columns=["Experimental condition", "Accuracy (%)", "Seeds"])
t2.to_csv(f"{R}/table2_image_regions.csv", index=False, encoding="utf-8-sig")
print(t2.to_string(index=False))

# Fig. 2: dot plot with error bars (positions, not bar lengths, so the axis need not start at zero)
fig, ax = plt.subplots(figsize=(6.5, 3.2))
y = np.arange(len(t1))[::-1]
for kind, marker in [("shipped", "o"), ("pooled", "s")]:
    d = t1[t1.kind == kind]
    ax.errorbar(d["mean"], y[d.index], xerr=d["sd"], fmt=marker, color="black", capsize=3, markersize=6,
                label="dataset's own split" if kind == "shipped" else "pooled 7,200 images, new split")
ax.axvline(t1["mean"].iloc[0], color="gray", linestyle=":", linewidth=1)
ax.set_yticks(y)
ax.set_yticklabels([f"{n}\n(n = {c})" for n, c in zip(t1["Evaluation method"], t1["Test images"])], fontsize=8)
ax.set_xlabel("Accuracy (%), mean and standard deviation over 3 seeds (axis does not start at 0)", fontsize=8)
ax.tick_params(axis="x", labelsize=8)
ax.legend(fontsize=7, loc="upper left", frameon=False)
ax.set_xlim(88, 100.5)
plt.tight_layout()
plt.savefig(f"{R}/fig2_accuracy_by_evaluation.png", dpi=300)
print("saved fig2")

# Fig. 1: two example twin pairs, cropped from results/pairs_most_similar.png (made by 12_pixel_check_pairs.py)
import os
from PIL import Image
src = f"{R}/pairs_most_similar.png"
if os.path.exists(src):
    im = Image.open(src).convert("L")
    a = np.asarray(im)

    def bands(mask, min_len=40):
        out, s = [], None
        for i, v in enumerate(mask):
            if v and s is None:
                s = i
            if not v and s is not None:
                if i - s > min_len:
                    out.append((s, i))
                s = None
        if s is not None:
            out.append((s, len(mask)))
        return out

    row_bands = bands((a < 245).any(axis=1))
    fig, ax = plt.subplots(1, 4, figsize=(6.5, 2.0))
    for k, (y0, y1, label) in enumerate([(*row_bands[0], "No tumor"), (*row_bands[1], "Meningioma")]):
        cb = bands((a[y0:y1] < 245).any(axis=0))
        assert len(cb) == 2, "unexpected layout in pairs_most_similar.png"
        for j, (x0, x1, title) in enumerate([(*cb[0], "Test image"), (*cb[1], "Training image")]):
            axx = ax[2 * k + j]
            axx.imshow(im.crop((x0, y0, x1, y1)), cmap="gray", vmin=0, vmax=255)
            axx.axis("off")
            axx.set_title(title, fontsize=8)
        ax[2 * k].text(1.0, -0.06, f"{label} (pixel correlation 1.00)", transform=ax[2 * k].transAxes,
                       ha="center", va="top", fontsize=8)
    plt.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.12, wspace=0.06)
    plt.savefig(f"{R}/fig1_twin_pairs.png", dpi=300)
    print("saved fig1")
