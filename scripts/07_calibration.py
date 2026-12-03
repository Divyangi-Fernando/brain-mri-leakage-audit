"""Report: is the model overconfident? CPU, seconds. Reads saved predictions (no retraining).
Outputs: results/calibration_by_seed.csv, results/calibration_summary.csv, results/reliability.png"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import CLASSES, base_parser

p = base_parser(__doc__)
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
args = p.parse_args()
PC = [f"p_{c}" for c in CLASSES]
nd = pd.read_csv(f"{args.results}/near_dup_test_vs_train.csv").rename(
    columns={"test_class": "class", "test_file": "file"})


def ece(conf, ok, bins=10):
    """Expected calibration error with equal-width confidence bins."""
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return e


rows, allconf, allok = [], [], []
for s in args.seeds:
    pr = pd.read_csv(f"{args.results}/test_preds_seed{s}.csv")
    m = pr.merge(nd[["class", "file", "phash_distance"]], on=["class", "file"], how="left")
    assert m.phash_distance.notna().all(), "unmatched rows"
    P = m[PC].values
    conf, ok = P.max(1), P.argmax(1) == m.label.values
    allconf.append(conf)
    allok.append(ok)
    for name, mask in [("all", np.ones(len(m), bool)),
                       ("strict_twins", (m.phash_distance == 0).values),
                       ("no_strict_twins", (m.phash_distance > 0).values)]:
        wrong = mask & ~ok
        rows.append(dict(seed=s, subset=name, n=int(mask.sum()), acc=ok[mask].mean(),
                         mean_conf=conf[mask].mean(), ece=ece(conf[mask], ok[mask]),
                         conf_when_wrong=conf[wrong].mean() if wrong.any() else np.nan))
r = pd.DataFrame(rows)
r.to_csv(f"{args.results}/calibration_by_seed.csv", index=False)
summary = r.drop(columns="seed").groupby("subset").agg(["mean", "std"]).round(3)
summary.to_csv(f"{args.results}/calibration_summary.csv")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print(summary.T)

conf, ok = np.concatenate(allconf), np.concatenate(allok)
edges = np.linspace(0, 1, 11)
xs, ys, ns = [], [], []
for lo, hi in zip(edges[:-1], edges[1:]):
    mk = (conf > lo) & (conf <= hi)
    if mk.sum() >= 10:
        xs.append(conf[mk].mean())
        ys.append(ok[mk].mean())
        ns.append(int(mk.sum()))
plt.figure(figsize=(4.5, 4.5))
plt.plot([0, 1], [0, 1], "--", color="gray")
plt.plot(xs, ys, "o-")
plt.xlabel("model confidence")
plt.ylabel("fraction correct")
plt.title("Reliability (3 seeds pooled, shipped test)")
plt.tight_layout()
plt.savefig(f"{args.results}/reliability.png", dpi=120)
print("bin sizes:", ns)
