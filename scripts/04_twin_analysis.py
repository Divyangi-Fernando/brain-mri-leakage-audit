"""Report: accuracy on the full test set vs. with near-duplicate 'twins' removed. CPU, seconds.
Reads results/test_preds_seed*.csv and results/near_dup_test_vs_train.csv (no retraining needed).
Outputs: results/twin_analysis_by_seed.csv, results/twin_analysis_summary.csv"""
import pandas as pd

from common import CLASSES, base_parser

p = base_parser(__doc__)
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
args = p.parse_args()

nd = pd.read_csv(f"{args.results}/near_dup_test_vs_train.csv").rename(
    columns={"test_class": "class", "test_file": "file"})
res = []
for s in args.seeds:
    pr = pd.read_csv(f"{args.results}/test_preds_seed{s}.csv")
    m = pr.merge(nd[["class", "file", "phash_distance"]], on=["class", "file"], how="left")
    assert m.phash_distance.notna().all(), "some test images have no twin entry"
    m["correct"] = m.pred == m.label
    subsets = {"1_all_test": m.phash_distance >= 0,
               "2_no_strict_twins": m.phash_distance > 0,
               "3_no_twins_dist<=2": m.phash_distance > 2,
               "4_strict_twins_only": m.phash_distance <= 0}
    for name, mask in subsets.items():
        sub = m[mask]
        rec = sub.groupby("class").correct.mean().reindex(CLASSES)
        res.append(dict(seed=s, subset=name, n=len(sub), acc=sub.correct.mean(),
                        **{f"rec_{c}": rec[c] for c in CLASSES}))
r = pd.DataFrame(res)
r.to_csv(f"{args.results}/twin_analysis_by_seed.csv", index=False)
summary = r.drop(columns="seed").groupby("subset").agg(["mean", "std"]).round(3)
summary.to_csv(f"{args.results}/twin_analysis_summary.csv")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print(summary)
