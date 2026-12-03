"""Report: how sensitive is the embedding-twin result to the cut-off? CPU, seconds, no data or GPU needed.
Reads results/embedding_nn_test_vs_train.csv (made by script 09), results/test_preds_seed*.csv.
Output: results/embedding_threshold_sweep.csv"""
import numpy as np
import pandas as pd

from common import CLASSES, base_parser
from dup_utils import analyse_predictions

p = base_parser(__doc__)
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
p.add_argument("--thresholds", type=float, nargs="+", default=[0.93, 0.95, 0.97, 0.98, 0.99, 0.995])
args = p.parse_args()

nn = pd.read_csv(f"{args.results}/embedding_nn_test_vs_train.csv")
files = [(s, f"{args.results}/test_preds_seed{s}.csv") for s in args.seeds]
has_hash = nn.phash_distance.notna().all()
rows = []
for t in args.thresholds:
    flag = (nn.cosine >= t).values
    row = {"cutoff": t, "n_flagged": int(flag.sum()), "share_flagged": round(float(flag.mean()), 3)}
    for c in CLASSES:
        row[f"flagged_{c}"] = int(((nn.test_class == c).values & flag).sum())
    if has_hash:
        h2, h0 = (nn.phash_distance <= 2).values, (nn.phash_distance == 0).values
        row.update(both_with_hash_le2=int((flag & h2).sum()), embedding_only=int((flag & ~h2).sum()),
                   hash_le2_missed=int((~flag & h2).sum()), flagged_among_hash_d0=int((flag & h0).sum()))
    r = analyse_predictions(files, nn, t)
    for name, short in [("2_no_embedding_twins", "no_twins"), ("3_embedding_twins_only", "twins_only")]:
        sub = r[r.subset == name]
        row[f"n_{short}"] = int(sub.n.iloc[0])
        row[f"acc_{short}"] = round(float(sub.acc.mean()), 3)
        row[f"acc_{short}_std"] = round(float(sub.acc.std()), 3)
        if short == "no_twins":
            for c in CLASSES:
                row[f"recall_{c}_no_twins"] = round(float(sub[f"rec_{c}"].mean()), 3)
    rows.append(row)
out = pd.DataFrame(rows)
out.to_csv(f"{args.results}/embedding_threshold_sweep.csv", index=False)
pd.set_option("display.width", 300)
pd.set_option("display.max_columns", 40)
print(out.T.to_string(header=[f"{t}" for t in out.cutoff]))
print("\nWARNING: images left after removing twins are not a random sample; a subset that is small "
      "or missing a class (NaN recall) says little about leakage.")
