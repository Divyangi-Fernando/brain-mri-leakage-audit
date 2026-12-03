"""Report: random split vs. split that keeps near-duplicate groups together. GPU needed.
All 7,200 images are pooled; images whose perceptual hashes differ by <= --threshold bits are linked
into one group. 'random' ignores groups; 'grouped' puts a whole group on one side.
Outputs: results/pooled_groups_T{threshold}.csv, results/split_{random,grouped}_seed{N}.csv,
         results/split_protocols_by_seed.csv, results/split_protocols_summary.csv"""
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from common import CLASSES, base_parser, index_dataset, load_gray, near_duplicate_groups, phash_ints
from train_utils import get_device, predict_proba, train_model

p = base_parser(__doc__)
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
p.add_argument("--epochs", type=int, default=5)
p.add_argument("--size", type=int, default=224)
p.add_argument("--threshold", type=int, default=2)
p.add_argument("--no-pretrained", action="store_true")
args = p.parse_args()

dev = get_device()
df = index_dataset(args.data_root).rename(columns={"split": "orig_split"})
N = len(df)
y = df.label.values
yt = torch.tensor(y)
X = torch.from_numpy(load_gray(df.path, args.size))
group = near_duplicate_groups(phash_ints(df.path), args.threshold)
df["group"] = group
sizes = pd.Series(group).value_counts()
print("Pooled images:", N, "| groups:", len(sizes), "| images in multi-image groups:", int(sizes[sizes > 1].sum()),
      "| largest group:", int(sizes.max()),
      "| groups with mixed classes:", int((df.groupby("group").label.nunique() > 1).sum()))
df[["orig_split", "class", "file", "label", "group"]].to_csv(
    f"{args.results}/pooled_groups_T{args.threshold}.csv", index=False)

idx = np.arange(N)
res = []
for seed in args.seeds:
    tr_r, te_r = train_test_split(idx, test_size=0.2, stratify=y, random_state=seed)
    tr_g, te_g = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(idx, y, group))
    for name, tr, te in [("random", tr_r, te_r), ("grouped", tr_g, te_g)]:
        twin = np.isin(group[te], group[tr])  # test image has a near-copy in the training side
        model = train_model(X, yt, tr, seed, dev, epochs=args.epochs, pretrained=not args.no_pretrained)
        ok = predict_proba(model, X[te], dev).argmax(1) == y[te]
        side = np.array(["train"] * N)
        side[te] = "test"
        df[["orig_split", "class", "file", "group"]].assign(split=side).to_csv(
            f"{args.results}/split_{name}_seed{seed}.csv", index=False)
        rec = {f"rec_{c}": float(ok[y[te] == i].mean()) for i, c in enumerate(CLASSES)}
        res.append(dict(protocol=name, seed=seed, n_test=len(te), share_with_twin=float(twin.mean()),
                        acc=float(ok.mean()),
                        acc_with_twin=float(ok[twin].mean()) if twin.any() else np.nan,
                        acc_without_twin=float(ok[~twin].mean()), **rec))
        print(f"{name:8s} seed {seed}: acc {ok.mean():.4f} | test images with a twin in train: {twin.mean():.3f}")
r = pd.DataFrame(res)
r.to_csv(f"{args.results}/split_protocols_by_seed.csv", index=False)
summary = r.drop(columns="seed").groupby("protocol").agg(["mean", "std"]).round(3)
summary.to_csv(f"{args.results}/split_protocols_summary.csv")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
print(summary.T)
