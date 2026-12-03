"""Report: does the model need the brain interior, or can the image border carry the class? GPU needed.
  --experiment train_on_masked : train a NEW model on border-only or centre-only images
  --experiment test_masked     : train the normal model, then blank parts of the TEST images
Outputs: results/masked_{border_only,center_only}_seed{N}.csv, results/masked_examples.png
         results/trained_full_tested_masked_by_seed.csv, results/trained_full_tested_masked_summary.csv"""
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from common import CLASSES, base_parser, index_dataset, load_gray, per_class_recall
from train_utils import get_device, predict_proba, train_model

p = base_parser(__doc__)
p.add_argument("--experiment", choices=["train_on_masked", "test_masked"], required=True)
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
p.add_argument("--epochs", type=int, default=5)
p.add_argument("--size", type=int, default=224)
p.add_argument("--margin", type=int, default=28, help="border width in pixels (at --size)")
p.add_argument("--no-pretrained", action="store_true")
args = p.parse_args()
M = args.margin


def variant(X, kind):
    """border_only: centre set to black. center_only: border set to black."""
    if kind == "border_only":
        X = X.clone()
        X[:, M:-M, M:-M] = 0
        return X
    if kind == "center_only":
        Z = torch.zeros_like(X)
        Z[:, M:-M, M:-M] = X[:, M:-M, M:-M]
        return Z
    return X


dev = get_device()
tr, te = index_dataset(args.data_root, ["Training"]), index_dataset(args.data_root, ["Testing"])
X_tr0, X_te0 = torch.from_numpy(load_gray(tr.path, args.size)), torch.from_numpy(load_gray(te.path, args.size))
y_tr, y_te = torch.tensor(tr.label.values), te.label.values
pre = not args.no_pretrained

if args.experiment == "train_on_masked":
    for kind in ["border_only", "center_only"]:
        Xa, Xb = variant(X_tr0, kind), variant(X_te0, kind)
        for seed in args.seeds:
            idx_tr, _ = train_test_split(np.arange(len(y_tr)), test_size=0.1, stratify=y_tr.numpy(), random_state=seed)
            model = train_model(Xa, y_tr, idx_tr, seed, dev, epochs=args.epochs, pretrained=pre)
            prob = predict_proba(model, Xb, dev)
            out = te[["split", "class", "file", "label"]].copy()
            out[[f"p_{c}" for c in CLASSES]] = prob
            out["pred"] = prob.argmax(1)
            out.to_csv(f"{args.results}/masked_{kind}_seed{seed}.csv", index=False)
            rec = per_class_recall(out.label.values, out.pred.values)
            print(f"{kind} seed {seed}: TEST acc {(out.pred == out.label).mean():.4f}",
                  {k: round(v, 3) for k, v in rec.items()})
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 4, figsize=(8, 6))
    for j in range(4):
        i = int(np.where(y_te == j)[0][0])
        for r, kind in enumerate(["full", "border_only", "center_only"]):
            ax[r, j].imshow(variant(X_te0, kind)[i], cmap="gray")
            ax[r, j].axis("off")
            ax[r, j].set_title(f"{CLASSES[j]}\n{kind}", fontsize=7)
    plt.tight_layout()
    plt.savefig(f"{args.results}/masked_examples.png", dpi=120)
else:
    rows = []
    for seed in args.seeds:
        idx_tr, _ = train_test_split(np.arange(len(y_tr)), test_size=0.1, stratify=y_tr.numpy(), random_state=seed)
        model = train_model(X_tr0, y_tr, idx_tr, seed, dev, epochs=args.epochs, pretrained=pre)
        # 'border_blanked' = only the centre is shown; 'center_blanked' = only the border is shown
        for name, Xv in [("full", X_te0), ("border_blanked", variant(X_te0, "center_only")),
                         ("center_blanked", variant(X_te0, "border_only"))]:
            pred = predict_proba(model, Xv, dev).argmax(1)
            rec = per_class_recall(y_te, pred)
            rows.append(dict(seed=seed, test_input=name, acc=float((pred == y_te).mean()),
                             **{f"rec_{c}": v for c, v in rec.items()}))
            print(f"seed {seed} | {name:15s} | acc {rows[-1]['acc']:.4f}")
    r = pd.DataFrame(rows)
    r.to_csv(f"{args.results}/trained_full_tested_masked_by_seed.csv", index=False)
    summary = r.drop(columns="seed").groupby("test_input").agg(["mean", "std"]).round(3)
    summary.to_csv(f"{args.results}/trained_full_tested_masked_summary.csv")
    print(summary)
