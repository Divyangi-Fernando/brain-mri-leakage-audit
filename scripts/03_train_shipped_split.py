"""Report: baseline ResNet18 on the dataset's own Training/Testing split, 3 seeds. GPU needed.
Outputs: results/test_preds_seed{N}.csv (one row per test image, with class probabilities)"""
import numpy as np
import torch
from sklearn.model_selection import train_test_split

from common import CLASSES, base_parser, index_dataset, load_gray, per_class_recall
from train_utils import get_device, predict_proba, train_model

p = base_parser(__doc__)
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
p.add_argument("--epochs", type=int, default=5)
p.add_argument("--size", type=int, default=224)
p.add_argument("--no-pretrained", action="store_true")
args = p.parse_args()

dev = get_device()
tr, te = index_dataset(args.data_root, ["Training"]), index_dataset(args.data_root, ["Testing"])
X_tr, X_te = torch.from_numpy(load_gray(tr.path, args.size)), torch.from_numpy(load_gray(te.path, args.size))
y_tr = torch.tensor(tr.label.values)
print("Train", tuple(X_tr.shape), "Test", tuple(X_te.shape))

for seed in args.seeds:
    # 10% of Training is held out only to watch training; the test set is never used for any choice
    idx_tr, idx_val = train_test_split(np.arange(len(y_tr)), test_size=0.1,
                                       stratify=y_tr.numpy(), random_state=seed)
    model = train_model(X_tr, y_tr, idx_tr, seed, dev, epochs=args.epochs,
                        pretrained=not args.no_pretrained, val_idx=idx_val, tag=f"seed {seed}")
    prob = predict_proba(model, X_te, dev)
    out = te[["split", "class", "file", "label"]].copy()
    out[[f"p_{c}" for c in CLASSES]] = prob
    out["pred"] = prob.argmax(1)
    out.to_csv(f"{args.results}/test_preds_seed{seed}.csv", index=False)
    rec = per_class_recall(out.label.values, out.pred.values)
    print(f"seed {seed} TEST accuracy: {(out.pred == out.label).mean():.4f}", {k: round(v, 3) for k, v in rec.items()})
