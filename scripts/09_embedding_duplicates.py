"""Report: second duplicate detector, based on image embeddings (catches rotated / shifted /
re-contrasted copies that the perceptual hash can miss). GPU helps but is not required (a few minutes on CPU).
Features: ResNet18 (ImageNet weights) penultimate layer, L2-normalised; similarity = cosine.
The cut-off rule is fixed in advance (see dup_utils.choose_threshold) and printed in full, and several
cut-offs are reported so the choice can be checked. Needs results/test_preds_seed*.csv.
Outputs: results/embedding_nn_test_vs_train.csv, results/embedding_threshold_report.json,
         results/embedding_twin_analysis_by_seed.csv, results/embedding_twin_analysis_summary.csv,
         results/embedding_only_examples.png"""
import json
import os

import numpy as np
import pandas as pd
import torch
import torchvision

from common import base_parser, index_dataset, load_gray
from dup_utils import analyse_predictions, choose_threshold, nearest_neighbors, pairs_figure, synth_copy, threshold_table
from train_utils import get_device, prep

p = base_parser(__doc__)
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
p.add_argument("--size", type=int, default=224)
p.add_argument("--n-synth", type=int, default=500)
p.add_argument("--threshold", type=float, default=None, help="override the automatic cut-off rule")
p.add_argument("--no-pretrained", action="store_true")
args = p.parse_args()

dev = get_device()
tr, te = index_dataset(args.data_root, ["Training"]), index_dataset(args.data_root, ["Testing"])
X_tr, X_te = load_gray(tr.path, args.size), load_gray(te.path, args.size)

model = torchvision.models.resnet18(weights=None if args.no_pretrained else "IMAGENET1K_V1")
model.fc = torch.nn.Identity()
model = model.to(dev).eval()


@torch.no_grad()
def embed(X, bs=128):
    out = [model(prep(torch.from_numpy(X[i:i + bs]), dev)).cpu().numpy() for i in range(0, len(X), bs)]
    E = np.concatenate(out)
    return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)


E_tr, E_te = embed(X_tr), embed(X_te)
print("Embeddings:", E_tr.shape, E_te.shape)

# 1. what does a copy look like? Make transformed copies of random Training images.
rng = np.random.default_rng(0)
pick = rng.choice(len(X_tr), size=min(args.n_synth, len(X_tr)), replace=False)
E_syn = embed(np.stack([synth_copy(X_tr[i], rng) for i in pick]))
sim_synth = (E_syn * E_tr[pick]).sum(1)
print("Similarity between an image and its transformed copy: min %.3f | 5th pct %.3f | median %.3f"
      % (sim_synth.min(), np.percentile(sim_synth, 5), np.median(sim_synth)))

# 2. nearest Training image for every Testing image
j, sim = nearest_neighbors(E_te, E_tr)
nn = pd.DataFrame({"test_class": te["class"], "test_file": te.file, "train_class": tr["class"].values[j],
                   "train_file": tr.file.values[j], "train_index": j, "cosine": sim})
hash_file = f"{args.results}/near_dup_test_vs_train.csv"
if os.path.exists(hash_file):
    hd = pd.read_csv(hash_file)[["test_class", "test_file", "phash_distance"]]
    nn = nn.merge(hd, on=["test_class", "test_file"], how="left")
else:
    nn["phash_distance"] = np.nan
    print("NOTE: near_dup_test_vs_train.csv not found; hash comparison skipped.")
nn.drop(columns="train_index").to_csv(f"{args.results}/embedding_nn_test_vs_train.csv", index=False)

# 3. cut-off
table = threshold_table(sim, te["class"].values, tr["class"].values[j])
t_syn, t_auto = choose_threshold(sim_synth, table)
t = args.threshold if args.threshold is not None else t_auto
print(table.to_string(index=False))
print(f"copy-similarity 5th percentile = {t_syn:.3f} | automatic cut-off = {t_auto:.3f} | USED = {t:.3f}")

flag = sim >= t
hs = nn.phash_distance <= 2
overlap = {"cutoff_used": t, "n_test": int(len(te)), "n_embedding_twins": int(flag.sum()),
           "n_hash_twins_dist_le_2": int(hs.sum()) if nn.phash_distance.notna().all() else None,
           "both": int((flag & hs).sum()) if nn.phash_distance.notna().all() else None,
           "embedding_only": int((flag & ~hs).sum()) if nn.phash_distance.notna().all() else None,
           "hash_only": int((~flag & hs).sum()) if nn.phash_distance.notna().all() else None}
print(overlap)
json.dump({"copy_similarity_quantiles": {str(q): float(np.percentile(sim_synth, q)) for q in [0, 1, 5, 25, 50]},
           "threshold_table": table.to_dict(orient="records"), "cutoff_5th_pct_copies": t_syn,
           "cutoff_automatic": t_auto, "cutoff_used": t, "overlap": overlap},
          open(f"{args.results}/embedding_threshold_report.json", "w"), indent=1)

# 4. does accuracy change when embedding twins are removed? (saved predictions, no retraining)
files = [(s, f"{args.results}/test_preds_seed{s}.csv") for s in args.seeds]
r = analyse_predictions(files, nn, t)
r.to_csv(f"{args.results}/embedding_twin_analysis_by_seed.csv", index=False)
summary = r.drop(columns="seed").groupby("subset").agg(["mean", "std"]).round(3)
summary.to_csv(f"{args.results}/embedding_twin_analysis_summary.csv")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print(summary)

# 5. pictures to check by eye: found by embeddings but NOT by the hash
if nn.phash_distance.notna().all():
    cand = nn[flag & (nn.phash_distance > 2)].sort_values("cosine", ascending=False)
    if len(cand):
        chosen = list(cand.index[:4]) + list(cand.index[-4:])
        pairs_figure(f"{args.results}/embedding_only_examples.png", X_te, X_tr, nn, list(dict.fromkeys(chosen)), round(t, 3))
        print("saved embedding_only_examples.png (top 4 and the 4 closest to the cut-off)")
