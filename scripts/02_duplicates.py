"""Report: exact duplicates and near-duplicate 'twins' between Training and Testing.
CPU only, a few minutes. Needs: pip install imagehash
Outputs: results/exact_duplicate_groups.csv, results/near_dup_test_vs_train.csv"""
import hashlib

import numpy as np
import pandas as pd

from common import base_parser, hamming_to_all, index_dataset, phash_ints

args = base_parser(__doc__).parse_args()
df = index_dataset(args.data_root)

# 1. byte-identical files
df["md5"] = [hashlib.md5(open(p, "rb").read()).hexdigest() for p in df.path]
dup = df[df.duplicated("md5", keep=False)].copy()
dup["group"] = dup.groupby("md5").ngroup()
dup[["group", "split", "class", "file"]].to_csv(f"{args.results}/exact_duplicate_groups.csv", index=False)
g = dup.groupby("group")
print("exact duplicate groups:", g.ngroups, "| extra copies:", len(dup) - g.ngroups)
print("  within one class:", int((g["class"].nunique() == 1).sum()),
      "| spanning Training and Testing:", int((g["split"].nunique() > 1).sum()))

# 2. perceptual-hash twins: nearest Training image for every Testing image
tr, te = df[df.split == "Training"].reset_index(drop=True), df[df.split == "Testing"].reset_index(drop=True)
h_tr, h_te = phash_ints(tr.path), phash_ints(te.path)
rows = []
for i in range(len(te)):
    d = hamming_to_all(h_te[i], h_tr)
    j = int(d.argmin())
    rows.append((te["class"][i], te.file[i], tr["class"][j], tr.file[j], int(d[j])))
nd = pd.DataFrame(rows, columns=["test_class", "test_file", "train_class", "train_file", "phash_distance"])
nd.to_csv(f"{args.results}/near_dup_test_vs_train.csv", index=False)
for t in [0, 2, 4, 6, 8, 10]:
    print(f"Test images with a Training image within distance <= {t}: {(nd.phash_distance <= t).sum()} of {len(nd)}")
