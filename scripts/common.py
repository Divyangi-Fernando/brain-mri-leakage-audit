"""Shared helpers. No torch import here, so the CPU-only scripts stay light."""
import argparse
import os

import numpy as np
import pandas as pd
from PIL import Image

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
IMG_EXT = (".jpg", ".jpeg", ".png")
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _make_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def base_parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--data-root", default="data",
                   help="folder that directly contains Training/ and Testing/")
    p.add_argument("--results", default="results", type=_make_dir, help="folder for output files (created if missing)")
    return p


def index_dataset(data_root, splits=("Training", "Testing")):
    """One row per image: split, class, file, label, path (sorted, so runs are repeatable)."""
    rows = []
    for split in splits:
        for ci, c in enumerate(CLASSES):
            folder = os.path.join(data_root, split, c)
            for f in sorted(os.listdir(folder)):
                if f.lower().endswith(IMG_EXT):
                    rows.append((split, c, f, ci, os.path.join(folder, f)))
    return pd.DataFrame(rows, columns=["split", "class", "file", "label", "path"])


def load_gray(paths, size=224):
    """Greyscale, resized to size x size, as a uint8 array [N, size, size]."""
    out = np.empty((len(paths), size, size), dtype=np.uint8)
    for i, p in enumerate(paths):
        with Image.open(p) as im:
            out[i] = np.asarray(im.convert("L").resize((size, size), Image.BILINEAR), dtype=np.uint8)
    return out


def phash_ints(paths):
    """64-bit perceptual hash of each image, stored as uint64."""
    import imagehash
    hs = []
    for p in paths:
        with Image.open(p) as im:
            hs.append(int(str(imagehash.phash(im.convert("L"))), 16))
    return np.array(hs, dtype=np.uint64)


def hamming_to_all(h, arr):
    """Hamming distance between one hash h and every hash in arr."""
    x = np.bitwise_xor(arr, h).view(np.uint8).reshape(-1, 8)
    return POPCOUNT[x].sum(axis=1)


def near_duplicate_groups(h, threshold=2, chunk=256):
    """Link images whose hashes differ by <= threshold bits; return a group id per image."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(h)
    ei, ej = [], []
    for s in range(0, n, chunk):
        x = np.bitwise_xor(h[s:s + chunk, None], h[None, :])
        d = POPCOUNT[x.view(np.uint8).reshape(x.shape[0], n, 8)].sum(axis=2)
        a, b = np.where(d <= threshold)
        keep = (a + s) < b
        ei.append(a[keep] + s)
        ej.append(b[keep])
    ei, ej = np.concatenate(ei), np.concatenate(ej)
    graph = coo_matrix((np.ones(len(ei)), (ei, ej)), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def per_class_recall(label, pred):
    return {c: float((pred[label == i] == i).mean()) for i, c in enumerate(CLASSES)}
