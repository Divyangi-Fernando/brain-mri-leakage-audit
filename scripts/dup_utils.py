"""Helpers for the embedding-based duplicate check. Pure numpy/pandas/PIL (no torch)."""
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance

from common import CLASSES


def synth_copy(arr, rng):
    """A made-up 'copy' of an image: rescaled, shifted, rotated, contrast/brightness changed."""
    im = Image.fromarray(arr)
    w = im.size[0]
    n = max(8, int(round(w * rng.uniform(0.9, 1.1))))
    canvas = Image.new("L", (w, w), 0)
    canvas.paste(im.resize((n, n), Image.BILINEAR), ((w - n) // 2, (w - n) // 2))
    canvas = canvas.rotate(rng.uniform(-15, 15), resample=Image.BILINEAR, fillcolor=0,
                           translate=(rng.uniform(-0.06, 0.06) * w, rng.uniform(-0.06, 0.06) * w))
    canvas = ImageEnhance.Contrast(canvas).enhance(rng.uniform(0.7, 1.4))
    canvas = ImageEnhance.Brightness(canvas).enhance(rng.uniform(0.8, 1.2))
    return np.asarray(canvas, dtype=np.uint8)


def nearest_neighbors(Q, R, chunk=512):
    """For each row of Q, the most similar row of R by cosine (rows must be L2-normalised)."""
    idx, sim = [], []
    for s in range(0, len(Q), chunk):
        S = Q[s:s + chunk] @ R.T
        j = S.argmax(1)
        idx.append(j)
        sim.append(S[np.arange(len(j)), j])
    return np.concatenate(idx), np.concatenate(sim)


GRID = np.round(np.arange(0.80, 0.9951, 0.005), 3)


def threshold_table(nn_sim, test_cls, train_cls):
    """For each cut-off: how many test images are flagged, and how often the flagged pair
    disagrees in class (a proxy for false alarms: the same scan cannot have two classes)."""
    rows = []
    for t in GRID:
        f = nn_sim >= t
        mism = float((test_cls[f] != train_cls[f]).mean()) if f.any() else np.nan
        rows.append(dict(threshold=float(t), n_flagged=int(f.sum()), class_mismatch_rate=mism))
    return pd.DataFrame(rows)


def choose_threshold(sim_synth, table, max_mismatch=0.01, q=5):
    """Rule fixed in advance: at least the q-th percentile of similarity between an image and a
    transformed copy of itself (so most copies are caught), and the smallest such cut-off at which
    flagged pairs disagree in class at most max_mismatch of the time."""
    t_syn = float(np.percentile(sim_synth, q))
    ok = table[(table.threshold >= t_syn) & ((table.class_mismatch_rate <= max_mismatch) | table.class_mismatch_rate.isna())]
    chosen = float(ok.threshold.min()) if len(ok) else float(table.threshold.max())
    return t_syn, chosen


def analyse_predictions(pred_files, nn, threshold):
    """Accuracy with and without embedding twins, from saved predictions (no retraining)."""
    nn = nn.rename(columns={"test_class": "class", "test_file": "file"})
    res = []
    for s, path in pred_files:
        m = pd.read_csv(path).merge(nn[["class", "file", "cosine", "phash_distance"]],
                                    on=["class", "file"], how="left")
        assert m.cosine.notna().all(), "unmatched test images"
        m["correct"] = m.pred == m.label
        tw = m.cosine >= threshold
        hs = m.phash_distance <= 2
        subsets = {"1_all_test": np.ones(len(m), bool), "2_no_embedding_twins": ~tw,
                   "3_embedding_twins_only": tw}
        if m.phash_distance.notna().all():
            subsets["4_neither_embedding_nor_hash_twin"] = ~tw & ~hs
        for name, mask in subsets.items():
            sub = m[mask]
            rec = sub.groupby("class").correct.mean().reindex(CLASSES)
            res.append(dict(seed=s, subset=name, n=len(sub), acc=sub.correct.mean(),
                            **{f"rec_{c}": rec[c] for c in CLASSES}))
    return pd.DataFrame(res)


def pairs_figure(path, X_test, X_train, nn, rows, threshold):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(len(rows), 2, figsize=(4.2, 2.1 * len(rows)), squeeze=False)
    for a in ax.ravel():
        a.axis("off")
    for k, i in enumerate(rows):
        r = nn.iloc[i]
        ax[k, 0].imshow(X_test[i], cmap="gray")
        ax[k, 0].set_title(f"Test {r.test_class}\n{r.test_file[:18]}  cos={r.cosine:.3f}", fontsize=6)
        ax[k, 1].imshow(X_train[int(r.train_index)], cmap="gray")
        ax[k, 1].set_title(f"Train {r.train_class}\n{r.train_file[:18]}  hash dist={r.phash_distance}", fontsize=6)
    fig.suptitle(f"Found by embeddings (cos >= {threshold}) but not by hash (dist > 2)", fontsize=7)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()
