import numpy as np


def split_subclasses(parent, n_folds, rng, kept):
    """Assign every kept subclass to a hold-out fold, stratified by superclass.
    Guarantees >= 2 subclasses remain per superclass in every fold."""
    fold = -np.ones(len(parent), dtype=int)
    for s in np.unique(parent):
        ks = np.where((parent == s) & kept)[0]
        rng.shuffle(ks)
        for i, k in enumerate(ks):
            fold[k] = i % n_folds
        for f in range(n_folds):
            left = int(((fold != f) & (parent == s) & kept).sum())
            if left < 2:
                raise ValueError(
                    f"superclass {s} has {len(ks)} usable subclasses; with {n_folds} folds only "
                    f"{left} remain after hold-out. Lower n_inner/n_outer.")
    return fold


def val_split(y_sub, rows, frac, rng):
    """Hold out `frac` of the images of every subclass present in `rows` (bool mask)."""
    val = np.zeros(len(y_sub), dtype=bool)
    for k in np.unique(y_sub[rows]):
        ii = np.where(rows & (y_sub == k))[0]
        nv = int(round(frac * len(ii)))
        if nv >= len(ii):
            nv = len(ii) - 1
        if nv > 0:
            val[rng.choice(ii, nv, replace=False)] = True
    return val


def match_counts(n_neg, n_pos, prior):
    """Largest (n_neg, n_pos) subsample with pos/(pos+neg) == prior."""
    if n_pos / max(n_pos + n_neg, 1) > prior:
        return n_neg, min(n_pos, int(round(n_neg * prior / (1 - prior))))
    return min(n_neg, int(round(n_pos * (1 - prior) / prior))), n_pos
