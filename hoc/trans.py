"""Transductive score: cross-fitted train-versus-unlabeled discriminator (density ratio)."""
import numpy as np

from .linear import LinearHead
from .scores import conf_scores  # noqa: F401  (re-export convenience)


def _auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def crossfit_density_ratio(Xref, Xunl, Xother=None, k=5, l2=1e-2, max_ref=8000, seed=0):
    """log p_unl(x) / p_ref(x) estimated by a balanced logistic discriminator.
    Scores for Xunl are out-of-fold, so memorising the unlabeled set cannot inflate them.
    Xother (optional) is scored by the average of the k fold models.
    Returns (scores_unl, scores_other_or_None, cross-fitted AUC of reference vs unlabeled)."""
    rng = np.random.default_rng(seed)
    if len(Xref) > max_ref:
        Xref = Xref[rng.choice(len(Xref), max_ref, replace=False)]
    nr, nu = len(Xref), len(Xunl)
    k = max(2, min(k, nu // 2, nr // 2))
    fr, fu = rng.permutation(nr) % k, rng.permutation(nu) % k
    s_unl, s_ref = np.zeros(nu), np.zeros(nr)
    s_oth = None if Xother is None else np.zeros(len(Xother))
    for f in range(k):
        A, B = Xref[fr != f], Xunl[fu != f]
        X = np.vstack([A, B])
        y = np.r_[np.zeros(len(A), int), np.ones(len(B), int)]
        w = np.r_[np.full(len(A), 0.5 / len(A)), np.full(len(B), 0.5 / len(B))]
        h = LinearHead(l2, max_iter=60).fit(X, y, 2, sample_weight=w)

        def sc(Z):
            L = h.logits(Z)
            return L[:, 1] - L[:, 0]

        s_unl[fu == f] = sc(Xunl[fu == f])
        s_ref[fr == f] = sc(Xref[fr == f])
        if s_oth is not None:
            s_oth += sc(Xother) / k
    auc = _auc(np.r_[np.zeros(nr), np.ones(nu)], np.r_[s_ref, s_unl])
    return s_unl, s_oth, auc
