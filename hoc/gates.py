import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .utils import logit

# dist = distances in the first encoder's space, dist2 = in the second encoder's space
EV_COLS = {"conf": ["maxlogit", "entropy"], "dist": ["knn", "maha"], "dist2": ["knn2", "maha2"],
           "text": ["text"], "trans": ["trans"],
           # single scores, for ablations
           "knn": ["knn"], "maha": ["maha"], "knn2": ["knn2"], "maha2": ["maha2"]}


def select(feats, evidence):
    cols = [c for e in evidence for c in EV_COLS[e]]
    return np.stack([feats[c] for c in cols], axis=1)


class Gate:
    """Logistic regression on a short vector of novelty scores. Positive class = novel."""

    def __init__(self, evidence, C=1.0):
        self.evidence, self.C = tuple(evidence), C

    def fit(self, F, y):
        F = np.nan_to_num(np.asarray(F, dtype=np.float64))
        y = np.asarray(y)
        self.train_prior = float(np.clip(y.mean(), 1e-3, 1 - 1e-3))
        self.const = len(np.unique(y)) < 2
        if not self.const:
            self.sc = StandardScaler().fit(F)
            self.lr = LogisticRegression(C=self.C, max_iter=2000).fit(self.sc.transform(F), y)
        return self

    def logit(self, F):
        if self.const:
            return np.full(len(F), logit(self.train_prior))
        return self.lr.decision_function(self.sc.transform(np.nan_to_num(np.asarray(F, dtype=np.float64))))


def cv_report(parts, evidence, C, prior, masks=None):
    """Leave-one-fold-out check of a gate on classes it was not trained on.

    parts: one (feats, y) pair per fold. masks (optional): one bool array per fold selecting the rows
    that count for scoring (used to keep external images out of the score, so the far gate is scored
    only on images drawn from the competition data).
    Returns (mean AUROC, accuracy at the test prior `prior` after the logit shift)."""
    from sklearn.metrics import roc_auc_score
    aucs, tpr, tnr = [], [], []
    for i in range(len(parts)):
        rest = [p for j, p in enumerate(parts) if j != i]
        if not rest:
            continue
        g = Gate(evidence, C).fit(np.vstack([select(f, evidence) for f, _ in rest]),
                                  np.concatenate([y for _, y in rest]))
        Fi, yi = select(parts[i][0], evidence), np.asarray(parts[i][1])
        if masks is not None:
            Fi, yi = Fi[masks[i]], yi[masks[i]]
        if len(np.unique(yi)) < 2:
            continue
        lg = g.logit(Fi) + logit(prior) - logit(g.train_prior)
        aucs.append(roc_auc_score(yi, lg))
        tpr.append(np.mean(lg[yi == 1] > 0))
        tnr.append(np.mean(lg[yi == 0] <= 0))
    if not aucs:
        return float("nan"), float("nan")
    return float(np.mean(aucs)), float(prior * np.mean(tpr) + (1 - prior) * np.mean(tnr))
