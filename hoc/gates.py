import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .utils import logit

EV_COLS = {"conf": ["maxlogit", "entropy"], "dist": ["knn", "maha"], "text": ["text"], "trans": ["trans"]}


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
