"""Novelty scores computed from cached embeddings: confidence, kNN distance, relative Mahalanobis."""
import numpy as np
from scipy.special import logsumexp


def conf_scores(logits):
    lse = logsumexp(logits, axis=1)
    lp = logits - lse[:, None]
    return logits.max(1), -(np.exp(lp) * lp).sum(1)  # max logit, entropy


def _precision(C, shrink):
    n, D = C.shape
    cov = C.T @ C / n
    cov[np.diag_indices(D)] += shrink * np.trace(cov) / D + 1e-10
    return np.linalg.inv(cov)


class DistRef:
    """Distance-based novelty scores relative to a reference set with class labels."""

    def __init__(self, X, y, k=5, shrink=0.05):
        X = np.asarray(X, dtype=np.float32)
        self.Xr, self.k = X, k
        y = np.asarray(y)
        classes = np.unique(y)
        X64 = X.astype(np.float64)
        self.mu = np.stack([X64[y == c].mean(0) for c in classes])
        cen = X64 - self.mu[np.searchsorted(classes, y)]
        self.P = _precision(cen, shrink)
        self.mu0 = X64.mean(0)
        self.P0 = _precision(X64 - self.mu0, shrink)
        self.muP = self.mu @ self.P
        self.muPmu = (self.muP * self.mu).sum(1)

    def maha(self, Q):
        """Relative Mahalanobis (Ren et al. 2021): min class distance minus background distance."""
        Q = np.asarray(Q, dtype=np.float64)
        QP = Q @ self.P
        d = (QP * Q).sum(1)[:, None] - 2 * QP @ self.mu.T + self.muPmu[None, :]
        D0 = Q - self.mu0
        return d.min(1) - ((D0 @ self.P0) * D0).sum(1)

    def knn(self, Q, chunk=2048):
        """Cosine distance to the k-th nearest reference embedding."""
        Q = np.asarray(Q, dtype=np.float32)
        k = min(self.k, len(self.Xr))
        out = np.empty(len(Q))
        for i in range(0, len(Q), chunk):
            s = Q[i:i + chunk] @ self.Xr.T
            out[i:i + chunk] = 1.0 - np.partition(s, -k, axis=1)[:, -k]
        return out
