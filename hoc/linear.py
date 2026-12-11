"""Multinomial logistic regression in pure numpy/scipy (L-BFGS, analytic gradient)."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


def lbfgs_fit(Z, y, n_classes, l2, sample_weight=None, init=None, max_iter=100):
    Z = np.asarray(Z, dtype=np.float64)
    n, d = Z.shape
    y = np.asarray(y, dtype=np.int64)
    w = np.ones(n) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    w = w / w.sum()
    Y = np.zeros((n, n_classes))
    Y[np.arange(n), y] = 1.0

    def fun(theta):
        W = theta[: d * n_classes].reshape(d, n_classes)
        b = theta[d * n_classes:]
        L = Z @ W + b
        lse = logsumexp(L, axis=1)
        loss = -(w * (L[np.arange(n), y] - lse)).sum() + l2 * (W ** 2).sum()
        P = np.exp(L - lse[:, None])
        G = (P - Y) * w[:, None]
        gW = Z.T @ G + 2 * l2 * W
        gb = G.sum(0)
        return loss, np.concatenate([gW.ravel(), gb])

    theta0 = np.zeros(d * n_classes + n_classes) if init is None else np.concatenate(
        [np.asarray(init[0]).ravel(), np.asarray(init[1])])
    res = minimize(fun, theta0, jac=True, method="L-BFGS-B",
                   options={"maxiter": max_iter, "maxcor": 20, "ftol": 1e-10, "gtol": 1e-7})
    th = res.x
    return th[: d * n_classes].reshape(d, n_classes), th[d * n_classes:]


class LinearHead:
    """Softmax regression on standardised features."""

    def __init__(self, l2=1e-3, max_iter=100):
        self.l2, self.max_iter = l2, max_iter

    def fit(self, X, y, n_classes, sample_weight=None):
        X = np.asarray(X, dtype=np.float32)
        self.mu = X.mean(0)
        sd = X.std(0)
        self.sd = np.maximum(sd, 0.05 * sd.mean() + 1e-8)
        self.n_classes = n_classes
        self.W, self.b = lbfgs_fit((X - self.mu) / self.sd, y, n_classes, self.l2,
                                   sample_weight, max_iter=self.max_iter)
        return self

    def logits(self, X):
        X = np.asarray(X, dtype=np.float32)
        return ((X - self.mu) / self.sd) @ self.W + self.b
