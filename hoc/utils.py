import numpy as np
from scipy.special import logsumexp, expit


def softmax(z, axis=1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def sigmoid(x):
    return expit(x)


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p) - np.log1p(-p)


def display_name(name: str) -> str:
    """Canonical text form of a class name (used for text prompts and vocab matching)."""
    return str(name).replace("_", " ").strip().lower()


__all__ = ["softmax", "sigmoid", "logit", "logsumexp", "display_name"]
