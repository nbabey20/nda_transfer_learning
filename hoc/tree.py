"""Tree-factorised output layer (equations 1-4 of the proposal)."""
import numpy as np


def compose_tree(p, pi0, nu, q, parent, routing="soft"):
    """p (n,S) superclass probs over the seen superclasses; pi0 (n,) far-novelty prob;
    nu (n,S) near-novelty prob per superclass; q (n,K) child distribution of each superclass
    (zeros outside the children). Returns P_super (n,S+1) and P_sub (n,K+1); last column = novel."""
    n, S = p.shape
    Ps = np.concatenate([(1 - pi0)[:, None] * p, pi0[:, None]], axis=1)
    if routing == "soft":
        w = Ps[:, :S]
    elif routing == "hard":
        ch = Ps.argmax(1)
        w = np.zeros((n, S))
        m = ch < S
        w[np.where(m)[0], ch[m]] = 1.0
    else:
        raise ValueError(routing)
    known = w[:, parent] * (1 - nu[:, parent]) * q
    novel = 1.0 - known.sum(1)
    return Ps, np.concatenate([known, novel[:, None]], axis=1)


def compose_concat(p, pi0, nu, qflat):
    """Ablation: flat subclass distribution (which saw the superclass probs as input) is scaled
    by the probability of being neither far-novel nor near-novel."""
    n, S = p.shape
    Ps = np.concatenate([(1 - pi0)[:, None] * p, pi0[:, None]], axis=1)
    nubar = (p * nu).sum(1)
    known = (1 - pi0)[:, None] * (1 - nubar)[:, None] * qflat
    novel = 1.0 - known.sum(1)
    return Ps, np.concatenate([known, novel[:, None]], axis=1)


def mix_uniform(P, valid, eps):
    """(1-eps) P + eps * uniform over the valid outputs, so no valid label has zero probability."""
    if eps <= 0:
        return P
    u = valid.astype(float) / valid.sum()
    return (1 - eps) * P + eps * u[None, :]
