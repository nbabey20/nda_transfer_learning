import numpy as np

from .linear import LinearHead, lbfgs_fit
from .utils import softmax


def class_weights(y, balanced):
    """Per-sample weights that give every class the same total weight (None = plain mean)."""
    if not balanced:
        return None
    counts = np.bincount(y)
    return 1.0 / counts[y]


class Heads:
    """Superclass head over the active superclasses plus one softmax head per superclass,
    trained only on the images of that superclass (so q(k|x) is a distribution over children)."""

    def __init__(self, data, active, l2, balanced=False):
        self.active = list(active)
        self.parent = data.parent
        self.K = data.K
        rows = np.isin(data.y_super, self.active)
        X, ys, yb = data.X[rows], data.y_super[rows], data.y_sub[rows]
        self.sup_map = {s: i for i, s in enumerate(self.active)}
        ysl = np.array([self.sup_map[s] for s in ys])
        self.super_head = LinearHead(l2).fit(X, ysl, len(self.active), class_weights(ysl, balanced))
        self.kids, self.sub_heads = {}, {}
        for s in self.active:
            kids = np.where((data.parent == s) & data.kept)[0]
            self.kids[s] = kids
            loc = {k: i for i, k in enumerate(kids)}
            m = ys == s
            ykl = np.array([loc[k] for k in yb[m]])
            self.sub_heads[s] = LinearHead(l2).fit(X[m], ykl, len(kids), class_weights(ykl, balanced))

    def super_logits(self, X):
        return self.super_head.logits(X)

    def sub_logits(self, X, s):
        return self.sub_heads[s].logits(X)

    def q_full(self, X, K=None):
        K = self.K if K is None else K
        q = np.zeros((len(X), K))
        for s in self.active:
            q[:, self.kids[s]] = softmax(self.sub_logits(X, s))
        return q


class ConcatHead:
    """Ablation: one flat subclass head whose input is [x, superclass probabilities].
    Scheduled teacher forcing: the superclass input moves from the true one-hot to
    out-of-fold predicted probabilities over `stages` training stages (Bengio et al. 2015)."""

    def __init__(self, l2=1e-3, scale=5.0, stages=8, seed=0):
        self.l2, self.scale, self.stages, self.seed = l2, scale, stages, seed

    def fit(self, X, ys_local, yb_local, n_super, n_sub):
        rng = np.random.default_rng(self.seed)
        X = np.asarray(X, dtype=np.float32)
        n = len(X)
        fold = rng.permutation(n) % 5
        oof = np.zeros((n, n_super))
        for f in range(5):
            h = LinearHead(self.l2).fit(X[fold != f], ys_local[fold != f], n_super)
            oof[fold == f] = softmax(h.logits(X[fold == f]))
        onehot = np.eye(n_super)[ys_local]
        self.mu = X.mean(0)
        sd = X.std(0)
        self.sd = np.maximum(sd, 0.05 * sd.mean() + 1e-8)
        Zx = (X - self.mu) / self.sd
        init = None
        for e in range(self.stages):
            t = e / max(self.stages - 1, 1)
            use_pred = rng.random(n) < t
            sup = np.where(use_pred[:, None], oof, onehot)
            init = lbfgs_fit(np.hstack([Zx, self.scale * sup]), yb_local, n_sub, self.l2,
                             init=init, max_iter=40)
        self.W, self.b = init
        return self

    def logits(self, X, p_super):
        Z = np.hstack([(np.asarray(X, dtype=np.float32) - self.mu) / self.sd, self.scale * p_super])
        return Z @ self.W + self.b


class FlatHeads:
    """V0/V1: a single flat softmax over all K subclasses; superclass probability = sum over children."""

    def __init__(self, data, l2, balanced=False):
        self.parent, self.K, self.S = data.parent, data.K, data.S
        self.kids = np.where(data.kept)[0]
        loc = {k: i for i, k in enumerate(self.kids)}
        yl = np.array([loc[k] for k in data.y_sub])
        self.head = LinearHead(l2).fit(data.X, yl, len(self.kids), class_weights(yl, balanced))

    def q_full(self, X):
        q = np.zeros((len(X), self.K))
        q[:, self.kids] = softmax(self.head.logits(X))
        return q

    def super_from_q(self, q):
        out = np.zeros((len(q), self.S))
        for s in range(self.S):
            out[:, s] = q[:, self.parent == s].sum(1)
        return out
