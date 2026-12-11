"""Simulated-test validation: held-out subclasses + external images, matched to the test mixture."""
import numpy as np

from .config import SHARES
from .folds import split_subclasses, val_split
from .metrics import evaluate, stratum_acc, sub_acc_by_super
from .tree import mix_uniform

EPS_GRID = (0.0, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)


def sim_counts(n_seen, n_near, n_far, shares=SHARES):
    N = min(n_seen / shares[0], n_near / shares[1], n_far / shares[2])
    return tuple(int(min(a, round(N * s))) for a, s in zip((n_seen, n_near, n_far), shares))


def split_external(ext, seed=0):
    """Half for (optional) far-gate training, half for validation only."""
    if ext is None:
        return None, None
    perm = np.random.default_rng(seed).permutation(len(ext))
    h = len(ext) // 2
    return ext[perm[:h]], ext[perm[h:]]


def outer_validation(method, data, ext, ctx, n_outer=3, seed=0, verbose=True):
    """Hold out subclasses (and external images) the method never sees, build a test mixture of
    21/50/28 from them, predict it, and return raw probabilities per fold."""
    if ext is None:
        raise ValueError("Validation needs external far-novel images (scripts/make_external.py).")
    rng = np.random.default_rng(seed)
    S, K = data.S, data.K
    fold = split_subclasses(data.parent, n_outer, rng, data.kept)
    ext_a, ext_b = split_external(ext, seed)
    results = []
    for f in range(n_outer):
        held = fold == f
        rows = data.kept[data.y_sub] & ~held[data.y_sub]
        val = val_split(data.y_sub, rows, 0.25, rng)
        train = data.subset(rows & ~val)
        model = method.fit(train, ext_a, ctx)
        i_seen = np.where(val)[0]
        i_near = np.where(held[data.y_sub])[0]
        n_s, n_n, n_f = sim_counts(len(i_seen), len(i_near), len(ext_b))
        i_seen = rng.choice(i_seen, n_s, replace=False)
        i_near = rng.choice(i_near, n_n, replace=False)
        i_far = rng.choice(len(ext_b), n_f, replace=False)
        X = np.vstack([data.X[i_seen], data.X[i_near], ext_b[i_far]])
        ys = np.r_[data.y_super[i_seen], data.y_super[i_near], np.full(n_f, S)]
        yb = np.r_[data.y_sub[i_seen], np.full(n_n, K), np.full(n_f, K)]
        strata = np.r_[np.zeros(n_s, int), np.ones(n_n, int), np.full(n_f, 2)]
        Ps, Pb = model.predict(X)
        results.append(dict(Ps=Ps, Pb=Pb, ys=ys, yb=yb, strata=strata,
                            valid_sub=model.valid_sub, fixed_eps=getattr(model, "fixed_eps", None),
                            info=getattr(model, "info", {})))
        if verbose:
            print(f"    fold {f}: sim set {n_s}/{n_n}/{n_f} (seen/near/far)")
    return results


def _ce(P, y):
    return float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1)).mean())


def tune_eps(results):
    """Pick the uniform-mixing weight per level that minimises pooled cross-entropy."""
    if results[0]["fixed_eps"] is not None:
        return results[0]["fixed_eps"]
    best = []
    for lvl in ("super", "sub"):
        scores = []
        for eps in EPS_GRID:
            tot = n = 0
            for r in results:
                P, y, v = ((r["Ps"], r["ys"], np.ones(r["Ps"].shape[1], bool)) if lvl == "super"
                           else (r["Pb"], r["yb"], r["valid_sub"]))
                tot += _ce(mix_uniform(P, v, eps), y) * len(y)
                n += len(y)
            scores.append(tot / n)
        best.append(EPS_GRID[int(np.argmin(scores))])
    return tuple(best)


def apply_eps(r, eps):
    return (mix_uniform(r["Ps"], np.ones(r["Ps"].shape[1], bool), eps[0]),
            mix_uniform(r["Pb"], r["valid_sub"], eps[1]))


def summarize(results, eps=None):
    eps = tune_eps(results) if eps is None else eps
    parts = [apply_eps(r, eps) for r in results]
    Ps = np.vstack([p[0] for p in parts])
    Pb = np.vstack([p[1] for p in parts])
    ys = np.concatenate([r["ys"] for r in results])
    yb = np.concatenate([r["yb"] for r in results])
    st = np.concatenate([r["strata"] for r in results])
    m = evaluate(Ps, Pb, ys, yb)
    m.update(stratum_acc(Pb, Ps, yb, ys, st))
    m["eps_super"], m["eps_sub"] = eps
    S = Ps.shape[1] - 1
    per_super = sub_acc_by_super(Pb, ys, yb, S)
    return m, per_super
