import numpy as np


def _level(P, y, n_known, floor):
    pred = P.argmax(1)
    acc = pred == y
    seen = y < n_known
    ce = -np.log(np.clip(P[np.arange(len(y)), y], floor, 1.0))
    f = lambda a, m: float(a[m].mean()) if m.any() else float("nan")
    return {"acc": f(acc, np.ones_like(seen)), "acc_seen": f(acc, seen),
            "acc_unseen": f(acc, ~seen), "ce": float(ce.mean())}


def evaluate(Ps, Pb, ys, yb, floor=1e-12):
    """The eight leaderboard-style metrics. Label S (resp. K) is the novel class."""
    a = _level(Ps, ys, Ps.shape[1] - 1, floor)
    b = _level(Pb, yb, Pb.shape[1] - 1, floor)
    out = {f"super_{k}": v for k, v in a.items()}
    out.update({f"sub_{k}": v for k, v in b.items()})
    return out


def sub_acc_by_super(Pb, ys, yb, S):
    """Subclass accuracy restricted to images whose true superclass is s (seen + near-novel strata)."""
    acc = Pb.argmax(1) == yb
    return {s: float(acc[ys == s].mean()) if (ys == s).any() else float("nan") for s in range(S)}


def stratum_acc(Pb, Ps, yb, ys, strata):
    names = ["seen_sub", "near_novel", "far_novel"]
    out = {}
    for i, nm in enumerate(names):
        m = strata == i
        if m.any():
            out[f"sub_acc[{nm}]"] = float((Pb.argmax(1) == yb)[m].mean())
            out[f"super_acc[{nm}]"] = float((Ps.argmax(1) == ys)[m].mean())
    return out
