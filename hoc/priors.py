import numpy as np

from .utils import logit, sigmoid


def derive_priors(super_overall, super_seen, super_unseen, sub_overall, sub_seen, sub_unseen):
    """Solve overall = a_seen * f + a_unseen * (1 - f) for the share f of test images in the seen group.
    Pass accuracies as fractions. Returns stratum shares and the two gate priors."""
    f_sup = (super_overall - super_unseen) / (super_seen - super_unseen)
    f_sub = (sub_overall - sub_unseen) / (sub_seen - sub_unseen)
    shares = (f_sub, f_sup - f_sub, 1 - f_sup)
    return {"shares": shares, "far_prior": 1 - f_sup, "near_prior": 1 - f_sub / f_sup}


def em_prior(logits, prior_train, init, weights=None, iters=500, tol=1e-7):
    """Saerens et al. (2002) EM for the novel-class prior of a binary gate whose logits were
    calibrated at prior_train. weights (optional) weight each image's vote."""
    w = np.ones(len(logits)) if weights is None else np.asarray(weights, dtype=float)
    if w.sum() <= 1e-9:
        return float(init)
    pi = float(np.clip(init, 1e-3, 1 - 1e-3))
    lt = logit(prior_train)
    for _ in range(iters):
        post = sigmoid(logits + logit(pi) - lt)
        new = float(np.clip((w * post).sum() / w.sum(), 1e-3, 1 - 1e-3))
        if abs(new - pi) < tol:
            pi = new
            break
        pi = new
    return pi
