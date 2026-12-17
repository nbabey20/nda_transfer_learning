from dataclasses import dataclass, replace

# Test mixture implied by the handout's baseline row (see derive_priors in priors.py):
#   seen subclass 21.25%, novel subclass of a seen superclass 50.49%, novel superclass 28.26%
SHARES = (0.2125, 0.5049, 0.2826)


@dataclass(frozen=True)
class MethodCfg:
    # heads / scores
    head_l2: float = 1e-3        # L2 on standardised features (mean-CE loss)
    gate_C: float = 1.0          # inverse regularisation of the logistic gates
    knn_k: int = 5
    maha_shrink: float = 0.05    # ridge, as a fraction of mean covariance diagonal
    class_balanced: bool = False # weight every class equally when fitting the linear heads
    # gate training
    n_inner: int = 3             # subclass hold-out folds (near) / LOSO folds are always one per superclass
    val_frac: float = 0.25       # share of kept-subclass images held out as negatives
    evidence: tuple = ("conf", "dist")   # any of conf, dist, dist2, text, trans (or single scores: knn, maha, knn2, maha2)
    gate_evidence: tuple = ()    # if set, the evidence of the full model (V4); V3 is the same without text
    far_evidence: tuple = ()     # if set, the novel-superclass gate uses this evidence instead of `evidence`
    far_gate_evidence: tuple = ()  # config-level choice for the far gate of V4 (V3: same without text)
    match_prior: bool = False    # subsample gate-training data to the test prior (needed for trans)
    use_gates: bool = True       # False -> V2: constant gates at the test priors
    use_ext_for_far: bool = True # external images as far-gate positives in training
    # output
    routing: str = "soft"        # soft | hard | concat
    prior_mode: str = "published"  # none | published | em
    far_prior: float = SHARES[2]
    near_prior: float = SHARES[1] / (SHARES[0] + SHARES[1])
    trans_l2: float = 1e-1       # regularisation of the train-vs-unlabeled discriminator
    trans_auc_max: float = 0.98  # drop transductive score if train-vs-test AUC exceeds this
    seed: int = 0

    @property
    def transductive(self) -> bool:
        return "trans" in self.evidence

    def but(self, **kw):
        return replace(self, **kw)
