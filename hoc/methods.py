"""Methods: reference rows, V0, V1 and the tree-factorised family V2-V5 (+ ablations via MethodCfg).

Every method has  fit(data, ext, ctx) -> model  and  model.predict(X) -> (P_super, P_sub),
raw probabilities WITHOUT the final uniform mixing. model.valid_sub marks the outputs that exist."""
import numpy as np

from .backbone import Backbone
from .config import SHARES, MethodCfg
from .folds import match_counts, split_subclasses, val_split
from .gates import Gate, cv_report, select
from .heads import FlatHeads
from .priors import em_prior
from .trans import crossfit_density_ratio
from .tree import compose_concat, compose_tree
from .utils import logit, sigmoid, softmax


class Context:
    """Shared state: optional text bank and a memo cache so ablations reuse fitted heads/scores."""

    def __init__(self, text=None, ext_groups=None, ext_val=None):
        self.text = text
        self.ext_groups = ext_groups   # category of every external image (validation splits by category)
        self.ext_val = ext_val         # separate external set used only as the far-novel validation stratum
        self.cache = {}

    def backbone(self, data, active, cfg):
        key = ("bb", data.signature, tuple(active), cfg.head_l2, cfg.knn_k, cfg.maha_shrink,
               cfg.class_balanced)
        if key not in self.cache:
            self.cache[key] = Backbone(data, active, cfg)
        return self.cache[key]

    def memo(self, key, fn):
        if key not in self.cache:
            self.cache[key] = fn()
        return self.cache[key]


# ---------------------------------------------------------------------------- references
class ConstModel:
    def __init__(self, kind, data, cfg):
        S, K = data.S, data.K
        self.valid_sub = np.r_[data.kept, True]
        self.fixed_eps = (1e-6, 1e-6)
        kn = data.kept.sum()
        if kind == "novel":
            self.ps = np.r_[np.zeros(S), 1.0]
            self.pb = np.r_[np.zeros(K), 1.0]
        else:  # constant prediction at the test prior
            fs = 1 - cfg.far_prior
            self.ps = np.r_[np.full(S, fs / S), cfg.far_prior]
            f_known = SHARES[0]
            self.pb = np.r_[np.where(data.kept, f_known / kn, 0.0), 1 - f_known]

    def predict(self, X):
        n = len(X)
        return np.tile(self.ps, (n, 1)), np.tile(self.pb, (n, 1))


class ConstMethod:
    def __init__(self, kind, cfg=None):
        self.kind, self.cfg = kind, cfg or MethodCfg()

    def fit(self, data, ext, ctx):
        return ConstModel(self.kind, data, self.cfg)


# ---------------------------------------------------------------------------- V0
class FlatModel:
    def __init__(self, data, cfg):
        self.fh = FlatHeads(data, cfg.head_l2, cfg.class_balanced)
        self.valid_sub = np.r_[data.kept, True]
        self.fixed_eps = (1e-6, 1e-6)   # as-submitted baseline: probability floor only

    def predict(self, X):
        q = self.fh.q_full(X)
        ps = self.fh.super_from_q(q)
        z = np.zeros((len(X), 1))
        return np.hstack([ps, z]), np.hstack([q, z])


class FlatMethod:
    """V0: closed-set linear probe that never says novel (reproduces the handout's baseline row
    when run on the handout's encoder)."""

    def __init__(self, cfg=None):
        self.cfg = cfg or MethodCfg()

    def fit(self, data, ext, ctx):
        return FlatModel(data, self.cfg)


# ---------------------------------------------------------------------------- V1
class V1Model:
    def __init__(self, data, cfg, ctx):
        self.cfg = cfg
        self.fh = FlatHeads(data, cfg.head_l2, cfg.class_balanced)
        self.valid_sub = np.r_[data.kept, True]
        rng = np.random.default_rng([cfg.seed, int(data.signature[:8], 16), 1])
        fold = split_subclasses(data.parent, cfg.n_inner, rng, data.kept)
        neg_m, neg_ok, pos_m = [], [], []
        for f in range(cfg.n_inner):
            held = fold == f
            kept_f = data.kept & ~held
            rows = kept_f[data.y_sub]
            val = val_split(data.y_sub, rows, cfg.val_frac, rng)
            d_tr = data.subset(rows & ~val)
            fh = FlatHeads(d_tr, cfg.head_l2, cfg.class_balanced)
            qn = fh.q_full(data.X[val])
            neg_m.append(qn.max(1))
            neg_ok.append(qn.argmax(1) == data.y_sub[val])
            pos_m.append(fh.q_full(data.X[held[data.y_sub]]).max(1))
        neg_m, neg_ok, pos_m = map(np.concatenate, (neg_m, neg_ok, pos_m))
        self.gate = Gate(("conf",), cfg.gate_C).fit(
            np.r_[neg_m, pos_m][:, None], np.r_[np.zeros(len(neg_m)), np.ones(len(pos_m))])
        # decision threshold: maximise overall subclass accuracy under the test mixture
        g_neg = self.gate.logit(neg_m[:, None])
        g_pos = self.gate.logit(pos_m[:, None])
        best, self.delta = -1, 0.0
        for d in np.linspace(-6, 6, 121):
            u = SHARES[0] * np.mean((g_neg + d < 0) & neg_ok) + SHARES[1] * np.mean(g_pos + d >= 0)
            if u > best:
                best, self.delta = u, d

    def predict(self, X):
        q = self.fh.q_full(X)
        n = sigmoid(self.gate.logit(q.max(1)[:, None]) + self.delta)
        ps = self.fh.super_from_q(q)
        return (np.hstack([(1 - n)[:, None] * ps, n[:, None]]),
                np.hstack([(1 - n)[:, None] * q, n[:, None]]))


class V1Method:
    """V1: flat linear probe, 'novel' when the max softmax probability is low (naive open-set)."""

    def __init__(self, cfg=None):
        self.cfg = cfg or MethodCfg(evidence=("conf",))

    def fit(self, data, ext, ctx):
        return V1Model(data, self.cfg, ctx)


# ---------------------------------------------------------------------------- tree family
def _near_feats(ctx, bb, Q, s, scale):
    f = bb.near_feats(Q, s)
    if scale is not None:
        f["text"] = ctx.text.near(Q, bb.kept, s, scale)
    return f


def _far_feats(ctx, bb, Q, scale):
    f = bb.far_feats(Q)
    if scale is not None:
        f["text"] = ctx.text.far(Q, bb.kept, bb.active, scale)
    return f


class TreeModel:
    def __init__(self, cfg, data, ctx, ext):
        self.cfg, self.data, self.ctx = cfg, data, ctx
        S = data.S
        self.bb = ctx.backbone(data, list(range(S)), cfg)
        self.valid_sub = np.r_[data.kept, True]
        self.info, self.train_info = {}, {}
        need_text = "text" in cfg.evidence or "text" in cfg.far_evidence
        if need_text and ctx.text is None:
            raise RuntimeError("evidence 'text' needs a text bank (text.npz + vocab.json for this encoder).")
        self.scale = ctx.text.fit_scale(data.X, data.y_sub, data.kept) if need_text else None
        self.near_gates, self.far_gate, self.near_plain, self.far_plain = {}, None, {}, None
        if cfg.use_gates:
            self._train_gates(ext)

    # ------------------------------------------------------------------ gate training
    def _train_gates(self, ext):
        cfg, data, ctx = self.cfg, self.data, self.ctx
        S, ev = data.S, cfg.evidence
        ev_plain = tuple(e for e in ev if e != "trans")
        rng = np.random.default_rng([cfg.seed, int(data.signature[:8], 16), 2])
        rng_sub = np.random.default_rng([cfg.seed, int(data.signature[:8], 16), 3])

        # ---- near gates: hold out subclasses
        fold = split_subclasses(data.parent, cfg.n_inner, rng, data.kept)
        acc = {s: [] for s in range(S)}
        for f in range(cfg.n_inner):
            held = fold == f
            kept_f = data.kept & ~held
            rows = kept_f[data.y_sub]
            val = val_split(data.y_sub, rows, cfg.val_frac, rng)
            d_tr = data.subset(rows & ~val)
            bb_f = ctx.backbone(d_tr, list(range(S)), cfg)
            for s in range(S):
                neg = np.where(val & (data.y_super == s))[0]
                pos = np.where(held[data.y_sub] & (data.y_super == s))[0]
                if cfg.match_prior:
                    nn, npos = match_counts(len(neg), len(pos), cfg.near_prior)
                    neg = rng_sub.choice(neg, nn, replace=False)
                    pos = rng_sub.choice(pos, npos, replace=False)
                Q = data.X[np.r_[neg, pos]]
                y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
                feats = _near_feats(ctx, bb_f, Q, s, self.scale)
                if cfg.transductive:
                    feats["trans"], _, _ = crossfit_density_ratio(d_tr.X[d_tr.y_super == s], Q, l2=cfg.trans_l2, seed=cfg.seed)
                acc[s].append((feats, y))
        for s in range(S):
            F, y = self._stack(acc[s], ev)
            self.near_gates[s] = Gate(ev, cfg.gate_C).fit(F, y)
            if cfg.transductive:
                Fp, _ = self._stack(acc[s], ev_plain)
                self.near_plain[s] = Gate(ev_plain, cfg.gate_C).fit(Fp, y)
        # each gate scored on subclasses it was not trained on (leave-one-fold-out)
        rep_near = [cv_report(acc[s], ev, cfg.gate_C, cfg.near_prior) for s in range(S)]
        self.train_info["near_auroc_cv"] = float(np.nanmean([a for a, _ in rep_near]))
        self.train_info["near_acc_cv"] = float(np.nanmean([b for _, b in rep_near]))

        # ---- far gate: leave one superclass out (+ external images)
        ev = cfg.far_evidence or cfg.evidence          # the far gate may use its own evidence
        ev_plain = tuple(e for e in ev if e != "trans")
        far_acc, far_masks = [], []
        for t in range(S):
            active = [a for a in range(S) if a != t]
            rows = np.isin(data.y_super, active)
            val = val_split(data.y_sub, rows, cfg.val_frac, rng)
            d_tr = data.subset(rows & ~val)
            bb_t = ctx.backbone(d_tr, active, cfg)
            neg = data.X[val]
            pos = data.X[data.y_super == t]
            pos_ext = np.zeros(len(pos), dtype=bool)
            if ext is not None and cfg.use_ext_for_far:
                pos = np.vstack([pos, ext])
                pos_ext = np.r_[pos_ext, np.ones(len(ext), dtype=bool)]
            if cfg.match_prior:
                nn, npos = match_counts(len(neg), len(pos), cfg.far_prior)
                neg = neg[rng_sub.choice(len(neg), nn, replace=False)]
                sel = rng_sub.choice(len(pos), npos, replace=False)
                pos, pos_ext = pos[sel], pos_ext[sel]
            Q = np.vstack([neg, pos])
            y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
            feats = _far_feats(ctx, bb_t, Q, self.scale)
            if cfg.transductive:
                feats["trans"], _, _ = crossfit_density_ratio(d_tr.X, Q, l2=cfg.trans_l2, seed=cfg.seed)
            far_acc.append((feats, y))
            far_masks.append(np.r_[np.ones(len(neg), dtype=bool), ~pos_ext])
        F, y = self._stack(far_acc, ev)
        self.far_gate = Gate(ev, cfg.gate_C).fit(F, y)
        # far gate scored on a superclass it was not trained on; external images do not count
        # towards the score, so this is measured on competition-style images only
        self.train_info["far_auroc_cv"], self.train_info["far_acc_cv"] = cv_report(
            far_acc, ev, cfg.gate_C, cfg.far_prior, far_masks)
        if cfg.transductive:
            Fp, _ = self._stack(far_acc, ev_plain)
            self.far_plain = Gate(ev_plain, cfg.gate_C).fit(Fp, y)

    @staticmethod
    def _stack(parts, evidence):
        F = np.vstack([select(f, evidence) for f, _ in parts])
        y = np.concatenate([y for _, y in parts])
        return F, y

    # ------------------------------------------------------------------ inference
    def _adjust(self, lg, gate, prior_test, weights=None):
        mode = self.cfg.prior_mode
        if mode == "none":
            return lg, gate.train_prior
        if mode == "published":
            return lg + logit(prior_test) - logit(gate.train_prior), prior_test
        pi = em_prior(lg, gate.train_prior, prior_test, weights)
        return lg + logit(pi) - logit(gate.train_prior), pi

    def predict(self, X):
        """If cfg.transductive, X itself is the unlabeled pool."""
        cfg, ctx, bb, data = self.cfg, self.ctx, self.bb, self.data
        S, K, n = data.S, data.K, len(X)
        p = softmax(bb.heads.super_logits(X))
        q = bb.heads.q_full(X, K)
        self.info = dict(self.train_info)
        if not cfg.use_gates:
            pi0 = np.full(n, cfg.far_prior)
            nu = np.full((n, S), cfg.near_prior)
        else:
            ff = _far_feats(ctx, bb, X, self.scale)
            gate = self.far_plain if cfg.transductive else self.far_gate
            if cfg.transductive:
                s_unl, _, auc = crossfit_density_ratio(data.X, X, l2=cfg.trans_l2, seed=cfg.seed)
                self.info["far_trans_auc"] = auc
                if auc <= cfg.trans_auc_max:
                    ff["trans"], gate = s_unl, self.far_gate
                else:
                    self.info["far_trans_dropped"] = True
            lg, pri = self._adjust(gate.logit(select(ff, gate.evidence)), gate, cfg.far_prior)
            self.info["far_prior_used"] = pri
            pi0 = sigmoid(lg)
            nu = np.zeros((n, S))
            for s in range(S):
                nf = _near_feats(ctx, bb, X, s, self.scale)
                g = self.near_plain[s] if cfg.transductive else self.near_gates[s]
                if cfg.transductive:
                    m = p.argmax(1) == s
                    if m.sum() >= 50:
                        sc_in, sc_out, auc = crossfit_density_ratio(
                            data.X[data.y_super == s], X[m], X[~m], l2=cfg.trans_l2, seed=cfg.seed)
                        t = np.zeros(n)
                        t[m], t[~m] = sc_in, sc_out
                        self.info[f"near_trans_auc[{s}]"] = auc
                        if auc <= cfg.trans_auc_max:
                            nf["trans"], g = t, self.near_gates[s]
                lg_s, pri = self._adjust(g.logit(select(nf, g.evidence)), g, cfg.near_prior,
                                         weights=(1 - pi0) * p[:, s])
                self.info[f"near_prior_used[{s}]"] = pri
                nu[:, s] = sigmoid(lg_s)
        if cfg.routing == "concat":
            ch = bb.concat_head()
            qf = np.zeros((n, K))
            qf[:, bb.concat_ids] = softmax(ch.logits(X, p))
            return compose_concat(p, pi0, nu, qf)
        return compose_tree(p, pi0, nu, q, data.parent, cfg.routing)


class TreeMethod:
    def __init__(self, cfg):
        self.cfg = cfg

    def fit(self, data, ext, ctx):
        return TreeModel(self.cfg, data, ctx, ext)


def make_versions(base: MethodCfg = None, have_text=True, allow_test_prior=False,
                  allow_test_discriminator=False, n_blocks=1):
    """n_blocks: number of encoders; with two or more, the second encoder's distances (dist2) join
    the gate evidence.
    allow_test_prior: unlabeled test images may be used to ESTIMATE the novel shares (EM on the
    gate outputs; no model is trained on them). Adds V3_em / V4_em.
    allow_test_discriminator: a train-versus-test discriminator may be TRAINED on the unlabeled test
    images (the transductive score). Adds V5. This is a broader use of the test images than
    estimating a prior, so it has its own switch and is off by default."""
    b = base or MethodCfg()
    v = {
        "R_always_novel": ConstMethod("novel", b),
        "R_test_prior": ConstMethod("prior", b),
        "V0": FlatMethod(b),
        "V1": V1Method(b),
        "V2": TreeMethod(b.but(use_gates=False)),
    }
    plain = ("conf", "dist") + (("dist2",) if n_blocks > 1 else ())
    if b.gate_evidence:                                   # evidence chosen in the config
        plain = tuple(e for e in b.gate_evidence if e != "text")
    top = plain + (("text",) if have_text else ())
    far_plain, far_top = (), ()
    if b.far_gate_evidence:                               # far gate chosen separately in the config
        far_plain = tuple(e for e in b.far_gate_evidence if e != "text")
        far_top = far_plain + (("text",) if have_text else ())
    v["V3"] = TreeMethod(b.but(evidence=plain, far_evidence=far_plain))
    if have_text:
        v["V4"] = TreeMethod(b.but(evidence=top, far_evidence=far_top))
    if allow_test_prior:
        v["V3_em"] = TreeMethod(b.but(evidence=plain, prior_mode="em"))
        if have_text:
            v["V4_em"] = TreeMethod(b.but(evidence=top, prior_mode="em"))
    if allow_test_discriminator:
        v["V5"] = TreeMethod(b.but(evidence=top + ("trans",), prior_mode="em", match_prior=True))
    return v
