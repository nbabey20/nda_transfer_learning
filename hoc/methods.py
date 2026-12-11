"""Methods: reference rows, V0, V1 and the tree-factorised family V2-V5 (+ ablations via MethodCfg).

Every method has  fit(data, ext, ctx) -> model  and  model.predict(X) -> (P_super, P_sub),
raw probabilities WITHOUT the final uniform mixing. model.valid_sub marks the outputs that exist."""
import numpy as np

from .backbone import Backbone
from .config import SHARES, MethodCfg
from .folds import match_counts, split_subclasses, val_split
from .gates import Gate, select
from .heads import FlatHeads
from .priors import em_prior
from .trans import crossfit_density_ratio
from .tree import compose_concat, compose_tree
from .utils import logit, sigmoid, softmax


class Context:
    """Shared state: optional text bank and a memo cache so ablations reuse fitted heads/scores."""

    def __init__(self, text=None):
        self.text = text
        self.cache = {}

    def backbone(self, data, active, cfg):
        key = ("bb", data.signature, tuple(active), cfg.head_l2, cfg.knn_k, cfg.maha_shrink)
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
        self.fh = FlatHeads(data, cfg.head_l2)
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
        self.fh = FlatHeads(data, cfg.head_l2)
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
            fh = FlatHeads(d_tr, cfg.head_l2)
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
        self.info = {}
        need_text = "text" in cfg.evidence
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

        # ---- far gate: leave one superclass out (+ external images)
        far_acc = []
        for t in range(S):
            active = [a for a in range(S) if a != t]
            rows = np.isin(data.y_super, active)
            val = val_split(data.y_sub, rows, cfg.val_frac, rng)
            d_tr = data.subset(rows & ~val)
            bb_t = ctx.backbone(d_tr, active, cfg)
            neg = data.X[val]
            pos = data.X[data.y_super == t]
            if ext is not None and cfg.use_ext_for_far:
                pos = np.vstack([pos, ext])
            if cfg.match_prior:
                nn, npos = match_counts(len(neg), len(pos), cfg.far_prior)
                neg = neg[rng_sub.choice(len(neg), nn, replace=False)]
                pos = pos[rng_sub.choice(len(pos), npos, replace=False)]
            Q = np.vstack([neg, pos])
            y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
            feats = _far_feats(ctx, bb_t, Q, self.scale)
            if cfg.transductive:
                feats["trans"], _, _ = crossfit_density_ratio(d_tr.X, Q, l2=cfg.trans_l2, seed=cfg.seed)
            far_acc.append((feats, y))
        F, y = self._stack(far_acc, ev)
        self.far_gate = Gate(ev, cfg.gate_C).fit(F, y)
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
        self.info = {}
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


def make_versions(base: MethodCfg = None, have_text=True):
    b = base or MethodCfg()
    v = {
        "R_always_novel": ConstMethod("novel", b),
        "R_test_prior": ConstMethod("prior", b),
        "V0": FlatMethod(b),
        "V1": V1Method(b),
        "V2": TreeMethod(b.but(use_gates=False)),
        "V3": TreeMethod(b.but(evidence=("conf", "dist"))),
    }
    if have_text:
        v["V4"] = TreeMethod(b.but(evidence=("conf", "dist", "text")))
        v["V5"] = TreeMethod(b.but(evidence=("conf", "dist", "text", "trans"),
                                   prior_mode="em", match_prior=True))
    else:
        v["V5"] = TreeMethod(b.but(evidence=("conf", "dist", "trans"), prior_mode="em", match_prior=True))
    return v
