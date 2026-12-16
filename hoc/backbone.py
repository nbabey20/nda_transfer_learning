import numpy as np

from .data import block_view
from .heads import ConcatHead, Heads
from .scores import DistRef, conf_scores


class Backbone:
    """Everything fitted on one training subset: heads plus distance references.
    Heads use the whole (concatenated) embedding; distances are computed per encoder block."""

    def __init__(self, data, active, cfg):
        self.data, self.active, self.cfg = data, list(active), cfg
        self.kept = data.kept
        self.blocks = data.blocks
        self.nb = len(self.blocks)
        self.heads = Heads(data, self.active, cfg.head_l2, cfg.class_balanced)
        rows = np.isin(data.y_super, self.active)
        loc = {s: i for i, s in enumerate(self.active)}
        y_far = np.array([loc[s] for s in data.y_super[rows]])
        self.far_ref = [DistRef(block_view(data.X[rows], b, self.nb), y_far, cfg.knn_k, cfg.maha_shrink)
                        for b in self.blocks]
        self.near_ref = {}
        for s in self.active:
            m = data.y_super == s
            self.near_ref[s] = [DistRef(block_view(data.X[m], b, self.nb), data.y_sub[m], cfg.knn_k,
                                        cfg.maha_shrink) for b in self.blocks]
        self._concat = None

    def _dist(self, refs, Q):
        out = {}
        for i, (ref, b) in enumerate(zip(refs, self.blocks)):
            sfx = "" if i == 0 else str(i + 1)
            Qb = block_view(Q, b, self.nb)
            out["knn" + sfx], out["maha" + sfx] = ref.knn(Qb), ref.maha(Qb)
        return out

    def far_feats(self, Q):
        ml, ent = conf_scores(self.heads.super_logits(Q))
        return {"maxlogit": ml, "entropy": ent, **self._dist(self.far_ref, Q)}

    def near_feats(self, Q, s):
        ml, ent = conf_scores(self.heads.sub_logits(Q, s))
        return {"maxlogit": ml, "entropy": ent, **self._dist(self.near_ref[s], Q)}

    def concat_head(self):
        if self._concat is None:
            d = self.data
            rows = np.isin(d.y_super, self.active)
            loc_s = {s: i for i, s in enumerate(self.active)}
            kept_ids = np.where(d.kept)[0]
            loc_k = {k: i for i, k in enumerate(kept_ids)}
            self.concat_ids = kept_ids
            self._concat = ConcatHead(self.cfg.head_l2, seed=self.cfg.seed).fit(
                d.X[rows], np.array([loc_s[s] for s in d.y_super[rows]]),
                np.array([loc_k[k] for k in d.y_sub[rows]]), len(self.active), len(kept_ids))
        return self._concat
