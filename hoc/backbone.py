import numpy as np

from .heads import ConcatHead, Heads
from .scores import DistRef, conf_scores


class Backbone:
    """Everything fitted on one training subset: heads plus distance references."""

    def __init__(self, data, active, cfg):
        self.data, self.active, self.cfg = data, list(active), cfg
        self.kept = data.kept
        self.heads = Heads(data, self.active, cfg.head_l2)
        rows = np.isin(data.y_super, self.active)
        loc = {s: i for i, s in enumerate(self.active)}
        self.far_ref = DistRef(data.X[rows], np.array([loc[s] for s in data.y_super[rows]]),
                               cfg.knn_k, cfg.maha_shrink)
        self.near_ref = {}
        for s in self.active:
            m = data.y_super == s
            self.near_ref[s] = DistRef(data.X[m], data.y_sub[m], cfg.knn_k, cfg.maha_shrink)
        self._concat = None

    def far_feats(self, Q):
        ml, ent = conf_scores(self.heads.super_logits(Q))
        return {"maxlogit": ml, "entropy": ent,
                "knn": self.far_ref.knn(Q), "maha": self.far_ref.maha(Q)}

    def near_feats(self, Q, s):
        ml, ent = conf_scores(self.heads.sub_logits(Q, s))
        return {"maxlogit": ml, "entropy": ent,
                "knn": self.near_ref[s].knn(Q), "maha": self.near_ref[s].maha(Q)}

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
