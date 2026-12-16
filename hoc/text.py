"""Text-vocabulary novelty scores for encoders with a text tower (MCM / NegLabel / EOE / NegRefine style).

Vocabulary file (JSON), built by scripts/build_vocab.py:
  {"siblings": {"<superclass>": [{"name": "...", "blocks": ["<known subclass name>", ...]}, ...]},
   "other":    ["name", ...]}
`siblings` are RAW candidates (e.g. all WordNet hyponyms of the superclass, plus LLM suggestions).
`blocks` lists the training subclasses of which the candidate is a synonym or subcategory (NegRefine).
A candidate is dropped while ANY of its blocking classes is known. Inside a validation fold the held-out
subclass names are therefore not blocked, so the fold sees honest vocabulary coverage.
"""
import json

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from .utils import display_name


class TextBank:
    def __init__(self, npz_path, vocab_path, sub_names, parent, super_names, block=None):
        """block = (first column, last column + 1) of the text encoder's image embedding inside the
        (possibly concatenated) image vectors; None when the whole vector is that encoder's."""
        self.block = block
        z = np.load(npz_path, allow_pickle=False)
        names = [str(n) for n in z["names"]]
        T = z["emb"].astype(np.float32)
        self.T = T / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
        self.index = {display_name(n): i for i, n in enumerate(names)}
        self.parent = np.asarray(parent)
        self.sub_display = [display_name(n) for n in sub_names]
        missing = [n for n in self.sub_display if n not in self.index]
        if missing:
            raise KeyError(f"{len(missing)} subclass names have no text embedding, e.g. {missing[:3]}. "
                           f"Re-run extract_embeddings.py with --vocab and the label names.")
        self.sub_idx = np.array([self.index[n] for n in self.sub_display])
        vocab = json.load(open(vocab_path))
        self.sib = {}
        for s, sname in enumerate(super_names):
            ents = []
            for e in vocab["siblings"].get(sname, []):
                nm = display_name(e["name"])
                if nm in self.index:
                    ents.append((self.index[nm], nm, {display_name(b) for b in e.get("blocks", [])}))
            self.sib[s] = ents
        self.other = np.array([self.index[display_name(n)] for n in vocab["other"]
                               if display_name(n) in self.index], dtype=int)
        self.default_scale = 50.0

    # ------------------------------------------------------------------ helpers
    def _img(self, X):
        if self.block is None:
            return X
        Z = np.asarray(X[:, self.block[0]:self.block[1]], dtype=np.float32)
        return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)

    def fit_scale(self, X, y_sub, kept, max_n=5000, seed=0):
        """Temperature of image-to-name similarities, fitted on the training images (closed-set CE)."""
        kept_ids = np.where(kept)[0]
        rows = np.where(kept[y_sub])[0]
        rng = np.random.default_rng(seed)
        if len(rows) > max_n:
            rows = rng.choice(rows, max_n, replace=False)
        sims = self._img(X[rows]) @ self.T[self.sub_idx[kept_ids]].T
        loc = {k: i for i, k in enumerate(kept_ids)}
        y = np.array([loc[k] for k in y_sub[rows]])

        def ce(ls):
            L = np.exp(ls) * sims
            return float(-(L[np.arange(len(y)), y] - logsumexp(L, axis=1)).mean())

        res = minimize_scalar(ce, bounds=(0.0, 7.0), method="bounded")
        return float(np.exp(res.x))

    def _allowed_sib(self, s, kept_names):
        return np.array([i for i, nm, blocks in self.sib[s]
                         if nm not in kept_names and not (blocks & kept_names)], dtype=int)

    def _lse(self, X, idx, scale, chunk=4096):
        if len(idx) == 0:
            return np.full(len(X), -30.0)
        Tm = self.T[idx]
        out = np.empty(len(X))
        for i in range(0, len(X), chunk):
            out[i:i + chunk] = logsumexp(scale * (self._img(X[i:i + chunk]) @ Tm.T), axis=1)
        return out

    def _kept_names(self, kept):
        return {self.sub_display[k] for k in np.where(kept)[0]}

    # ------------------------------------------------------------------ scores
    def near(self, X, kept, s, scale):
        """log(sibling mass) - log(known mass) inside superclass s."""
        kn = np.where(kept & (self.parent == s))[0]
        sib = self._allowed_sib(s, self._kept_names(kept))
        return self._lse(X, sib, scale) - self._lse(X, self.sub_idx[kn], scale)

    def far(self, X, kept, active, scale):
        """log(other mass) - log(known + sibling mass) over the active superclasses."""
        kn = np.where(kept & np.isin(self.parent, active))[0]
        names = self._kept_names(kept)
        sib = np.concatenate([self._allowed_sib(s, names) for s in active] + [np.array([], dtype=int)])
        known_sib = np.concatenate([self.sub_idx[kn], sib]).astype(int)
        return self._lse(X, self.other, scale) - self._lse(X, known_sib, scale)

    def coverage(self, kept_all=None):
        """Fraction of training subclass names that the raw sibling vocabulary already contained."""
        raw = {s: set() for s in self.sib}
        for s in self.sib:
            for _, nm, blocks in self.sib[s]:
                raw[s].add(nm)
                raw[s] |= blocks
        hit = [self.sub_display[k] in raw[self.parent[k]] for k in range(len(self.sub_display))]
        return float(np.mean(hit))
