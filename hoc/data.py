"""Data container and loaders. Embeddings are cached .npy files aligned with manifest rows.

One encoder:      data.encoder: siglip2
Several encoders: data.encoders: [dfn_h14, dinov2_l14]
With several encoders the L2-normalised embeddings are concatenated (each scaled by 1/sqrt(n), so rows
stay unit-norm) and `Data.blocks` remembers which columns belong to which encoder. The linear heads see
the whole vector; distance scores and text scores are computed per block.
"""
import hashlib
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Data:
    X: np.ndarray            # (N, D) L2-normalised embeddings (concatenated over encoders)
    y_super: np.ndarray      # (N,) index into super_names
    y_sub: np.ndarray        # (N,) index into sub_names
    parent: np.ndarray       # (K,) super index of every subclass
    super_names: list
    sub_names: list
    idx: np.ndarray = None   # indices into the original training set (for cache keys)
    blocks: tuple = None     # ((encoder name, first column, last column + 1), ...)
    kept: np.ndarray = field(init=False)
    signature: str = field(init=False)

    def __post_init__(self):
        if self.idx is None:
            self.idx = np.arange(len(self.X))
        if self.blocks is None:
            self.blocks = (("all", 0, self.X.shape[1]),)
        self.kept = np.bincount(self.y_sub, minlength=len(self.sub_names)) > 0
        self.signature = hashlib.md5(self.idx.astype(np.int64).tobytes()).hexdigest()

    @property
    def S(self):
        return len(self.super_names)

    @property
    def K(self):
        return len(self.sub_names)

    def subset(self, rows):
        rows = np.asarray(rows)
        if rows.dtype == bool:
            rows = np.where(rows)[0]
        return Data(self.X[rows], self.y_super[rows], self.y_sub[rows], self.parent,
                    self.super_names, self.sub_names, self.idx[rows], self.blocks)


def l2norm(X):
    X = np.asarray(X, dtype=np.float32)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def block_view(X, block, n_blocks):
    """The columns of one encoder, re-normalised to unit length (a no-op with a single encoder)."""
    if n_blocks == 1:
        return X
    return l2norm(X[:, block[1]:block[2]])


def encoders_of(dcfg):
    encs = dcfg.get("encoders") or dcfg["encoder"]
    return [encs] if isinstance(encs, str) else list(encs)


def emb_dir(dcfg, enc=None):
    return os.path.join(dcfg["cache_dir"], f"{enc or encoders_of(dcfg)[0]}{dcfg.get('tag', '')}")


def _parts(dcfg, split, required=True):
    parts = []
    for enc in encoders_of(dcfg):
        path = os.path.join(emb_dir(dcfg, enc), f"{split}.npy")
        if not os.path.exists(path):
            if required:
                raise FileNotFoundError(
                    f"{path} not found. Run scripts/extract_embeddings.py for encoder '{enc}' first.")
            return None
        parts.append(l2norm(np.load(path)))
    return parts


def _fuse(parts):
    return parts[0] if len(parts) == 1 else (np.hstack(parts) / np.sqrt(len(parts))).astype(np.float32)


def load_split(dcfg, split, required=True):
    parts = _parts(dcfg, split, required)
    return None if parts is None else _fuse(parts)


def load_train(dcfg) -> Data:
    cols = dcfg.get("columns", {})
    c_sup, c_sub = cols.get("superclass", "superclass"), cols.get("subclass", "subclass")
    df = pd.read_csv(dcfg["train_manifest"])
    parts = _parts(dcfg, "train")
    X = _fuse(parts)
    if len(X) != len(df):
        raise ValueError(f"train embeddings ({len(X)}) and manifest ({len(df)}) differ in length")
    blocks, start = [], 0
    for enc, p in zip(encoders_of(dcfg), parts):
        blocks.append((enc, start, start + p.shape[1]))
        start += p.shape[1]
    super_names = sorted(df[c_sup].astype(str).unique())
    pairs = sorted(set(zip(df[c_sup].astype(str), df[c_sub].astype(str))),
                   key=lambda t: (super_names.index(t[0]), t[1]))
    sub_index = {p: i for i, p in enumerate(pairs)}
    sub_names = [p[1] for p in pairs]
    parent = np.array([super_names.index(p[0]) for p in pairs])
    y_super = np.array([super_names.index(s) for s in df[c_sup].astype(str)])
    y_sub = np.array([sub_index[(a, b)] for a, b in zip(df[c_sup].astype(str), df[c_sub].astype(str))])
    return Data(X, y_super, y_sub, parent, super_names, sub_names, blocks=tuple(blocks))


def load_external(dcfg):
    """External far-novel images used to TRAIN the far gate (and, split by category, to validate it)."""
    return load_split(dcfg, dcfg.get("external_name", "external"), required=False)


def load_external_val(dcfg):
    """Optional second external set used ONLY as the far-novel validation stratum."""
    name = dcfg.get("external_val_name")
    return load_split(dcfg, name, required=True) if name else None


def load_external_groups(dcfg, n):
    """Category of every external image (column `category` of data.external_manifest), or None."""
    path = dcfg.get("external_manifest")
    if not path or not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    if "category" not in df.columns or len(df) != n:
        return None
    return df["category"].astype(str).values


def load_test(dcfg):
    df = pd.read_csv(dcfg["test_manifest"])
    X = load_split(dcfg, "test")
    if len(X) != len(df):
        raise ValueError(f"test embeddings ({len(X)}) and manifest ({len(df)}) differ in length")
    id_col = dcfg.get("columns", {}).get("id", "id")
    ids = df[id_col].values if id_col in df.columns else np.arange(len(df))
    return X, ids
