"""Data container and loaders. Embeddings are cached .npy files aligned with manifest rows."""
import hashlib
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Data:
    X: np.ndarray            # (N, D) L2-normalised embeddings
    y_super: np.ndarray      # (N,) index into super_names
    y_sub: np.ndarray        # (N,) index into sub_names
    parent: np.ndarray       # (K,) super index of every subclass
    super_names: list
    sub_names: list
    idx: np.ndarray = None   # indices into the original training set (for cache keys)
    kept: np.ndarray = field(init=False)
    signature: str = field(init=False)

    def __post_init__(self):
        if self.idx is None:
            self.idx = np.arange(len(self.X))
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
                    self.super_names, self.sub_names, self.idx[rows])


def l2norm(X):
    X = np.asarray(X, dtype=np.float32)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def emb_dir(dcfg):
    return os.path.join(dcfg["cache_dir"], f"{dcfg['encoder']}{dcfg.get('tag', '')}")


def load_split(dcfg, split):
    path = os.path.join(emb_dir(dcfg), f"{split}.npy")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Run scripts/extract_embeddings.py for encoder "
            f"'{dcfg['encoder']}' first.")
    return l2norm(np.load(path))


def load_train(dcfg) -> Data:
    cols = dcfg.get("columns", {})
    c_sup, c_sub = cols.get("superclass", "superclass"), cols.get("subclass", "subclass")
    df = pd.read_csv(dcfg["train_manifest"])
    X = load_split(dcfg, "train")
    if len(X) != len(df):
        raise ValueError(f"train embeddings ({len(X)}) and manifest ({len(df)}) differ in length")
    super_names = sorted(df[c_sup].astype(str).unique())
    pairs = sorted(set(zip(df[c_sup].astype(str), df[c_sub].astype(str))),
                   key=lambda t: (super_names.index(t[0]), t[1]))
    sub_index = {p: i for i, p in enumerate(pairs)}
    sub_names = [p[1] for p in pairs]
    parent = np.array([super_names.index(p[0]) for p in pairs])
    y_super = np.array([super_names.index(s) for s in df[c_sup].astype(str)])
    y_sub = np.array([sub_index[(a, b)] for a, b in zip(df[c_sup].astype(str), df[c_sub].astype(str))])
    return Data(X, y_super, y_sub, parent, super_names, sub_names)


def load_external(dcfg):
    path = os.path.join(emb_dir(dcfg), "external.npy")
    return l2norm(np.load(path)) if os.path.exists(path) else None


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
