"""Synthetic stand-in for cached embeddings, built to mirror the handout's structure:
3 seen superclasses, K training subclasses, a test mixture of 21/50/28 (seen subclass /
novel subclass of a seen superclass / novel superclass), external far-novel images,
and a text tower whose vocabulary only partly covers the unseen classes.
It lets every script run end to end without the real dataset. It says nothing about real accuracy."""
import json
import os

import numpy as np
import pandas as pd

from .utils import display_name


def _u(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def make_synthetic(out_dir, seed=0, D=64, k_per_super=10, n_train_img=80, n_test=6000,
                   novel_per_super=14, n_far_test=8, n_far_ext=6, n_ext_img=150,
                   sub_spread=0.45, noise=0.85, text_coverage=0.6, encoder="synthetic"):
    rng = np.random.default_rng(seed)
    supers = ["bird", "dog", "reptile"]
    sc = _u(rng.normal(size=(3, D)))

    def sub_center(s):
        return _u(sc[s] + sub_spread * _u(rng.normal(size=D)))

    def img(center, n):
        return _u(center + noise * _u(rng.normal(size=(n, D))))

    known = [(s, f"{supers[s]}_known_{j:02d}", sub_center(s)) for s in range(3) for j in range(k_per_super)]
    novel = [(s, f"{supers[s]}_novel_{j:02d}", sub_center(s)) for s in range(3) for j in range(novel_per_super)]

    def far_center(i):  # half of the far categories sit near a seen superclass
        base = _u(rng.normal(size=D))
        return _u(base + (0.9 * sc[i % 3] if i % 2 == 0 else 0.0))

    far_test = [(f"far_test_{i:02d}", far_center(i)) for i in range(n_far_test)]
    far_ext = [(f"far_ext_{i:02d}", far_center(i + 100)) for i in range(n_far_ext)]

    cdir = os.path.join(out_dir, "cache", encoder)
    os.makedirs(cdir, exist_ok=True)
    # train
    rows, X = [], []
    for s, nm, c in known:
        X.append(img(c, n_train_img))
        rows += [(f"train/{nm}_{i}.png", supers[s], nm) for i in range(n_train_img)]
    X = np.vstack(X)
    pd.DataFrame(rows, columns=["path", "superclass", "subclass"]).to_csv(os.path.join(out_dir, "train.csv"), index=False)
    np.save(os.path.join(cdir, "train.npy"), X.astype(np.float32))
    # test with the handout's mixture
    n_seen, n_near = int(0.2125 * n_test), int(0.5049 * n_test)
    n_far = n_test - n_seen - n_near
    parts, lab = [], []
    for _ in range(n_seen):
        s, nm, c = known[rng.integers(len(known))]
        parts.append(img(c, 1)); lab.append((supers[s], nm))
    for _ in range(n_near):
        s, nm, c = novel[rng.integers(len(novel))]
        parts.append(img(c, 1)); lab.append((supers[s], "novel"))
    for _ in range(n_far):
        nm, c = far_test[rng.integers(len(far_test))]
        parts.append(img(c, 1)); lab.append(("novel", "novel"))
    perm = rng.permutation(n_test)
    Xt = np.vstack(parts)[perm]
    lab = [lab[i] for i in perm]
    np.save(os.path.join(cdir, "test.npy"), Xt.astype(np.float32))
    pd.DataFrame({"id": np.arange(n_test), "path": [f"test/{i}.png" for i in range(n_test)]}).to_csv(
        os.path.join(out_dir, "test.csv"), index=False)
    pd.DataFrame({"id": np.arange(n_test), "superclass": [l[0] for l in lab],
                  "subclass": [l[1] for l in lab]}).to_csv(os.path.join(out_dir, "test_labels.csv"), index=False)
    # external (different far categories than the test ones)
    Xe = np.vstack([img(c, n_ext_img) for _, c in far_ext])
    np.save(os.path.join(cdir, "external.npy"), Xe.astype(np.float32))

    # text tower: names embed near their class centre
    def temb(c):
        return _u(c + 0.35 * _u(rng.normal(size=D)))

    names, embs = [], []

    def add(n, e):
        names.append(n); embs.append(e)

    for s, nm, c in known:
        add(nm, temb(c))
    sib = {sn: [] for sn in supers}
    for s, nm, c in known:  # raw WordNet-like lists contain the known names; they get blocked
        sib[supers[s]].append({"name": nm + " raw", "blocks": [nm]})
        add(nm + " raw", temb(c))
    for s, nm, c in novel:
        if rng.random() < text_coverage:
            sib[supers[s]].append({"name": nm, "blocks": []}); add(nm, temb(c))
    for s in range(3):
        for j in range(15):  # distractor siblings that match no test class
            nm = f"{supers[s]}_distractor_{j:02d}"
            sib[supers[s]].append({"name": nm, "blocks": []}); add(nm, temb(sub_center(s)))
    other = []
    for nm, c in far_test + far_ext:
        if rng.random() < 0.6:
            other.append(nm); add(nm, temb(c))
    for j in range(100):
        nm = f"other_{j:03d}"; other.append(nm); add(nm, temb(far_center(j + 500)))
    np.savez(os.path.join(cdir, "text.npz"), names=np.array([display_name(n) for n in names]),
             emb=np.vstack(embs).astype(np.float32))
    json.dump({"siblings": sib, "other": other}, open(os.path.join(out_dir, "vocab.json"), "w"), indent=1)

    cfg = {
        "data": {"encoder": encoder, "tag": "", "cache_dir": os.path.join(out_dir, "cache"),
                 "train_manifest": os.path.join(out_dir, "train.csv"),
                 "test_manifest": os.path.join(out_dir, "test.csv"),
                 "test_labels": os.path.join(out_dir, "test_labels.csv"),
                 "vocab": os.path.join(out_dir, "vocab.json"),
                 "columns": {"path": "path", "superclass": "superclass", "subclass": "subclass", "id": "id"}},
        "run": {"out_dir": os.path.join(out_dir, "results"), "n_outer": 3, "seed": 0},
    }
    return cfg
