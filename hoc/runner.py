"""Shared plumbing for the CLI scripts."""
import os

import numpy as np
import pandas as pd
import yaml

from .data import emb_dir, load_external, load_test, load_train
from .methods import Context
from .text import TextBank
from .validate import outer_validation, summarize

MAIN_KEYS = ["super_acc", "super_acc_seen", "super_acc_unseen", "super_ce",
             "sub_acc", "sub_acc_seen", "sub_acc_unseen", "sub_ce"]


def load_cfg(path):
    return yaml.safe_load(open(path))


def load_world(dcfg, need_ext=True, verbose=True):
    data = load_train(dcfg)
    ext = load_external(dcfg)
    if need_ext and ext is None:
        raise FileNotFoundError(
            f"{os.path.join(emb_dir(dcfg), 'external.npy')} missing. Build far-novel images with "
            f"scripts/make_external.py and embed them (extract_embeddings.py --split external).")
    text = None
    tpath = os.path.join(emb_dir(dcfg), "text.npz")
    if os.path.exists(tpath) and dcfg.get("vocab") and os.path.exists(dcfg["vocab"]):
        text = TextBank(tpath, dcfg["vocab"], data.sub_names, data.parent, data.super_names)
        if verbose:
            print(f"text bank loaded; raw-vocabulary coverage of training subclass names: {text.coverage():.2f}")
    elif verbose:
        print("no text bank for this encoder: text evidence (V4, text ablations) unavailable")
    return data, ext, text


def run_methods(methods, data, ext, ctx, n_outer, seed, label=""):
    rows = []
    for name, m in methods.items():
        res = outer_validation(m, data, ext, ctx, n_outer, seed, verbose=False)
        met, per_super = summarize(res)
        row = {"method": name, **met}
        for s, v in per_super.items():
            row[f"sub_acc[{data.super_names[s]}]"] = v
        rows.append(row)
        print(f"  {label}{name:<22} super acc {met['super_acc']:.3f} ce {met['super_ce']:.3f} | "
              f"sub acc {met['sub_acc']:.3f} (seen {met['sub_acc_seen']:.3f} / unseen {met['sub_acc_unseen']:.3f}) "
              f"ce {met['sub_ce']:.3f}", flush=True)
    return pd.DataFrame(rows)
