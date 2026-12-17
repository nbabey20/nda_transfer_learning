"""Shared plumbing for the CLI scripts."""
import os

import numpy as np
import pandas as pd
import yaml

from .config import MethodCfg
from .data import (emb_dir, encoders_of, load_external, load_external_groups, load_external_val,
                   load_test, load_train)
from .methods import Context
from .text import TextBank
from .validate import outer_validation, summarize

MAIN_KEYS = ["super_acc", "super_acc_seen", "super_acc_unseen", "super_ce",
             "sub_acc", "sub_acc_seen", "sub_acc_unseen", "sub_ce"]


def load_cfg(path):
    return yaml.safe_load(open(path))


# Course ruling (TA, 16 Dec): test images may be used for nothing except producing the predictions
# that are submitted; outside datasets may be used.
DEFAULT_PERMISSIONS = {
    "test_prior": False,          # estimating the novel shares from unlabeled test images (EM): NOT allowed
    "external_training": True,    # outside datasets may train the far gate: allowed
    "test_discriminator": False,  # training anything on the unlabeled test images (V5): NOT allowed
}


def method_setup(cfg):
    """(MethodCfg, permissions) from a config dict. `permissions` records what the course allows."""
    perms = {**DEFAULT_PERMISSIONS, **(cfg.get("permissions") or {})}
    kw = dict(cfg.get("method") or {})
    for k in ("evidence", "gate_evidence", "far_evidence", "far_gate_evidence"):
        if k in kw:
            kw[k] = tuple(kw[k])
    if not perms["external_training"]:
        kw["use_ext_for_far"] = False
    return MethodCfg(**kw, seed=(cfg.get("run") or {}).get("seed", 0)), perms


def pick_best(table, metric="super_acc"):
    """Best non-reference row of a results table by `metric` (higher is better unless it is a
    cross-entropy); ties broken by superclass cross-entropy."""
    cand = table[~table["method"].str.startswith("R_")]
    asc = metric.endswith("_ce")
    row = cand.sort_values([metric, "super_ce"], ascending=[asc, True]).iloc[0]
    return str(row["method"]), float(row[metric])


def load_world(dcfg, need_ext=True, verbose=True):
    data = load_train(dcfg)
    ext = load_external(dcfg)
    if need_ext and ext is None:
        raise FileNotFoundError(
            f"{os.path.join(emb_dir(dcfg), 'external.npy')} missing. Build far-novel images with "
            f"scripts/make_external.py and embed them (extract_embeddings.py --split external).")
    groups = None
    if ext is not None:
        groups = load_external_groups(dcfg, len(ext))
        if verbose and groups is None:
            print("external images have no category labels: validation splits them by image, so the "
                  "far-novel validation numbers share categories with far-gate training (optimistic)")
    ext_val = load_external_val(dcfg)
    text = None
    if dcfg.get("vocab") and os.path.exists(dcfg["vocab"]):
        for name, a, b in data.blocks:          # the first encoder that has a text tower supplies text scores
            enc = name if name != "all" else encoders_of(dcfg)[0]
            tpath = os.path.join(emb_dir(dcfg, enc), dcfg.get("text_name", "text") + ".npz")
            if os.path.exists(tpath):
                block = None if len(data.blocks) == 1 else (a, b)
                text = TextBank(tpath, dcfg["vocab"], data.sub_names, data.parent, data.super_names, block)
                if verbose:
                    print(f"text bank loaded from {enc}; raw-vocabulary coverage of training subclass "
                          f"names: {text.coverage():.2f}; 'other' names: {len(text.other)}")
                break
    if text is None and verbose:
        print("no text bank for these encoders: text evidence (V4, text ablations) unavailable")
    return data, ext, text, groups, ext_val


def run_methods(methods, data, ext, ctx, n_outer, seed, label=""):
    rows = []
    for name, m in methods.items():
        res = outer_validation(m, data, ext, ctx, n_outer, seed, verbose=False)
        met, per_super = summarize(res)
        row = {"method": name, **met}
        for s, v in per_super.items():
            row[f"sub_acc[{data.super_names[s]}]"] = v
        rows.append(row)
        print(f"  {label}{name:<22} super acc {met['super_acc']:.3f} "
              f"(seen {met['super_acc_seen']:.3f} / unseen {met['super_acc_unseen']:.3f}) ce {met['super_ce']:.3f} | "
              f"sub acc {met['sub_acc']:.3f} (seen {met['sub_acc_seen']:.3f} / unseen {met['sub_acc_unseen']:.3f}) "
              f"ce {met['sub_ce']:.3f}", flush=True)
        if "diag_far_acc_cv" in met:
            print(f"  {'':<{len(label) + 22}} held-out-superclass check of the far gate: AUROC "
                  f"{met['diag_far_auroc_cv']:.3f}, accuracy at the test prior {met['diag_far_acc_cv']:.3f}",
                  flush=True)
    return pd.DataFrame(rows)
