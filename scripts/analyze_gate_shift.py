#!/usr/bin/env python
"""Why does a gate behave differently when deployed than when it was trained?

A novel-subclass gate is TRAINED on scores from inner-fold models (some subclasses held out, 75% of the
images of the rest) and DEPLOYED on scores from the model fitted on the whole training split. This
script measures, for every score the gate sees, how far its distribution moves between the two
conditions, and what that does to the gate's decisions. Training data only: no test image is read.

  python scripts/analyze_gate_shift.py --config configs/v2.yaml --out experiments/v2

Writes gate_shift_features.csv (one row per score) and gate_shift_decisions.csv (one row per evidence set).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from hoc.folds import split_subclasses, val_split
from hoc.gates import EV_COLS, Gate, select
from hoc.methods import Context, _near_feats
from hoc.runner import load_cfg, load_world, method_setup
from hoc.utils import logit

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--cache-dir", help="override data.cache_dir")
ap.add_argument("--vocab", help="override data.vocab")
ap.add_argument("--n-inner", type=int, help="override the number of inner folds the gates are trained with")
ap.add_argument("--text-name", help="override data.text_name")
a = ap.parse_args()

cfg = load_cfg(a.config)
dcfg = dict(cfg["data"])
if a.cache_dir:
    dcfg["cache_dir"] = a.cache_dir
if a.vocab:
    dcfg["vocab"] = a.vocab
if a.text_name:
    dcfg["text_name"] = a.text_name
base, _ = method_setup(cfg)
if a.n_inner:
    base = base.but(n_inner=a.n_inner)
n_outer, seed = cfg.get("run", {}).get("n_outer", 3), cfg.get("run", {}).get("seed", 0)
data, ext, text, groups, _ = load_world(dcfg, need_ext=False, verbose=False)
ctx = Context(text, groups)
S = data.S
cols = EV_COLS["conf"] + EV_COLS["dist"] + (EV_COLS["dist2"] if len(data.blocks) > 1 else []) + (["text"] if text else [])
print(f"encoders: {[b[0] for b in data.blocks]}; scores: {cols}")


def stack(parts):
    return {c: np.concatenate([p[c] for p in parts]) for c in cols}


train_neg, train_pos, dep_neg, dep_pos = [], [], [], []
by_super = {s: dict(tn=[], tp=[], dn=[], dp=[]) for s in range(S)}
rng_outer = np.random.default_rng(seed)
outer_fold = split_subclasses(data.parent, n_outer, rng_outer, data.kept)
for f in range(n_outer):
    held = outer_fold == f
    rows = data.kept[data.y_sub] & ~held[data.y_sub]
    val = val_split(data.y_sub, rows, 0.25, rng_outer)
    train = data.subset(rows & ~val)
    scale = text.fit_scale(train.X, train.y_sub, train.kept) if text else None

    # deployment condition: the model fitted on the whole training split of this outer fold
    bb = ctx.backbone(train, list(range(S)), base)
    for s in range(S):
        neg = data.X[val & (data.y_super == s)]                       # seen subclasses, held-out images
        pos = data.X[held[data.y_sub] & (data.y_super == s)]          # subclasses the model never saw
        fn, fp = _near_feats(ctx, bb, neg, s, scale), _near_feats(ctx, bb, pos, s, scale)
        dep_neg.append(fn); dep_pos.append(fp)
        by_super[s]["dn"].append(fn); by_super[s]["dp"].append(fp)

    # training condition: exactly what TreeModel._train_gates does inside `train`
    rng = np.random.default_rng([base.seed, int(train.signature[:8], 16), 2])
    inner = split_subclasses(train.parent, base.n_inner, rng, train.kept)
    for g in range(base.n_inner):
        h = inner == g
        kept_g = train.kept & ~h
        r = kept_g[train.y_sub]
        v = val_split(train.y_sub, r, base.val_frac, rng)
        d_tr = train.subset(r & ~v)
        bb_g = ctx.backbone(d_tr, list(range(S)), base)
        for s in range(S):
            neg = train.X[v & (train.y_super == s)]
            pos = train.X[h[train.y_sub] & (train.y_super == s)]
            fn, fp = _near_feats(ctx, bb_g, neg, s, scale), _near_feats(ctx, bb_g, pos, s, scale)
            train_neg.append(fn); train_pos.append(fp)
            by_super[s]["tn"].append(fn); by_super[s]["tp"].append(fp)
    print(f"outer fold {f} done", flush=True)

TN, TP, DN, DP = map(stack, (train_neg, train_pos, dep_neg, dep_pos))
rows = []
for c in cols:
    sd = np.sqrt(0.5 * (TN[c].var() + TP[c].var()))                    # pooled within-class spread at training time
    gap = (TP[c].mean() - TN[c].mean()) / sd                            # how far apart novel and seen sit when training
    rows.append({
        "score": c,
        "train_gap_novel_minus_seen": gap,
        "shift_seen": (DN[c].mean() - TN[c].mean()) / sd,               # deployment minus training, seen images
        "shift_novel": (DP[c].mean() - TP[c].mean()) / sd,              # deployment minus training, novel images
        "auroc_training": roc_auc_score(np.r_[np.zeros(len(TN[c])), np.ones(len(TP[c]))], np.r_[TN[c], TP[c]]),
        "auroc_deployed": roc_auc_score(np.r_[np.zeros(len(DN[c])), np.ones(len(DP[c]))], np.r_[DN[c], DP[c]]),
    })
feat = pd.DataFrame(rows)
# a shift expressed as a fraction of the novel-vs-seen gap: -1 means novel images at deployment look
# like seen images did at training time
feat["novel_shift_as_fraction_of_gap"] = feat["shift_novel"] / feat["train_gap_novel_minus_seen"]

ev_sets = {"conf": ("conf",), "dist": ("dist",), "conf+dist": ("conf", "dist")}
if len(data.blocks) > 1:
    ev_sets.update({"dist2": ("dist2",), "conf+dist+dist2": ("conf", "dist", "dist2")})
if text:
    ev_sets["conf+dist+text"] = ("conf", "dist", "text")
    if len(data.blocks) > 1:
        ev_sets["all"] = ("conf", "dist", "dist2", "text")
dec = []
for name, ev in ev_sets.items():
    tr_fpr, tr_tpr, dp_fpr, dp_tpr = [], [], [], []
    for s in range(S):
        b = by_super[s]
        tn, tp, dn, dp = (stack(b[k]) for k in ("tn", "tp", "dn", "dp"))
        F = np.vstack([select(tn, ev), select(tp, ev)])
        y = np.r_[np.zeros(len(tn[cols[0]])), np.ones(len(tp[cols[0]]))]
        g = Gate(ev, base.gate_C).fit(F, y)
        shift = logit(base.near_prior) - logit(g.train_prior)
        tr_fpr.append(np.mean(g.logit(select(tn, ev)) + shift > 0)); tr_tpr.append(np.mean(g.logit(select(tp, ev)) + shift > 0))
        dp_fpr.append(np.mean(g.logit(select(dn, ev)) + shift > 0)); dp_tpr.append(np.mean(g.logit(select(dp, ev)) + shift > 0))
    dec.append({"evidence": name,
                "seen_called_novel_training": np.mean(tr_fpr), "seen_called_novel_deployed": np.mean(dp_fpr),
                "novel_caught_training": np.mean(tr_tpr), "novel_caught_deployed": np.mean(dp_tpr)})
dec = pd.DataFrame(dec)
dec["novel_caught_change"] = dec["novel_caught_deployed"] - dec["novel_caught_training"]

os.makedirs(a.out, exist_ok=True)
feat.to_csv(os.path.join(a.out, "gate_shift_features.csv"), index=False)
dec.to_csv(os.path.join(a.out, "gate_shift_decisions.csv"), index=False)
pd.set_option("display.width", 220)
print("\nper score (shifts in units of the training-time spread; positive = looks more novel):")
print(feat.round(3).to_string(index=False))
print("\nper evidence set (gate fitted on training-condition scores, threshold at the test prior):")
print(dec.round(3).to_string(index=False))
print(f"\nwrote {a.out}/gate_shift_features.csv and gate_shift_decisions.csv")
