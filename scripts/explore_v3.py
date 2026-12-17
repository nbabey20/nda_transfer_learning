#!/usr/bin/env python
"""Validation experiments behind the third model version. Training data and outside images only.

  python scripts/explore_v3.py --config configs/v2_dfn.yaml --out experiments/v3 [--cache-dir ...]

Part 1, prompt wording: the same vocabulary embedded with four wordings (see extract_text_variants.py).
        For each: zero-shot accuracy of the text classifier on the training images, and validation of
        gates on text alone and on the full evidence.
Part 2, fold size: gates trained with 2, 3, 6 or 10 inner folds. More folds means the fold models are
        closer to the deployed model, so the scores should drift less.
Part 3, grid: with 10 folds, heads on one or two encoders and several sets of gate evidence.
Part 4, seeds: the steps from v2 to v3 one at a time, repeated over several seeds (the seed changes
        which subclasses and outside categories are held out), to see how much of each difference is noise.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

from hoc.methods import Context, TreeMethod
from hoc.runner import load_cfg, load_world, method_setup, run_methods

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--cache-dir")
ap.add_argument("--parts", nargs="+", default=["text", "folds"])
ap.add_argument("--text-name", default="text", help="wording used in the fold-size part")
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
a = ap.parse_args()

cfg = load_cfg(a.config)
dcfg = dict(cfg["data"])
if a.cache_dir:
    dcfg["cache_dir"] = a.cache_dir
base, _ = method_setup(cfg)
rcfg = cfg.get("run", {})
n_outer, seed = rcfg.get("n_outer", 3), rcfg.get("seed", 0)
os.makedirs(a.out, exist_ok=True)
FULL, NOMAHA = ("conf", "dist", "text"), ("conf", "knn", "text")

if "text" in a.parts:
    frames = []
    for wording in ("generic", "superword", "control", "gen"):
        d = {**dcfg, "text_name": f"text_{wording}"}
        data, ext, text, groups, ext_val = load_world(d, verbose=False)
        sims = text._img(data.X) @ text.T[text.sub_idx].T                 # image vs the 87 known names
        pred = sims.argmax(1)
        zs_sub, zs_sup = float(np.mean(pred == data.y_sub)), float(np.mean(data.parent[pred] == data.y_super))
        print(f"\n== wording: {wording} | zero-shot on training images: subclass {zs_sub:.3f}, superclass {zs_sup:.3f}")
        t = run_methods({"text only": TreeMethod(base.but(evidence=("text",))),
                         "conf+dist+text": TreeMethod(base.but(evidence=FULL)),
                         "conf+knn+text": TreeMethod(base.but(evidence=NOMAHA))},
                        data, ext, Context(text, groups, ext_val), n_outer, seed)
        t.insert(0, "wording", wording)
        t["zero_shot_sub_acc"], t["zero_shot_super_acc"] = zs_sub, zs_sup
        frames.append(t)
        pd.concat(frames).to_csv(os.path.join(a.out, "prompt_wording.csv"), index=False)

if "folds" in a.parts:
    d = {**dcfg, "text_name": a.text_name}
    data, ext, text, groups, ext_val = load_world(d, verbose=False)
    frames = []
    for n in (2, 3, 6, 10):
        print(f"\n== inner folds: {n}")
        t = run_methods({"conf+dist+text": TreeMethod(base.but(evidence=FULL, n_inner=n)),
                         "conf+knn+text": TreeMethod(base.but(evidence=NOMAHA, n_inner=n))},
                        data, ext, Context(text, groups, ext_val), n_outer, seed)
        t.insert(0, "inner_folds", n)
        frames.append(t)
        pd.concat(frames).to_csv(os.path.join(a.out, "fold_size_generic_wording.csv"), index=False)
TWO = ["dfn_h14", "dinov2_l14"]


def world(encoders):
    data, ext, text, groups, ext_val = load_world({**dcfg, "encoders": encoders}, verbose=False)
    return data, ext, Context(text, groups, ext_val)


if "grid" in a.parts:
    frames = []
    for label, encoders, sets in (
            ("DFN heads", ["dfn_h14"], {"conf+knn+text": NOMAHA, "conf+dist+text": FULL}),
            ("DFN + DINOv2 heads", TWO, {"conf+knn+text": NOMAHA, "conf+dist+text": FULL,
                                         "conf+knn+knn2+text": ("conf", "knn", "knn2", "text"),
                                         "all (both Mahalanobis)": ("conf", "dist", "dist2", "text")})):
        data, ext, ctx = world(encoders)
        print(f"\n== {label}, 10 inner folds")
        t = run_methods({k: TreeMethod(base.but(evidence=ev, n_inner=10)) for k, ev in sets.items()},
                        data, ext, ctx, n_outer, seed)
        t.insert(0, "inner_folds", 10)
        t.insert(0, "heads", label)
        frames.append(t)
        pd.concat(frames).to_csv(os.path.join(a.out, "final_grid_10_folds.csv"), index=False)

if "seeds" in a.parts:
    steps = [  # name, encoders for the heads, inner folds, gate evidence
        ("v2 as submitted: DFN heads, 3 folds, conf+dist+text", ["dfn_h14"], 3, FULL),
        ("drop Mahalanobis: DFN heads, 3 folds, conf+knn+text", ["dfn_h14"], 3, NOMAHA),
        ("10 folds: DFN heads, conf+knn+text", ["dfn_h14"], 10, NOMAHA),
        ("v3: DFN + DINOv2 heads, 10 folds, conf+knn+text", TWO, 10, NOMAHA),
        ("v3 with Mahalanobis: DFN + DINOv2 heads, 10 folds, conf+dist+text", TWO, 10, FULL),
        ("v2 two encoders: DFN + DINOv2 heads, 3 folds, all evidence", TWO, 3, ("conf", "dist", "dist2", "text")),
        # added after the v3 leaderboard row: only the novel-subclass gates change; far gate as in v2
        ("v4: DFN heads, 10 folds, near conf+knn+text, far conf+dist+text", ["dfn_h14"], 10, NOMAHA, FULL),
    ]
    worlds = {False: world(["dfn_h14"]), True: world(TWO)}
    spath = os.path.join(a.out, "seeds.csv")
    frames = [pd.read_csv(spath)] if os.path.exists(spath) else []       # rows already there are kept
    done = set(zip(frames[0]["seed"], frames[0]["method"])) if frames else set()
    for sd in a.seeds:
        print(f"\n== seed {sd}")
        for name, encoders, n_inner, ev, *far in steps:
            if (sd, name) in done:
                continue
            data, ext, ctx = worlds[len(encoders) > 1]
            t = run_methods({name: TreeMethod(base.but(evidence=ev, n_inner=n_inner, seed=sd,
                                                        far_evidence=far[0] if far else ()))},
                            data, ext, ctx, n_outer, sd)
            t.insert(0, "seed", sd)
            frames.append(t)
            pd.concat(frames).to_csv(spath, index=False)
if "seeds" in a.parts or "seeds-summary" in a.parts:      # "seeds-summary" only reads seeds.csv, fits nothing
    allr = pd.read_csv(os.path.join(a.out, "seeds.csv"))
    cols = ["super_acc", "super_acc_seen", "super_acc_unseen", "sub_acc", "sub_acc_seen", "sub_acc_unseen"]
    order = list(dict.fromkeys(allr["method"]))
    summ = allr.groupby("method")[cols].agg(["mean", "std"]).loc[order]
    summ.columns = [f"{c}_{k}" for c, k in summ.columns]
    ref = allr[allr.method == order[0]].set_index("seed")[cols]
    for name in order:                      # difference to v2 on the same seed
        d = allr[allr.method == name].set_index("seed")[cols] - ref
        for c in ("super_acc", "sub_acc"):
            summ.loc[name, f"{c}_diff_to_v2_mean"] = d[c].mean()
            summ.loc[name, f"{c}_diff_to_v2_min"] = d[c].min()
            summ.loc[name, f"{c}_diff_to_v2_max"] = d[c].max()
    summ.insert(0, "seeds", allr.groupby("method")["seed"].nunique().loc[order])
    summ.to_csv(os.path.join(a.out, "seeds_summary.csv"))
    show = [c for c in summ.columns if c.startswith(("super_acc_mean", "sub_acc_mean", "sub_acc_std", "sub_acc_diff"))]
    print(pd.concat([summ[["seeds"]], (summ[show] * 100).round(2)], axis=1).to_string())

print(f"\nwrote tables to {a.out}/")
