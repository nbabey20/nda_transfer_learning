#!/usr/bin/env python
"""Intervention test for the gate-drift explanation: if the drifting relative-Mahalanobis score is why
the two-encoder model calls too few subclasses novel, removing that score should bring the balance back.
Runs the usual validation (training data and outside images only) for a few evidence sets.

  python scripts/ablate_mahalanobis.py --config configs/v2.yaml --out experiments/v2
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hoc.methods import Context, TreeMethod
from hoc.runner import load_cfg, load_world, method_setup, run_methods

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--cache-dir", help="override data.cache_dir")
ap.add_argument("--vocab", help="override data.vocab")
ap.add_argument("--external-manifest", help="override data.external_manifest")
a = ap.parse_args()

cfg = load_cfg(a.config)
dcfg = dict(cfg["data"])
for k, v in (("cache_dir", a.cache_dir), ("vocab", a.vocab), ("external_manifest", a.external_manifest)):
    if v:
        dcfg[k] = v
base, _ = method_setup(cfg)
rcfg = cfg.get("run", {})
data, ext, text, groups, ext_val = load_world(dcfg)
two = len(data.blocks) > 1
sets = {"conf+dist+text (both scores of encoder 1)": ("conf", "dist", "text")}
if two:
    sets.update({
        "all: + kNN and Mahalanobis of encoder 2": ("conf", "dist", "dist2", "text"),
        "all, without encoder 2 Mahalanobis": ("conf", "dist", "knn2", "text"),
        "all, without any Mahalanobis": ("conf", "knn", "knn2", "text"),
    })
sets["without Mahalanobis, encoder 1 only"] = ("conf", "knn", "text")
t = run_methods({k: TreeMethod(base.but(evidence=v)) for k, v in sets.items()}, data, ext,
                Context(text, groups, ext_val), rcfg.get("n_outer", 3), rcfg.get("seed", 0))
os.makedirs(a.out, exist_ok=True)
t.to_csv(os.path.join(a.out, "ablation_mahalanobis.csv"), index=False)
print(f"wrote {a.out}/ablation_mahalanobis.csv")
