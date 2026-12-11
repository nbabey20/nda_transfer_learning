#!/usr/bin/env python
"""Fit one version on ALL training data, predict the test set, write the submission files.

  python scripts/make_submission.py --config configs/default.yaml --version V3 --out submissions/v3
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

from hoc.config import MethodCfg
from hoc.data import load_test
from hoc.methods import Context, make_versions
from hoc.metrics import evaluate
from hoc.runner import load_cfg, load_world
from hoc.tree import mix_uniform
from hoc.validate import outer_validation, tune_eps

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--version", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--eps", default="auto", help="'auto' (tune on simulated test) or 'e_super,e_sub'")
args = ap.parse_args()

cfg = load_cfg(args.config)
dcfg, rcfg = cfg["data"], cfg.get("run", {})
seed = rcfg.get("seed", 0)
base = MethodCfg(**cfg.get("method", {}), seed=seed) if cfg.get("method") else MethodCfg(seed=seed)
data, ext, text = load_world(dcfg)
ctx = Context(text)
method = make_versions(base, have_text=text is not None)[args.version]

if args.eps == "auto":
    print("tuning uniform-mixing weights on the simulated test mixture ...")
    eps = tune_eps(outer_validation(method, data, ext, ctx, rcfg.get("n_outer", 3), seed, verbose=False))
else:
    eps = tuple(float(x) for x in args.eps.split(","))
print(f"mixing weights: super {eps[0]}, sub {eps[1]}")

print("fitting on the full training set ...")
model = method.fit(data, ext, ctx)
Xt, ids = load_test(dcfg)
Ps, Pb = model.predict(Xt)
fe = getattr(model, "fixed_eps", None) or eps
Ps = mix_uniform(Ps, np.ones(Ps.shape[1], bool), fe[0])
Pb = mix_uniform(Pb, model.valid_sub, fe[1])
if getattr(model, "info", None):
    print("diagnostics:", {k: round(float(v), 3) if not isinstance(v, bool) else v for k, v in model.info.items()})

os.makedirs(args.out, exist_ok=True)
sup_lab = np.array(data.super_names + ["novel"])
sub_lab = np.array(data.sub_names + ["novel"])
sub = pd.DataFrame({"id": ids, "superclass": sup_lab[Ps.argmax(1)], "subclass": sub_lab[Pb.argmax(1)]})
probs = pd.concat([sub,
                   pd.DataFrame(Ps, columns=[f"p_super[{n}]" for n in sup_lab]),
                   pd.DataFrame(Pb, columns=[f"p_sub[{n}]" for n in sub_lab])], axis=1)
sub.to_csv(os.path.join(args.out, "predictions.csv"), index=False)
probs.to_csv(os.path.join(args.out, "probabilities.csv"), index=False)
np.savez_compressed(os.path.join(args.out, "probabilities.npz"), P_super=Ps, P_sub=Pb, ids=ids,
                    super_labels=sup_lab, sub_labels=sub_lab)
print(f"wrote {args.out}/predictions.csv, probabilities.csv, probabilities.npz")
print(f"predicted shares: seen sub {np.mean(Pb.argmax(1) < data.K):.3f}, "
      f"novel super {np.mean(Ps.argmax(1) == data.S):.3f}  (test mixture says 0.213 / 0.283)")

lp = dcfg.get("test_labels")
if lp and os.path.exists(lp):
    L = pd.read_csv(lp)
    ys = np.array([data.S if s == "novel" else data.super_names.index(s) for s in L["superclass"]])
    yb = np.array([data.K if s == "novel" or s not in data.sub_names else data.sub_names.index(s)
                   for s in L["subclass"]])
    m = evaluate(Ps, Pb, ys, yb)
    print("test-label evaluation:", {k: round(v, 4) for k, v in m.items()})
    pd.DataFrame([m]).to_csv(os.path.join(args.out, "test_metrics.csv"), index=False)
