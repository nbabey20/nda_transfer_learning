#!/usr/bin/env python
"""Run references + V0..V5 and the ablation tables on the simulated test mixture.

  python scripts/run_validation.py --config configs/default.yaml
  python scripts/run_validation.py --config configs/default.yaml --only V2 V3
  python scripts/run_validation.py --config configs/default.yaml --ablate evidence routing prior encoder
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd

from hoc.methods import Context, TreeMethod, make_versions
from hoc.runner import load_cfg, load_world, method_setup, pick_best, run_methods

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--only", nargs="*", help="subset of versions to run")
ap.add_argument("--ablate", nargs="*", default=[],
                choices=["evidence", "routing", "prior", "encoder", "upsample"])
ap.add_argument("--n-outer", type=int)
args = ap.parse_args()

cfg = load_cfg(args.config)
dcfg, rcfg = cfg["data"], cfg.get("run", {})
out = rcfg.get("out_dir", "results")
os.makedirs(out, exist_ok=True)
n_outer, seed = args.n_outer or rcfg.get("n_outer", 3), rcfg.get("seed", 0)
base, perms = method_setup(cfg)
print("permissions:", perms)

data, ext, text, groups = load_world(dcfg)
ctx = Context(text, groups)
print(f"train: {len(data.X)} images, {data.S} superclasses, {data.K} subclasses; external: {len(ext)}")

print("\n== main table (simulated test mixture, 21/50/28) ==")
versions = make_versions(base, have_text=text is not None, allow_test_prior=perms["test_prior"],
                         allow_test_discriminator=perms["test_discriminator"])
if args.only:
    versions = {k: v for k, v in versions.items() if k in args.only}
main = run_methods(versions, data, ext, ctx, n_outer, seed)
main.to_csv(os.path.join(out, "main_table.csv"), index=False)

# the leaderboard ranks by superclass accuracy, so that is the default selection metric
select_by = rcfg.get("select_by", "super_acc")
best, value = pick_best(main, select_by)
json.dump({"metric": select_by, "best": best, "value": value},
          open(os.path.join(out, "selection.json"), "w"), indent=1)
print(f"\nbest version by {select_by}: {best} ({value:.4f})  ->  make_submission.py --version auto")

v3 = base.but(evidence=("conf", "dist"))
if "evidence" in args.ablate:
    print("\n== gate evidence (around V3) ==")
    ev = {"conf": ("conf",), "dist": ("dist",), "conf+dist": ("conf", "dist")}
    if text is not None:
        ev.update({"text": ("text",), "conf+dist+text": ("conf", "dist", "text")})
    t = run_methods({f"evidence={k}": TreeMethod(v3.but(evidence=v)) for k, v in ev.items()},
                    data, ext, ctx, n_outer, seed)
    t.to_csv(os.path.join(out, "ablation_evidence.csv"), index=False)
if "routing" in args.ablate:
    print("\n== routing (question 4) ==")
    t = run_methods({f"routing={r}": TreeMethod(v3.but(routing=r)) for r in ("soft", "hard", "concat")},
                    data, ext, ctx, n_outer, seed)
    t.to_csv(os.path.join(out, "ablation_routing.csv"), index=False)
if "prior" in args.ablate:
    print("\n== prior correction (question 1) ==")
    modes = ("none", "published") + (("em",) if perms["test_prior"] else ())
    t = run_methods({f"prior={p}": TreeMethod(v3.but(prior_mode=p)) for p in modes},
                    data, ext, ctx, n_outer, seed)
    t.to_csv(os.path.join(out, "ablation_prior.csv"), index=False)
if "encoder" in args.ablate or "upsample" in args.ablate:
    abl = cfg.get("ablation", {})
    variants = []
    if "encoder" in args.ablate:
        variants += [(e, dcfg.get("tag", "")) for e in abl.get("encoders", [dcfg["encoder"]])]
    if "upsample" in args.ablate:
        variants += [(dcfg["encoder"], t) for t in abl.get("tags", [dcfg.get("tag", "")])]
    frames = []
    for enc, tag in variants:
        d2 = {**dcfg, "encoder": enc, "tag": tag}
        print(f"\n== encoder {enc}{tag} ==")
        try:
            dd, ee, tt, gg = load_world(d2)
        except FileNotFoundError as e:
            print("  skipped:", e)
            continue
        c2 = Context(tt, gg)
        ms = {"V3": TreeMethod(v3)}
        if tt is not None:
            ms["V4"] = TreeMethod(base.but(evidence=("conf", "dist", "text")))
        t = run_methods(ms, dd, ee, c2, n_outer, seed, label=f"{enc}{tag} ")
        t.insert(0, "encoder", f"{enc}{tag}")
        frames.append(t)
    if frames:
        pd.concat(frames).to_csv(os.path.join(out, "ablation_encoder.csv"), index=False)
print(f"\nTables written to {out}/")
