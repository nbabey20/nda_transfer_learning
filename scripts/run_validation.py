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
ap.add_argument("--cache-dir", help="override data.cache_dir (where the cached embeddings are)")
ap.add_argument("--only", nargs="*", help="subset of versions to run")
ap.add_argument("--ablate", nargs="*", default=[],
                choices=["evidence", "routing", "prior", "encoder", "upsample", "ladder"])
ap.add_argument("--skip-main", action="store_true", help="only run the requested ablations")
ap.add_argument("--n-outer", type=int)
args = ap.parse_args()

cfg = load_cfg(args.config)
dcfg, rcfg = cfg["data"], cfg.get("run", {})
if args.cache_dir:
    dcfg["cache_dir"] = args.cache_dir
out = rcfg.get("out_dir", "results")
os.makedirs(out, exist_ok=True)
n_outer, seed = args.n_outer or rcfg.get("n_outer", 3), rcfg.get("seed", 0)
base, perms = method_setup(cfg)
print("permissions:", perms)

data, ext, text, groups, ext_val = load_world(dcfg)
ctx = Context(text, groups, ext_val)
print(f"train: {len(data.X)} images, {data.S} superclasses, {data.K} subclasses; embedding "
      f"{data.X.shape[1]}-d from {[b[0] for b in data.blocks]}; external: {len(ext)}"
      + (f"; separate far-novel validation set: {len(ext_val)}" if ext_val is not None else ""))


def versions_for(b, d, t, p):
    return make_versions(b, have_text=t is not None, allow_test_prior=p["test_prior"],
                         allow_test_discriminator=p["test_discriminator"], n_blocks=len(d.blocks))


# everything needed to describe this run in the write-up
import dataclasses
import datetime
import platform
import subprocess

import numpy
import scipy
import sklearn
import yaml

try:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                            cwd=os.path.join(os.path.dirname(__file__), "..")).stdout.strip() or None
except Exception:
    commit = None
registry = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), "..", "configs", "encoders.yaml")))
json.dump({
    "time_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    "config_path": args.config, "config": cfg, "permissions": perms,
    "method_defaults": dataclasses.asdict(base), "git_commit": commit,
    "encoders": {b[0]: registry.get(b[0]) for b in data.blocks},
    "data": {"n_train": int(len(data.X)), "superclasses": data.S, "subclasses": data.K,
             "embedding_dim": int(data.X.shape[1]), "blocks": [list(b) for b in data.blocks],
             "n_external": int(len(ext)),
             "external_categories": None if groups is None else int(len(set(groups))),
             "n_external_val": None if ext_val is None else int(len(ext_val))},
    "vocabulary": None if text is None else {
        "siblings": {data.super_names[s]: len(v) for s, v in text.sib.items()},
        "other": int(len(text.other)), "coverage_of_training_names": text.coverage()},
    "versions": {"python": platform.python_version(), "numpy": numpy.__version__,
                 "scipy": scipy.__version__, "sklearn": sklearn.__version__},
    "host": platform.platform(), "n_outer": n_outer, "seed": seed,
}, open(os.path.join(out, "run_info.json"), "w"), indent=1, default=str)

if not args.skip_main:
    print("\n== main table (simulated test mixture, 21/50/28) ==")
    versions = versions_for(base, data, text, perms)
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

plain = ("conf", "dist") + (("dist2",) if len(data.blocks) > 1 else ())
v3 = base.but(evidence=plain)
if "evidence" in args.ablate:
    print("\n== gate evidence (around V3) ==")
    ev = {"conf": ("conf",), "dist": ("dist",), "conf+dist": ("conf", "dist")}
    if len(data.blocks) > 1:
        ev.update({"dist2": ("dist2",), "conf+dist+dist2": plain})
    if text is not None:
        ev.update({"text": ("text",), "all": plain + ("text",)})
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
            dd, ee, tt, gg, vv = load_world(d2)
        except FileNotFoundError as e:
            print("  skipped:", e)
            continue
        c2 = Context(tt, gg, vv)
        vs = versions_for(base, dd, tt, perms)
        ms = {k: vs[k] for k in ("V3", "V4") if k in vs}
        t = run_methods(ms, dd, ee, c2, n_outer, seed, label=f"{enc}{tag} ")
        t.insert(0, "encoder", f"{enc}{tag}")
        frames.append(t)
    if frames:
        pd.concat(frames).to_csv(os.path.join(out, "ablation_encoder.csv"), index=False)
if "ladder" in args.ablate:
    # Each row changes the data settings and/or method settings and reports one version, so the table
    # reads as a ladder from the first architecture to the second.
    frames = []
    for row in cfg.get("ladder", []):
        d2 = {**dcfg, **(row.get("data") or {})}
        for k in ("encoder", "encoders"):          # a row that names encoders replaces the base choice
            if k in (row.get("data") or {}):
                d2.pop("encoders" if k == "encoder" else "encoder", None)
        c2 = {**cfg, "data": d2, "method": {**(cfg.get("method") or {}), **(row.get("method") or {})}}
        b2, p2 = method_setup(c2)
        print(f"\n== ladder row {row['name']}: {row.get('description', '')} ==")
        try:
            dd, ee, tt, gg, vv = load_world(d2)
        except FileNotFoundError as e:
            print("  skipped:", e)
            continue
        vs = versions_for(b2, dd, tt, p2)
        names = row.get("versions") or (["V4"] if "V4" in vs else ["V3"])
        t = run_methods({n: vs[n] for n in names}, dd, ee, Context(tt, gg, vv), n_outer, seed,
                        label=f"{row['name']} ")
        t.insert(0, "row", row["name"])
        t.insert(1, "description", row.get("description", ""))
        t.insert(2, "encoders", "+".join(b[0] for b in dd.blocks))
        t.insert(3, "far_validation", "separate external set" if vv is not None else
                 ("held-out external categories" if gg is not None else "external images (shared categories)"))
        frames.append(t)
        pd.concat(frames).to_csv(os.path.join(out, "ablation_ladder.csv"), index=False)
print(f"\nTables written to {out}/")
