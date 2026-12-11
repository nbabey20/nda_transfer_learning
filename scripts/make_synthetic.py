#!/usr/bin/env python
"""Create synthetic cached embeddings + manifests + config, to test the whole pipeline offline."""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import yaml

from hoc.synthetic import make_synthetic

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data/synthetic")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
cfg = make_synthetic(a.out, seed=a.seed)
path = os.path.join(a.out, "config.yaml")
yaml.safe_dump(cfg, open(path, "w"))
print(f"wrote {a.out}/ and {path}\nnext: python scripts/run_validation.py --config {path} --ablate evidence routing prior")
