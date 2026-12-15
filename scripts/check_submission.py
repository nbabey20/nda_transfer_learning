#!/usr/bin/env python
"""Check a leaderboard file before uploading it. Reads the file only; nothing is trained or uploaded.

  python scripts/check_submission.py --file submissions/best/submission.csv --config configs/real.yaml

Checks: exactly the columns image, superclass_index, subclass_index; one row per test image
(data.expected_test_rows and the test manifest); indices inside the ranges of the mapping files;
and that every novel-superclass row also predicts the novel subclass.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd

from hoc.runner import load_cfg
from hoc.submission import check_submission

ap = argparse.ArgumentParser()
ap.add_argument("--file", required=True)
ap.add_argument("--config", required=True)
a = ap.parse_args()

dcfg = load_cfg(a.config)["data"]
ci = json.load(open(dcfg["class_index"]))
df = pd.read_csv(a.file)
images = None
if os.path.exists(dcfg["test_manifest"]):
    images = pd.read_csv(dcfg["test_manifest"])[dcfg.get("columns", {}).get("id", "id")]
problems = check_submission(df, ci["novel_super"], ci["novel_sub"], dcfg.get("expected_test_rows"), images)
if problems:
    print(f"NOT READY: {a.file}")
    for p in problems:
        print("  -", p)
    sys.exit(1)
sup = df["superclass_index"].value_counts(normalize=True).sort_index().round(3).to_dict()
print(f"OK: {a.file} ({len(df)} rows)")
print(f"  superclass shares: {sup}  (novel = {ci['novel_super']})")
print(f"  novel subclass share: {(df['subclass_index'] == ci['novel_sub']).mean():.3f}  (novel = {ci['novel_sub']})")
