#!/usr/bin/env python
"""Turn the released competition files into the manifests this repo uses.

  python scripts/prepare_data.py --data-dir ../data --out data --expected-test-rows 11180

Reads   <data-dir>/train_data.csv               image, superclass_index, subclass_index, description
        <data-dir>/superclass_mapping.csv       index, class
        <data-dir>/subclass_mapping.csv         index, class
        <data-dir>/train_images/  <data-dir>/test_images/
Writes  <out>/train.csv         path, superclass, subclass, superclass_index, subclass_index, full_name
        <out>/test.csv          id, path   (every test image found on disk, in numeric order)
        <out>/class_index.json  class name -> leaderboard index, and the novel indices

The test set is the content of test_images/ (11,180 images). example_test_predictions.csv is NOT read:
the course staff say it belongs to an older version of the competition (12,377 rows, another novel index).

Paths in the manifests are relative to <data-dir>; pass it as --image-root to extract_embeddings.py.
Subclass names are the first name of each mapping entry ("Scotch terrier, Scottish terrier, Scottie"
becomes "Scotch terrier"): they are used as text prompts and for WordNet look-ups.
"""
import argparse
import json
import os
import re
import sys

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", required=True)
ap.add_argument("--out", default="data")
ap.add_argument("--novel-name", default="novel")
ap.add_argument("--expected-test-rows", type=int,
                help="number of test images the leaderboard expects; stops if test_images/ has another count")
a = ap.parse_args()
D = a.data_dir


def numeric_key(name):
    m = re.match(r"(\d+)", str(name))
    return (0, int(m.group(1))) if m else (1, str(name))


sup_map = pd.read_csv(os.path.join(D, "superclass_mapping.csv"))
sub_map = pd.read_csv(os.path.join(D, "subclass_mapping.csv"))
sup_name = {int(i): str(c).strip() for i, c in zip(sup_map["index"], sup_map["class"])}
sub_full = {int(i): str(c).strip() for i, c in zip(sub_map["index"], sub_map["class"])}
novel_super = [i for i, c in sup_name.items() if c == a.novel_name]
novel_sub = [i for i, c in sub_full.items() if c == a.novel_name]
if len(novel_super) != 1 or len(novel_sub) != 1:
    sys.exit(f"expected exactly one '{a.novel_name}' row in each mapping file")

short = {i: c.split(",")[0].strip() for i, c in sub_full.items()}
names = [short[i] for i in short if i != novel_sub[0]]
if len(set(n.lower() for n in names)) != len(names):      # fall back to the full entry on a clash
    dup = {n.lower() for n in names if [m.lower() for m in names].count(n.lower()) > 1}
    short = {i: (sub_full[i] if short[i].lower() in dup else short[i]) for i in short}

tr = pd.read_csv(os.path.join(D, "train_data.csv"))
bad = tr[(tr["superclass_index"] == novel_super[0]) | (tr["subclass_index"] == novel_sub[0])]
if len(bad):
    sys.exit(f"{len(bad)} training rows carry the novel label; the training set should have none")
train = pd.DataFrame({
    "path": ["train_images/" + str(x) for x in tr["image"]],
    "superclass": [sup_name[int(i)] for i in tr["superclass_index"]],
    "subclass": [short[int(i)] for i in tr["subclass_index"]],
    "superclass_index": tr["superclass_index"].astype(int),
    "subclass_index": tr["subclass_index"].astype(int),
    "full_name": [sub_full[int(i)] for i in tr["subclass_index"]],
})
parents = train.groupby("subclass")["superclass"].nunique()
if (parents > 1).any():
    sys.exit(f"subclasses with more than one superclass: {list(parents[parents > 1].index)}")
missing_tr = [p for p in train["path"] if not os.path.exists(os.path.join(D, p))]
if missing_tr:
    sys.exit(f"{len(missing_tr)} training images are missing on disk, e.g. {missing_tr[0]}")

test_files = sorted([f for f in os.listdir(os.path.join(D, "test_images"))
                     if f.lower().endswith((".jpg", ".jpeg", ".png"))], key=numeric_key)
test = pd.DataFrame({"id": test_files, "path": ["test_images/" + f for f in test_files]})

if a.expected_test_rows is not None and len(test) != a.expected_test_rows:
    sys.exit(f"test_images/ holds {len(test)} images but the leaderboard expects {a.expected_test_rows}. "
             f"Check that the test archive was fully extracted.")

os.makedirs(a.out, exist_ok=True)
train.to_csv(os.path.join(a.out, "train.csv"), index=False)
test.to_csv(os.path.join(a.out, "test.csv"), index=False)
used_sub = sorted(set(train["subclass_index"]))
json.dump({
    "super": {sup_name[i]: i for i in sorted(set(train["superclass_index"]))},
    "sub": {short[i]: i for i in used_sub},
    "novel_super": novel_super[0],
    "novel_sub": novel_sub[0],
}, open(os.path.join(a.out, "class_index.json"), "w"), indent=1)

per = train.groupby("superclass")["subclass"].nunique().to_dict()
print(f"train: {len(train)} images, {len(used_sub)} subclasses {per}")
print(f"test:  {len(test)} images on disk; novel indices: superclass {novel_super[0]}, subclass {novel_sub[0]}")
print(f"wrote {a.out}/train.csv, {a.out}/test.csv, {a.out}/class_index.json")
print(f"next: python scripts/extract_embeddings.py --encoder siglip2 --split train "
      f"--manifest {a.out}/train.csv --image-root {D}")
