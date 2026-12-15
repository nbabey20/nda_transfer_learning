#!/usr/bin/env python
"""Build the external far-novel set (64x64 images of categories that are NOT bird/dog/reptile).

  python scripts/make_external.py --out external --folder /path/to/imagefolder_of_other_categories [--folder ...]
  python scripts/make_external.py --out external --cifar100        # quick start; 32px upsampled -> domain gap

Writes external/images/*.png and external/external.csv (columns: path, category). Then embed it:
  python scripts/extract_embeddings.py --encoder siglip2 --split external --manifest external/external.csv --image-root external
`category` (the class of each image) lets validation hold out whole external categories, so the far gate
is validated on categories it did not train on. Set data.external_manifest in the config to use it.
Whether external images may TRAIN the far gate is the permissions.external_training switch of the config.
Better sources than CIFAR-100: subsets of ImageNet / Tiny-ImageNet classes that are not birds, dogs,
reptiles or amphibians, downsampled to 64x64.
"""
import argparse
import glob
import os
import random

import pandas as pd
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--folder", action="append", default=[])
ap.add_argument("--cifar100", action="store_true")
ap.add_argument("--max-per-source", type=int, default=3000)
ap.add_argument("--size", type=int, default=64)
a = ap.parse_args()
os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
paths, cats = [], []


def save(im, name, category):
    im = im.convert("RGB").resize((a.size, a.size), Image.BICUBIC)
    rel = os.path.join("images", name)
    im.save(os.path.join(a.out, rel))
    paths.append(rel)
    cats.append(category)


for fi, folder in enumerate(a.folder):
    files = [f for ext in ("jpg", "jpeg", "png", "JPEG") for f in glob.glob(os.path.join(folder, "**", f"*.{ext}"), recursive=True)]
    random.Random(0).shuffle(files)
    for i, f in enumerate(files[:a.max_per_source]):
        rel = os.path.relpath(f, folder).split(os.sep)
        # category = first sub-folder below the source folder (image-folder layout), else the folder itself
        cat = rel[0] if len(rel) > 1 else os.path.basename(os.path.normpath(folder))
        save(Image.open(f), f"f{fi}_{i}.png", f"f{fi}/{cat}")
if a.cifar100:
    from torchvision.datasets import CIFAR100
    ds = CIFAR100(os.path.join(a.out, "_cifar"), train=True, download=True)
    drop = {"lizard", "snake", "turtle", "crocodile", "dinosaur"}  # reptile-like classes
    keep = [i for i, y in enumerate(ds.targets) if ds.classes[y] not in drop]
    random.Random(0).shuffle(keep)
    for i in keep[:a.max_per_source]:
        save(ds[i][0], f"cifar_{i}.png", f"cifar/{ds.classes[ds.targets[i]]}")
pd.DataFrame({"path": paths, "category": cats}).to_csv(os.path.join(a.out, "external.csv"), index=False)
print(f"wrote {len(paths)} images in {len(set(cats))} categories and {a.out}/external.csv")
