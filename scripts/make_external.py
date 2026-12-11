#!/usr/bin/env python
"""Build the external far-novel set (64x64 images of categories that are NOT bird/dog/reptile).

  python scripts/make_external.py --out external --folder /path/to/imagefolder_of_other_categories [--folder ...]
  python scripts/make_external.py --out external --cifar100        # quick start; 32px upsampled -> domain gap

Writes external/images/*.png and external/external.csv (column: path). Then embed it:
  python scripts/extract_embeddings.py --encoder siglip2 --split external --manifest external/external.csv --image-root external
Ask the TA whether these may be used for TRAINING the far gate or only for validation
(set method.use_ext_for_far accordingly). Better sources than CIFAR-100: subsets of ImageNet / Tiny-ImageNet
classes that are not birds, dogs or reptiles, downsampled to 64x64.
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
paths = []


def save(im, name):
    im = im.convert("RGB").resize((a.size, a.size), Image.BICUBIC)
    rel = os.path.join("images", name)
    im.save(os.path.join(a.out, rel))
    paths.append(rel)


for fi, folder in enumerate(a.folder):
    files = [f for ext in ("jpg", "jpeg", "png", "JPEG") for f in glob.glob(os.path.join(folder, "**", f"*.{ext}"), recursive=True)]
    random.Random(0).shuffle(files)
    for i, f in enumerate(files[:a.max_per_source]):
        save(Image.open(f), f"f{fi}_{i}.png")
if a.cifar100:
    from torchvision.datasets import CIFAR100
    ds = CIFAR100(os.path.join(a.out, "_cifar"), train=True, download=True)
    drop = {"lizard", "snake", "turtle", "crocodile", "dinosaur"}  # reptile-like classes
    keep = [i for i, (_, y) in enumerate(ds) if ds.classes[y] not in drop]
    random.Random(0).shuffle(keep)
    for i in keep[:a.max_per_source]:
        save(ds[i][0], f"cifar_{i}.png")
pd.DataFrame({"path": paths}).to_csv(os.path.join(a.out, "external.csv"), index=False)
print(f"wrote {len(paths)} images and {a.out}/external.csv")
