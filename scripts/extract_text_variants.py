#!/usr/bin/env python
"""Text embeddings for the same vocabulary under different prompt wordings.

The competition images were generated from one fixed prompt format (the `description` column of
train_data.csv). This script embeds every class name with that wording and with control wordings, so
we can test whether matching the generator's prompt improves the text scores.

  python scripts/extract_text_variants.py --encoder dfn_h14 --cache ../gcp_run_v2/final/cache \
      --train-manifest data/train.csv --vocab vocab/vocab_v2.json

Writes <cache>/<encoder>/text_<variant>.npz with the same names as text.npz. Select one in a config
with data.text_name: text_gen. No image is read.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import yaml

from hoc.utils import display_name

GEN_TAIL = "centered composition, photorealistic, 8k, the animal is fully visible within frame and not cut off"
CTL_TAIL = "sharp focus, natural lighting, detailed, the subject is in the middle of the picture"
# (wording when the superclass of the name is known, wording otherwise)
VARIANTS = {
    "generic": ("a photo of a {name}.", "a photo of a {name}."),
    "superword": ("a photo of a {super}, specifically a {name}.", "a photo of a {name}."),
    "control": ("a high quality photo of a {super}, namely a {name}, " + CTL_TAIL, "a high quality photo of a {name}, " + CTL_TAIL),
    "gen": ("nature photograph of a {super}, specifically a {name}, " + GEN_TAIL, "nature photograph of a {name}, " + GEN_TAIL),
}

ap = argparse.ArgumentParser()
ap.add_argument("--encoder", required=True)
ap.add_argument("--cache", default="cache")
ap.add_argument("--train-manifest", required=True)
ap.add_argument("--vocab", required=True)
ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
ap.add_argument("--registry", default=os.path.join(os.path.dirname(__file__), "..", "configs", "encoders.yaml"))
a = ap.parse_args()

import open_clip
import torch

spec = yaml.safe_load(open(a.registry))[a.encoder]
dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
out_dir = os.path.join(a.cache, a.encoder)
ref = np.load(os.path.join(out_dir, "text.npz"), allow_pickle=False)
names = [str(n) for n in ref["names"]]

df = pd.read_csv(a.train_manifest)
vocab = json.load(open(a.vocab))
super_of = {}
for s, lst in vocab["siblings"].items():
    for e in lst:
        super_of.setdefault(display_name(e["name"]), s)
for s, n in zip(df["superclass"].astype(str), df["subclass"].astype(str)):
    super_of[display_name(n)] = s                       # training classes win over any sibling entry
print(f"{len(names)} names; superclass known for {sum(n in super_of for n in names)}; device {dev}")

model, _, _ = open_clip.create_model_and_transforms(spec["model"], pretrained=spec.get("pretrained"))
model = model.to(dev).eval()
tok = open_clip.get_tokenizer(spec.get("tokenizer", spec["model"]))
for v in a.variants:
    with_super, without = VARIANTS[v]
    prompts = [with_super.format(super=super_of[n], name=n) if n in super_of else without.format(name=n) for n in names]
    embs = []
    with torch.no_grad():
        for i in range(0, len(prompts), 256):
            e = model.encode_text(tok(prompts[i:i + 256]).to(dev)).float()
            embs.append((e / e.norm(dim=-1, keepdim=True)).cpu().numpy())
    E = np.vstack(embs).astype(np.float32)
    np.savez(os.path.join(out_dir, f"text_{v}.npz"), names=np.array(names), emb=E)
    extra = ""
    if v == "generic":                                   # should reproduce the cached text.npz
        extra = f" | mean cosine with cached text.npz: {float((E * ref['emb']).sum(1).mean()):.4f}"
    print(f"wrote {out_dir}/text_{v}.npz{extra} | e.g. {prompts[names.index(display_name(df['subclass'].iloc[0]))][:90]}")
