#!/usr/bin/env python
"""Build the text vocabulary (siblings per superclass + broad 'other' nouns) from WordNet.

  python scripts/build_vocab.py --train-manifest data/train.csv --roots bird=bird.n.01 dog=dog.n.01 reptile=reptile.n.01 \
      --out vocab/vocab.json [--llm-siblings llm.json]

siblings[<superclass>]: every WordNet hyponym of the root (RAW, nothing removed), each with `blocks` = the
training subclasses it is a synonym or subcategory of (NegRefine-style removal, applied at fit time so that
validation folds keep honest coverage). Optional --llm-siblings: JSON {superclass: [names]} from a language
model (EOE-style) merged in with blocks computed the same way.
other: random leaf nouns from WordNet that are NOT under any root (animals, artifacts, plants, food, ...).
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import nltk
import pandas as pd

from hoc.utils import display_name

ap = argparse.ArgumentParser()
ap.add_argument("--train-manifest", required=True)
ap.add_argument("--super-col", default="superclass")
ap.add_argument("--sub-col", default="subclass")
ap.add_argument("--roots", nargs="+", required=True,
                help="superclass=wordnet.synset, e.g. dog=dog.n.01; join several roots with '+', "
                     "e.g. reptile=reptile.n.01+amphibian.n.03")
ap.add_argument("--all-animals", action="store_true",
                help="put EVERY WordNet animal name outside the roots in the 'other' vocabulary "
                     "(not only the random sample of --n-other nouns)")
ap.add_argument("--imagenet-other", action="store_true",
                help="add the ImageNet-1k class names that are not birds, dogs, reptiles or amphibians "
                     "to the 'other' vocabulary (needs open_clip)")
ap.add_argument("--llm-siblings")
ap.add_argument("--n-other", type=int, default=3000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
a = ap.parse_args()

for pkg in ("wordnet", "omw-1.4"):
    try:
        nltk.download(pkg, quiet=True)
    except Exception:
        pass
from nltk.corpus import wordnet as wn

roots = {k: v.split("+") for k, v in (r.split("=") for r in a.roots)}
df = pd.read_csv(a.train_manifest)
known = {s: sorted({display_name(n) for n in df[df[a.super_col].astype(str) == s][a.sub_col].astype(str)})
         for s in roots}


def closure(syn):
    return set(syn.closure(lambda s: s.hyponyms())) | {syn}


root_closure = {s: set().union(*[closure(wn.synset(r)) for r in rs]) for s, rs in roots.items()}
all_root_syns = set().union(*root_closure.values())


def name_of(lemma):
    return display_name(lemma.name())


def known_synsets(sname):
    out = {}
    for k in known[sname]:
        cands = [x for x in wn.synsets(k.replace(" ", "_"), pos="n") if x in root_closure[sname]]
        out[k] = cands
    return out


vocab = {"siblings": {}, "other": []}
for s in roots:
    ks = known_synsets(s)
    ksub = {k: set().union(*[closure(x) for x in v]) if v else set() for k, v in ks.items()}
    ent = {}
    for syn in root_closure[s]:
        for lem in syn.lemmas():
            nm = name_of(lem)
            blocks = {k for k in known[s] if nm == k or syn in ksub[k]}
            e = ent.setdefault(nm, set())
            e |= blocks
    vocab["siblings"][s] = [{"name": n, "blocks": sorted(b)} for n, b in sorted(ent.items())]
    print(f"{s}: {len(known[s])} known classes, {len(ent)} raw sibling candidates, "
          f"{sum(1 for k in known[s] if ks[k])} known classes found in WordNet")
    if a.llm_siblings:
        llm = json.load(open(a.llm_siblings)).get(s, [])
        have = {e["name"] for e in vocab["siblings"][s]}
        for n in llm:
            dn = display_name(n)
            if dn not in have:
                vocab["siblings"][s].append({"name": dn, "blocks": [k for k in known[s] if k in dn or dn in k]})

pool = ["animal.n.01", "artifact.n.01", "plant.n.02", "food.n.01", "natural_object.n.01", "structure.n.01"]
leaves = set()
for p in pool:
    for syn in closure(wn.synset(p)):
        if not syn.hyponyms() and syn not in all_root_syns:
            leaves.add(name_of(syn.lemmas()[0]))
rnd = random.Random(a.seed)
leaves = sorted(leaves)
vocab["other"] = rnd.sample(leaves, min(a.n_other, len(leaves)))
if a.imagenet_other:
    # ImageNet-1k class indices of birds, amphibians + reptiles, and dogs. Names are matched by index
    # because the curated ImageNet names differ from the WordNet lemmas (e.g. "Japanese Chin").
    seen_ranges = [(7, 24), (25, 68), (80, 100), (127, 146), (151, 268)]
    try:
        from open_clip.zero_shot_metadata import IMAGENET_CLASSNAMES as inet
    except Exception as e:  # pragma: no cover
        inet = []
        print("  --imagenet-other skipped (open_clip not importable):", e)
    in_seen = lambda i: any(lo <= i <= hi for lo, hi in seen_ranges)
    extra = sorted({display_name(n) for i, n in enumerate(inet) if not in_seen(i)}
                   - {display_name(n) for i, n in enumerate(inet) if in_seen(i)})
    vocab["other"] = sorted(set(vocab["other"]) | set(extra))
    print(f"  added {len(extra)} ImageNet-1k class names to 'other'")
if a.all_animals:
    animals = {name_of(l) for syn in closure(wn.synset("animal.n.01")) if syn not in all_root_syns
               for l in syn.lemmas()}
    # a name that also names something under a root (e.g. "crane", "kite") must not count as "other"
    root_names = {name_of(l) for syn in all_root_syns for l in syn.lemmas()}
    before = len(vocab["other"])
    vocab["other"] = sorted((set(vocab["other"]) | animals) - root_names)
    print(f"  --all-animals: {len(animals)} animal names outside the roots; 'other' went from {before} "
          f"to {len(vocab['other'])} names after removing names shared with the roots")
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump(vocab, open(a.out, "w"), indent=1)
print(f"other: {len(vocab['other'])} nouns. wrote {a.out}")
print("next: python scripts/extract_embeddings.py --encoder <enc> --split text --train-manifest ... --vocab", a.out)
