#!/usr/bin/env python
"""Cache embeddings (image + mirrored image, averaged, L2-normalised) and text embeddings.

  # images (64x64 inputs are upsampled bicubically to the encoder's native resolution)
  python scripts/extract_embeddings.py --encoder siglip2 --split train    --manifest data/train.csv    --image-root data/images
  python scripts/extract_embeddings.py --encoder siglip2 --split test     --manifest data/test.csv     --image-root data/images
  python scripts/extract_embeddings.py --encoder siglip2 --split external --manifest external/external.csv --image-root external
  # text tower (class names + vocabulary), for V4/V5 text evidence
  python scripts/extract_embeddings.py --encoder siglip2 --split text --train-manifest data/train.csv --vocab vocab/vocab.json

Images may also come from a uint8 array: --images-npy file.npy (N,H,W,3) aligned with the manifest rows.
Output: <cache>/<encoder><tag>/{train,test,external}.npy and text.npz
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

ap = argparse.ArgumentParser()
ap.add_argument("--encoder", required=True)
ap.add_argument("--split", required=True, choices=["train", "test", "external", "text"])
ap.add_argument("--manifest")
ap.add_argument("--image-root", default=".")
ap.add_argument("--images-npy")
ap.add_argument("--path-col", default="path")
ap.add_argument("--train-manifest")
ap.add_argument("--super-col", default="superclass")
ap.add_argument("--sub-col", default="subclass")
ap.add_argument("--vocab", nargs="+", help="one or more vocabulary files (text split)")
ap.add_argument("--out-name", help="file name for the embeddings, e.g. ext_tin (default: the split name)")
ap.add_argument("--cache", default="cache")
ap.add_argument("--tag", default="")
ap.add_argument("--resolution", type=int, help="override upsampling target (open_clip: force_image_size)")
ap.add_argument("--registry", default=os.path.join(os.path.dirname(__file__), "..", "configs", "encoders.yaml"))
ap.add_argument("--batch", type=int, default=128)
ap.add_argument("--workers", type=int, default=0 if sys.platform == "darwin" else 4,
                help="data-loader workers (0 on macOS, where worker processes would re-run this script)")
ap.add_argument("--device", help="cuda | mps | cpu (default: the best one available)")
ap.add_argument("--amp", action="store_true",
                help="half-precision inference on CUDA (about 3x faster on a T4; use it for every split of an encoder)")
args = ap.parse_args()

import torch
from PIL import Image

spec = yaml.safe_load(open(args.registry))[args.encoder]
if args.device:
    dev = args.device
elif torch.cuda.is_available():
    dev = "cuda"
elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
    dev = "mps"       # Apple-silicon GPU
else:
    dev = "cpu"
print(f"device: {dev}")
out_dir = os.path.join(args.cache, f"{args.encoder}{args.tag}")
os.makedirs(out_dir, exist_ok=True)


def load_encoder():
    """returns (transform: PIL->tensor, encode_image(batch)->tensor, encode_text(list[str])->tensor|None)"""
    if spec["backend"] == "open_clip":
        import open_clip
        kw = {"force_image_size": args.resolution} if args.resolution else {}
        model, _, tf = open_clip.create_model_and_transforms(spec["model"], pretrained=spec.get("pretrained"), **kw)
        model = model.to(dev).eval()
        tok = open_clip.get_tokenizer(spec.get("tokenizer", spec["model"]))

        def enc_img(x):
            return model.encode_image(x)

        def enc_txt(txts):
            return model.encode_text(tok(txts).to(dev))

        return tf, enc_img, enc_txt
    if spec["backend"] == "hf_dino":
        from torchvision import transforms as T
        from transformers import AutoModel
        model = AutoModel.from_pretrained(spec["model"]).to(dev).eval()
        r = args.resolution or spec.get("resolution", 224)
        tf = T.Compose([T.Resize((r, r), interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(),
                        T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

        def enc_img(x):
            o = model(pixel_values=x)
            return o.pooler_output if getattr(o, "pooler_output", None) is not None else o.last_hidden_state[:, 0]

        return tf, enc_img, None
    raise ValueError(spec["backend"])


tf, enc_img, enc_txt = load_encoder()


def unit(x):
    x = x.float()
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)


if args.split == "text":
    if enc_txt is None:
        sys.exit(f"{args.encoder} has no text tower; text evidence is unavailable for it.")
    names = set()
    if args.train_manifest:
        df = pd.read_csv(args.train_manifest)
        names |= {display_name(n) for n in df[args.sub_col].astype(str).unique()}
    for vpath in args.vocab or []:
        v = json.load(open(vpath))
        for lst in v["siblings"].values():
            names |= {display_name(e["name"]) for e in lst}
        names |= {display_name(n) for n in v["other"]}
    names = sorted(names)
    tmpl = spec.get("template", "a photo of a {}.")
    embs = []
    with torch.no_grad():
        for i in range(0, len(names), 256):
            embs.append(unit(enc_txt([tmpl.format(n) for n in names[i:i + 256]])).cpu().numpy())
    np.savez(os.path.join(out_dir, "text.npz"), names=np.array(names), emb=np.vstack(embs).astype(np.float32))
    print(f"wrote {out_dir}/text.npz ({len(names)} names)")
    sys.exit(0)

df = pd.read_csv(args.manifest)
arr = np.load(args.images_npy) if args.images_npy else None


class DS(torch.utils.data.Dataset):
    def __len__(self):
        return len(df)

    def __getitem__(self, i):
        if arr is not None:
            im = Image.fromarray(arr[i]).convert("RGB")
        else:
            im = Image.open(os.path.join(args.image_root, str(df.iloc[i][args.path_col]))).convert("RGB")
        return tf(im), tf(im.transpose(Image.FLIP_LEFT_RIGHT))


dl = torch.utils.data.DataLoader(DS(), batch_size=args.batch, num_workers=args.workers)
out = []
with torch.no_grad():
    for a, b in dl:
        with torch.autocast("cuda", dtype=torch.float16, enabled=args.amp and dev == "cuda"):
            ea, eb = enc_img(a.to(dev)), enc_img(b.to(dev))
        e = unit(ea) + unit(eb)
        out.append(unit(e).cpu().numpy())
        print(f"\r{sum(len(o) for o in out)}/{len(df)}", end="", flush=True)
X = np.vstack(out).astype(np.float32)
out_name = args.out_name or args.split
np.save(os.path.join(out_dir, f"{out_name}.npy"), X)
print(f"\nwrote {out_dir}/{out_name}.npy {X.shape}")
