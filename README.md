# Calibrated hierarchical open-set classification on frozen encoders

Implements the revised plan for the Bird / Dog / Reptile transfer-learning project: reference rows, V0–V5 and
every ablation in the plan. Everything after embedding extraction is pure numpy/scipy/scikit-learn and trains in
seconds per head.

| id | what it is |
|---|---|
| R_always_novel, R_test_prior | reference rows: the score of not looking at the image |
| V0 | closed-set linear probe that never says novel (baseline reproduction) |
| V1 | flat linear probe, "novel" when max softmax is low (threshold chosen for overall subclass accuracy) |
| V2 | tree output, both gates fixed at the test priors (no novelty detection) |
| V3 | tree output, trained gates on confidence + distance scores, prior-corrected |
| V4 | V3 + text-vocabulary scores (sibling mass per superclass, "other" mass) |
| V3_em, V4_em, V5 | variants that read the unlabeled test images. Disabled: the course does not allow it |

## Architectures

`experiments/README.md` is the record of all of them, with their results. In short:

* **v1** (`configs/v1.yaml`, first leaderboard submission): one encoder, SigLIP 2 ViT-B/16; far gate trained on
  CIFAR-100 images.
* **v2** (`configs/v2.yaml`): two encoders, DFN-5B CLIP ViT-H/14 and DINOv2 ViT-L/14. The heads train on the
  concatenated embedding; the gates get distance scores from each encoder separately (`dist`, `dist2`) plus text
  scores from the CLIP model. Far gate trained on Tiny ImageNet classes outside the seen superclasses; "other"
  vocabulary = every WordNet animal name outside them; class-balanced heads.

`--ablate ladder` runs the rows listed under `ladder:` in the config, one change per row from v1 to v2.

* **v2-dfn** (`configs/v2_dfn.yaml`, second leaderboard submission): v2 with the DFN encoder only. The ladder showed
  the DINOv2 distance scores lowered overall subclass accuracy, so this is the version we submitted.

`scripts/analyze_gate_shift.py` checks why (it compares gate inputs between training and deployment conditions, on
training data only). `scripts/make_figures.py` draws the report figures from the tables in `experiments/`.

* **v3** (`configs/v3.yaml`, third submission, 17 Dec): what the gate-shift check led to. The novel-subclass
  gates are trained on 10 folds instead of 3, so the fold models are closer to the deployed model and the scores
  shift less; the relative-Mahalanobis scores, which shift most, are left out (`gate_evidence: [conf, knn, text]`);
  the heads use both encoders. `scripts/explore_v3.py` has the experiments behind it (fold count, heads and
  evidence, seeds, and a prompt-wording idea that did not work; `scripts/extract_text_variants.py` embeds the
  wordings). `gate_evidence` also set the novel-superclass gate's scores, which was not intended; on the
  leaderboard v3 missed more novel superclasses than v2.
* **v4** (`configs/v4.yaml`, fourth submission, 17 Dec): v2 with only the novel-subclass gates changed as in v3
  (10 folds, no Mahalanobis). `far_gate_evidence` keeps v2's scores for the novel-superclass gate. Superclass
  accuracy matched v2 on the leaderboard; subclass accuracy was lower than v2 (see `experiments/README.md`).

## Permissions and the selection metric

Course ruling (16 Dec): test images may be used for nothing except producing the submitted predictions; outside
datasets may be used. The `permissions` block of each config records this and decides which versions exist.

* `test_prior: false`: estimating the share of novel classes from unlabeled test images (EM) is not allowed, so
  V3_em / V4_em and the `em` row of the prior ablation do not exist.
* `external_training: true`: outside datasets may **train** the novel-superclass gate.
* `test_discriminator: false`: training anything on the test images (V5) is not allowed.

The test set is read in one place only, `scripts/make_submission.py`, after the model is fitted.

`run.select_by: super_acc`: the leaderboard ranks by superclass accuracy, so `run_validation.py` picks the version
with the best simulated superclass accuracy and writes it to `selection.json`; `make_submission.py --version auto`
submits that version.

## Quick start (no dataset needed: synthetic embeddings)

```bash
pip install -r requirements.txt && pip install -e .
python -m pytest -q tests
python scripts/make_synthetic.py --out data/synthetic
python scripts/run_validation.py --config data/synthetic/config.yaml --ablate evidence routing prior
python scripts/make_submission.py --config data/synthetic/config.yaml --version V3 --out submissions/synthetic_v3
```

## Real data workflow

`<DATA>` is the folder with the released files: `train_data.csv`, `superclass_mapping.csv`,
`subclass_mapping.csv`, `train_images/`, `test_images/`. `example_test_predictions.csv` is not used: the course
staff say it is from an older version of the competition (12,377 rows and a different novel index).

One command runs steps 1–5 below up to the validation tables, skipping anything already cached. It writes no
leaderboard file and uploads nothing:

```bash
bash scripts/run_pipeline.sh <DATA>
```

The individual steps:

```bash
# 1. manifests + leaderboard index map (subclass names = first name of each mapping entry)
python scripts/prepare_data.py --data-dir <DATA> --out data --expected-test-rows 11180

# 2. embeddings, once per encoder (uses CUDA, else the Apple GPU, else CPU)
python scripts/extract_embeddings.py --encoder siglip2 --split train --manifest data/train.csv --image-root <DATA>
python scripts/extract_embeddings.py --encoder siglip2 --split test  --manifest data/test.csv  --image-root <DATA>

# 3. external far-novel images (with a category per image) and their embeddings
python scripts/make_external.py --out external --cifar100        # or --folder <image folder of other categories>
python scripts/extract_embeddings.py --encoder siglip2 --split external --manifest external/external.csv --image-root external

# 4. text vocabulary (the released "reptile" superclass also contains amphibians, hence the second root)
python scripts/build_vocab.py --train-manifest data/train.csv \
    --roots bird=bird.n.01 dog=dog.n.01 reptile=reptile.n.01+amphibian.n.03 --imagenet-other --out vocab/vocab.json
python scripts/extract_embeddings.py --encoder siglip2 --split text --train-manifest data/train.csv --vocab vocab/vocab.json

# 5. train heads and gates, validate, select
python scripts/run_validation.py --config configs/real.yaml --ablate evidence routing prior

# 6. write the leaderboard file and check its format (neither command uploads anything)
python scripts/make_submission.py --config configs/real.yaml --version auto --out submissions/best
python scripts/check_submission.py --file submissions/best/submission.csv --config configs/real.yaml
```

`submissions/best/submission.csv` is the leaderboard file: `image, superclass_index, subclass_index`, one row per
image in `test_images/` (11,180 rows), with the indices of the released mapping files (superclass 0–2 known, 3 = novel;
subclass 0–86 known, 87 = novel). A row that predicts superclass 3 always predicts subclass 87. `predictions.csv` and
`probabilities.*` hold the names and the full distributions for analysis.

**Leaderboard rules** (course notice): graded submissions are limited and counted per team name (the 15 Dec notice
said 5; the course has since allowed more), so use the same team name every time. Files rejected for formatting do not count. Uploading is a manual step on the
leaderboard site; no script in this repository does it.

64×64 inputs are upsampled bicubically to the encoder's resolution; embedding = normalised mean of image and mirror.
Tables land in `run.out_dir` as CSV (`main_table.csv`, `ablation_*.csv`). Encoder ablation: extract the other
encoders, then `--ablate encoder`. Upsampling ablation: extract with `--tag _128 --resolution 128`, then `--ablate upsample`.

## How it maps to the plan

* `hoc/tree.py`: the probability tree (eqs. 1–4). Soft routing, hard routing, and the concatenation ablation
  (`hoc/heads.py: ConcatHead`, scheduled teacher forcing with out-of-fold superclass probabilities).
  `tests/test_core.py` checks Proposition 1 (novel superclass argmax ⇒ novel subclass argmax) and that both outputs sum to 1.
* `hoc/scores.py`: max logit, entropy, kNN cosine distance, relative Mahalanobis on L2-normalised features.
* `hoc/text.py` + `scripts/build_vocab.py`: sibling-vocabulary and other-vocabulary scores. Candidates carry `blocks`
  (synonyms/subcategories of known classes, NegRefine-style) and are removed at fit time, so inside a validation fold
  the held-out class names are *not* removed. That keeps vocabulary coverage honest instead of leaking the answer.
  `--imagenet-other` adds the ImageNet-1k class names that are not birds, dogs, reptiles or amphibians to "other".
* `hoc/methods.py`: gate training. Near gates: subclass-hold-out folds, per superclass. Far gate: leave-one-superclass-out
  folds plus external images. `hoc/gates.py: cv_report` scores every gate on classes it was not trained on
  (leave-one-fold-out AUROC and accuracy at the test prior; external images never count towards the far gate's score).
  These appear as `diag_*_cv` columns in the tables.
* `hoc/priors.py`: handout arithmetic (`derive_priors`) and Saerens EM. Prior correction is the logit shift of eq. (5).
* `hoc/trans.py`: cross-fitted train-vs-unlabeled discriminator; dropped automatically if its AUC exceeds `trans_auc_max`.
* `hoc/validate.py`: the simulated test mixture. Held-out subclasses + held-out kept-subclass images + external images,
  subsampled to exactly 21.25 / 50.5 / 28.3. Nested: every gate is trained without ever seeing the evaluation classes.
  External images are split **by category** when `data.external_manifest` has a `category` column, so the far gate is
  validated on external categories it did not train on. `far_auroc` / `near_auroc` columns give the AUROC of the two
  novelty decisions on the simulated mixture. The uniform-mixing weight ε is tuned per level on this simulated set.

## Status on the real data (14 Dec)

Run end to end with SigLIP 2 ViT-B/16 on an Apple-silicon GPU: 6,288 training images, 87 subclasses (29 per superclass).
Validation on the simulated mixture (external = CIFAR-100):

| version | super acc | super CE | sub acc | sub CE |
|---|---|---|---|---|
| R_always_novel | 0.283 | 10.91 | 0.787 | 3.80 |
| V0 | 0.712 | 4.33 | 0.205 | 14.11 |
| V2 | 0.719 | 0.60 | 0.787 | 0.54 |
| V3 | 0.974 | 0.07 | 0.890 | 0.28 |
| V4 | 0.985 | 0.04 | 0.898 | 0.26 |

V2 shows the pattern the plan predicted (sub accuracy 78.7%, 0% seen, 100% unseen). Soft, hard and concat routing are
within noise of each other. On the unlabeled test set V4 predicts 20.8% seen subclasses and 25.9% novel superclass,
against 21.3% and 28.3% from the handout arithmetic.

Read these numbers with the following in mind.

* **The far-novel validation images are CIFAR-100**: real photos at 32 px, while the competition images are generated
  at 64 px. The gate may separate them by style, so 0.98 superclass accuracy is probably optimistic. The held-out
  superclass check (`diag_far_acc_cv`) uses competition images but only tests bird vs dog vs reptile, which is easy.
* **The test set is the 11,180 images in `test_images/`** (confirmed by the course staff). The handout's baseline row,
  from which the priors 0.283 / 0.704 are derived, may have been computed on an older test set. The model's own
  estimates on the 11,180 images are close to those priors (see the EM line below), and the "Baseline" row on the
  leaderboard can be put through `hoc.priors.derive_priors` to re-derive them at no cost in submissions.
* **EM** (V4_em) estimates a far prior of 0.25 and near priors of 0.64 / 0.82 / 0.63 (bird / dog / reptile) on the test
  set. It agrees with V4 on 99.8% of superclass labels; on validation it does not beat the handout prior.
* Only `siglip2` has been run. `bioclip2` resolves on Hugging Face; `dinov3` is gated (request access); `eva_clip` and
  `clip_b32` are untested. SigLIP 2's tokenizer needs `transformers`.
* **V0** is a linear probe. If the handout baseline is CLIP zero-shot, V0 will not reproduce its numbers exactly.
* Handout priors (far 0.283, near 0.704) come from the baseline row, reading "1310" as 13.10;
  `hoc.priors.derive_priors` reproduces them.

## Running on Google Cloud

Only embedding extraction benefits from a GPU (minutes on a T4 or L4; it also ran in minutes on an Apple-silicon
laptop). Heads, gates and validation are CPU work that finishes in about a minute.

Four things specific to this project under the columbia.edu organization:

* **Billing.** The project must be linked to the "Billing Account for Education" (Billing -> My projects -> Change
  billing). On the free-trial account GPUs and quota increases are refused.
* **GPU quota.** "GPUs (all regions)" starts at 0; request 1 under IAM & Admin -> Quotas.
* **No external IP addresses.** An organization policy forbids them on VMs. Create the VM with `--no-address`, give
  the region a Cloud NAT gateway for outbound internet, and connect with `--tunnel-through-iap`.
* **12 CPUs in total** (`CPUS_ALL_REGIONS`), so the largest usable GPU machines are `g2-standard-12` (L4) and
  `n1-standard-8` (T4). GPUs are often out of stock in a region ("ZONE_RESOURCE_POOL_EXHAUSTED"); the NAT gateway
  must be in the same region as the VM, so try another region with its own gateway. `gcloud auth login` has to be
  repeated about once a day.

```bash
P=<PROJECT_ID>; Z=us-central1-b; R=us-central1
gcloud auth login && gcloud config set project $P

# outbound internet for VMs without an external address
gcloud compute routers create nndl-router --network default --region $R
gcloud compute routers nats create nndl-nat --router nndl-router --region $R \
    --auto-allocate-nat-external-ips --nat-all-subnet-ip-ranges

# the VM: L4 GPU, PyTorch image, stops itself after 3 hours whatever happens.
# T4 instead: --machine-type n1-standard-8 --accelerator type=nvidia-tesla-t4,count=1
# "ZONE_RESOURCE_POOL_EXHAUSTED" means that zone has no free GPU of that type: try another zone or type.
# image families: gcloud compute images list --project deeplearning-platform-release --no-standard-images
gcloud compute instances create nndl-train --zone $Z --machine-type g2-standard-8 \
    --accelerator type=nvidia-l4,count=1 --maintenance-policy TERMINATE --metadata install-nvidia-driver=True \
    --image-family pytorch-2-9-cu129-ubuntu-2204-nvidia-580 --image-project deeplearning-platform-release \
    --boot-disk-size 100GB --no-address --max-run-duration 3h --instance-termination-action STOP

# copy code and data up (run from the folder that contains both nda_transfer_learning/ and data/)
COPYFILE_DISABLE=1 tar --exclude='nda_transfer_learning/.venv' --exclude='nda_transfer_learning/.git' \
    --exclude='nda_transfer_learning/cache' --exclude='nda_transfer_learning/results' \
    --exclude='nda_transfer_learning/submissions' --exclude='nda_transfer_learning/external' \
    --exclude='nda_transfer_learning/data' -czf /tmp/nndl.tgz nda_transfer_learning data
gcloud compute scp /tmp/nndl.tgz nndl-train:~ --zone $Z --tunnel-through-iap

# connect, then on the VM (the image has python3 with PyTorch; there is no `python` command):
gcloud compute ssh nndl-train --zone $Z --tunnel-through-iap
#   tar xzf nndl.tgz && cd nda_transfer_learning
#   python3 -m pip install -r requirements.txt
#   PYTHON=python3 nohup bash scripts/run_pipeline.sh ../data > ~/run.log 2>&1 &     # survives a dropped connection

# back on the laptop: fetch the tables, then delete everything that costs credits
gcloud compute scp --recurse nndl-train:~/nda_transfer_learning/results ./results_gcp --zone $Z --tunnel-through-iap
gcloud compute instances delete nndl-train --zone $Z
gcloud compute routers nats delete nndl-nat --router nndl-router --region $R
gcloud compute routers delete nndl-router --region $R
```

## Layout

```
hoc/            package (data, heads, scores, gates, text, trans, tree, methods, validate, metrics)
scripts/        run_pipeline.sh, prepare_data, extract_embeddings, make_external, build_vocab, run_validation,
                make_submission, check_submission, make_synthetic, analyze_gate_shift, ablate_mahalanobis,
                explore_v3, extract_text_variants, make_figures
configs/        real.yaml (released data), default.yaml, encoders.yaml, v1.yaml, v2.yaml, v2_dfn.yaml, v3.yaml, v4.yaml
tests/          test_core.py
```
