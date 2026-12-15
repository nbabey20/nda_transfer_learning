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
| V3_em, V4_em | V3 / V4 with the novel shares estimated by EM on the unlabeled test images. Needs `permissions.test_prior` |
| V5 | V4_em + transductive train-vs-test density-ratio score. Needs `permissions.test_discriminator` (off by default) |

## Permissions and the selection metric

The `permissions` block of the config records what the course allows; it decides which versions exist.

* `test_prior: true`: unlabeled test images may be used to **estimate the share of novel classes** (EM on the
  gate outputs; nothing is trained on the test images). Enables V3_em / V4_em and the `em` row of the prior ablation.
* `external_training: true`: external image categories may **train** the novel-superclass gate, not only validate it.
* `test_discriminator: false`: training a train-vs-test discriminator on the test images (V5). This is a broader
  use of the test images than estimating a prior, so it has its own switch. Ask before turning it on.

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

**Leaderboard rules** (course notice): each team gets **5 graded submissions in total**, counted per team name, so use
the same team name every time. Files rejected for formatting do not count. Uploading is a manual step on the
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

Only embedding extraction benefits from a GPU (minutes on a T4; it also ran in minutes on an Apple-silicon laptop).
Heads, gates and validation are CPU work that finishes in about a minute.

```bash
# once, on your laptop: install the gcloud CLI (https://cloud.google.com/sdk/docs/install), then
gcloud auth login
gcloud config set project <PROJECT_ID>            # the project your education credits are attached to
gcloud services enable compute.googleapis.com

# create the VM. A GPU needs quota: console -> IAM & Admin -> Quotas -> "GPUs (all regions)" >= 1
gcloud compute instances create nndl-train --zone=us-central1-a \
  --machine-type=n1-standard-8 --accelerator=type=nvidia-tesla-t4,count=1 \
  --image-family=pytorch-latest-gpu --image-project=deeplearning-platform-release \
  --maintenance-policy=TERMINATE --metadata=install-nvidia-driver=True --boot-disk-size=100GB
# no GPU quota: drop the --accelerator line, use --machine-type=c2-standard-16 --image-family=pytorch-latest-cpu
# image family not found: gcloud compute images list --project=deeplearning-platform-release --no-standard-images

# copy code and data up (run from the folder that contains both nda_transfer_learning/ and data/)
COPYFILE_DISABLE=1 tar --exclude=.venv --exclude=cache --exclude=results --exclude=submissions --exclude=external \
    -czf /tmp/nndl.tgz nda_transfer_learning data
gcloud compute scp /tmp/nndl.tgz nndl-train:~ --zone=us-central1-a

# connect, then on the VM:
gcloud compute ssh nndl-train --zone=us-central1-a
#   tar xzf nndl.tgz && cd nda_transfer_learning
#   pip install -r requirements.txt
#   bash scripts/run_pipeline.sh ../data

# back on the laptop: fetch the tables, then delete the VM so it stops spending credits
gcloud compute scp --recurse nndl-train:~/nda_transfer_learning/results ./results_gcp --zone=us-central1-a
gcloud compute instances delete nndl-train --zone=us-central1-a
```

## Layout

```
hoc/            package (data, heads, scores, gates, text, trans, tree, methods, validate, metrics)
scripts/        run_pipeline.sh, prepare_data, extract_embeddings, make_external, build_vocab, run_validation,
                make_submission, check_submission, make_synthetic
configs/        real.yaml (released data), default.yaml, encoders.yaml
tests/          test_core.py
```
