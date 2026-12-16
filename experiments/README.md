# Experiment record: architectures v1 and v2

Everything needed to describe the two architectures in the report. Numbers in this file are copied from
the CSV and JSON files in this folder; those files are the source of truth.

## Rules in force

Course ruling from a TA (16 Dec):

1. Test images may be used for nothing except producing the predictions that are submitted. That
   excludes threshold calibration, estimating the share of novel classes from them, pseudo-labeling,
   and comparing test images with each other or with training images.
2. Outside datasets may be used.

How the code enforces it: the `permissions` block of every config sets `test_prior: false` and
`test_discriminator: false`, so the versions that read test images (V3_em, V4_em, V5) do not exist.
`external_training: true` lets outside images train the novel-superclass gate. The test set is read in
exactly one place, `scripts/make_submission.py`, after the model is fitted.

Other fixed facts:

* Test mixture, from the handout's baseline row: 21.3% seen subclass, 50.5% novel subclass of a seen
  superclass, 28.3% novel superclass. These give the gate priors 0.283 (novel superclass) and 0.704
  (novel subclass given a seen superclass). The v1 leaderboard row is consistent with them.
* Leaderboard: 5 graded submissions per team; 2 used (v1, then v2-dfn).
* Naming: `configs/v2.yaml` is the two-encoder design; `configs/v2_dfn.yaml` is the single-encoder
  variant that was submitted second. Figures and the report call the submitted model "v2".

### Things done before the ruling

Recorded so the report can state them accurately.

* The v1 submission itself used the test images only to predict them. Its far gate was trained on
  CIFAR-100 images (an outside dataset, allowed).
* On 15 Dec, before the ruling, two things were computed from test images: an EM estimate of the novel
  shares (variant V4_em; its prediction file was never submitted and has been deleted), and a look at
  how the v1 novel-superclass scores were distributed over the test set. Neither feeds v2: v2's
  thresholds come from the handout priors, and its design changes come from the leaderboard scores, the
  model descriptions other teams published on the leaderboard, and the literature.

## Architecture v1 (submitted 15 Dec as "SigLIP2-B16 Tree V4")

Config: `configs/v1.yaml`. Results: `experiments/v1/`.

| Part | v1 |
|---|---|
| Encoder | SigLIP 2 ViT-B/16, frozen. 64x64 image upsampled bicubically to 224; embedding = normalised mean of image and mirror image (768-d) |
| Heads | linear superclass head (3-way); one linear subclass head per superclass, trained only on that superclass (29 classes each) |
| Output | probability tree: P(super) = [(1-g0) p(s), g0]; P(sub=k) = (1-g0) p(s) (1-g_s) q(k\|s); novel subclass takes the rest |
| Gate evidence | confidence (max logit, entropy); distance (k-th nearest neighbour, relative Mahalanobis) in the encoder's space; text scores (sibling mass, other mass) |
| Gates | logistic regression on those scores. Novel-subclass gates trained on held-out subclasses; novel-superclass gate on leave-one-superclass-out folds plus external images |
| External images | CIFAR-100 minus reptile-like classes: 3,000 images, 95 categories, 32 px upsampled to 64 |
| Text vocabulary | siblings: all WordNet hyponyms of bird, dog, reptile + amphibian (1,737 / 281 / 767 names). Other: 3,000 random WordNet leaf nouns + 777 ImageNet-1k names = 3,704 names |
| Priors | handout: 0.283 and 0.704, applied as a logit shift |
| Validation | simulated 21/50/28 mixture; far-novel stratum = CIFAR-100 categories held out from gate training |

Results (v1, selected version V4):

| | Super acc | Seen super | Unseen super | Sub acc | Seen sub | Unseen sub |
|---|---|---|---|---|---|---|
| Local validation (CIFAR far-novel) | 98.5 | 98.4 | 98.6 | 89.8 | 82.8 | 91.7 |
| Leaderboard | 96.23 | 98.79 | 89.75 | 91.33 | 77.49 | 95.07 |

What the leaderboard row shows:

* Error budget on the 11,180 test images: 325 novel-superclass images missed (2.90 points of superclass
  accuracy), 97 seen-superclass errors (0.87 points), 535 seen-subclass errors (4.79 points of subclass
  accuracy), 434 novel-subclass errors (3.88 points).
* Validation over-estimated unseen-superclass accuracy by 9 points. CIFAR-100 photos are far easier to
  tell from the competition images than the real novel superclass is, so that validation set could not
  rank far-gate designs.

Two defects found in v1 afterwards:

* The "other" vocabulary contained 10 names that also name members of a seen superclass in another
  sense (`hen`, `chow`, `cardigan`, `adder`, `serpent`, `sidewinder`, `monitor`, `amphibian`, `knot`,
  `marabou`), so those images could score as "other". `hen` is one of the 87 training subclasses.
* Linear heads were not class-balanced although classes have 49 to 102 images.

## Architecture v2

Config: `configs/v2.yaml`. Results: `experiments/v2/` (filled by the run).

| Part | v1 | v2 | Why |
|---|---|---|---|
| Encoder A | SigLIP 2 ViT-B/16 | DFN-5B CLIP ViT-H/14 (text tower, 1024-d) | Larger vision-language models are more robust to low resolution (LR0.FM) and give sharper text scores; another team reports 99.6% seen and unseen superclass accuracy with this encoder frozen |
| Encoder B | none | DINOv2 ViT-L/14 (1024-d) | Self-supervised features separate fine-grained classes better for nearest-neighbour novelty scores; a top-4 team reports gains from DINOv2 + CLIP |
| Fusion | n/a | heads on the concatenated 2048-d vector; distance scores computed separately in each encoder's space | Scores are fused by the gate's logistic regression, not by mixing the two spaces |
| Gate evidence | conf, dist, text | conf, dist (A), dist2 (B), text (A) | |
| External images | CIFAR-100 | Tiny ImageNet (64x64) classes outside bird, dog, reptile, amphibian; 60 images per class | Native 64 px ImageNet-style photos that include animals close to the seen superclasses; CIFAR was too easy |
| Text vocabulary, other | 3,704 names | every WordNet animal name outside the roots + the v1 list, minus names shared with a seen superclass: 8,051 names | Covers any animal group as a possible novel superclass and removes the 10 clashing names |
| Heads | plain mean loss | class-balanced | |
| Priors | handout | handout (unchanged) | Estimating them from test images is not allowed |
| Validation, far-novel stratum | held-out CIFAR categories | held-out Tiny ImageNet categories | |

Dropped from the earlier v2 sketch because they use test images: rate matching of the gate thresholds
on the test set, per-superclass novel rates from EM on the test set, pseudo-labeling, and the
train-versus-test neighbour score.

The ladder and its results are in the next section.

## Results of the 16 Dec run

All numbers are validation accuracy (%) on the simulated 21/50/28 mixture built from training data and
outside images. No test image was used. "Near AUROC" measures how well novel subclasses are ranked
above seen ones among images of a seen superclass.

### Ablation ladder (v1 to v2, one change per row)

`experiments/v2/ablation_ladder.csv`. The far-novel validation images are Tiny ImageNet classes the far
gate did not train on (A0: all 185 classes; A1 to A6: the held-out half).

| Row | Change | Super | Seen super | Unseen super | Sub | Seen sub | Unseen sub | Near AUROC |
|---|---|---|---|---|---|---|---|---|
| A0 | v1 as submitted (SigLIP 2 B/16, far gate trained on CIFAR-100) | 98.2 | 98.6 | 97.1 | 88.5 | 84.6 | 89.5 | 0.929 |
| A1 | far gate trained on Tiny ImageNet classes | 97.7 | 97.4 | 98.4 | 89.8 | 82.8 | 91.7 | 0.931 |
| A2 | encoder replaced by DFN-5B CLIP ViT-H/14 | 99.5 | 99.5 | 99.5 | 91.8 | 92.4 | 91.6 | 0.963 |
| A3 | DINOv2 ViT-L/14 alone (no text scores) | 95.8 | 94.3 | 99.7 | 85.4 | 94.6 | 83.0 | 0.928 |
| A4 | DFN ViT-H/14 + DINOv2 ViT-L/14 | 99.1 | 98.9 | 99.7 | 88.1 | 95.2 | 86.1 | 0.959 |
| A5 | all-animal vocabulary | 99.4 | 99.3 | 99.8 | 88.1 | 95.2 | 86.1 | 0.959 |
| A6 | class-balanced heads (= v2, two encoders) | 99.4 | 99.3 | 99.8 | 87.8 | 95.3 | 85.7 | 0.960 |

What the ladder shows:

* **The encoder swap carries the gain.** A1 to A2 raises superclass accuracy from 97.7 to 99.5 and
  seen-subclass accuracy from 82.8 to 92.4, and near AUROC from 0.931 to 0.963.
* **The second encoder does not help overall.** A2 to A4 raises seen-subclass accuracy (92.4 to 95.2)
  but lowers unseen-subclass accuracy (91.6 to 86.1), so overall subclass accuracy falls from 91.8 to
  88.1. Near AUROC is unchanged (0.963 vs 0.959): novel subclasses are ranked equally well, but the
  two-encoder gate says "novel" too rarely.
* **The cause is the DINOv2 distance score** (evidence table below): gates on `dist2` alone reach
  95.9 seen but 75.5 unseen; removing it (`conf+dist`) gives a balanced 91.5 / 91.0.
* The all-animal vocabulary gives a small superclass gain (A4 to A5: 99.1 to 99.4). Class-balanced
  heads change nothing (A5 to A6).
* Training the far gate on Tiny ImageNet instead of CIFAR-100 (A0 to A1) raises unseen-superclass
  accuracy (97.1 to 98.4) at a small cost in seen-superclass accuracy.

### Main tables

v2, two encoders (`experiments/v2/main_table.csv`):

| Version | Super | Seen super | Unseen super | Sub | Seen sub | Unseen sub |
|---|---|---|---|---|---|---|
| R_always_novel | 28.3 | 0.0 | 100.0 | 78.7 | 0.0 | 100.0 |
| V0 | 71.7 | 100.0 | 0.0 | 20.9 | 98.4 | 0.0 |
| V1 | 48.4 | 28.1 | 100.0 | 90.8 | 75.3 | 94.9 |
| V2 | 71.9 | 100.0 | 0.7 | 78.7 | 0.0 | 100.0 |
| V3 | 98.5 | 98.0 | 99.8 | 86.6 | 94.4 | 84.5 |
| V4 | 99.4 | 99.3 | 99.8 | 87.8 | 95.3 | 85.7 |

v2-dfn, single encoder: ladder row A2 with the v2 vocabulary (`experiments/v2_dfn/main_table.csv`,
config `configs/v2_dfn.yaml`):

| Version | Super | Seen super | Unseen super | Sub | Seen sub | Unseen sub |
|---|---|---|---|---|---|---|
| R_always_novel | 28.3 | 0.0 | 100.0 | 78.7 | 0.0 | 100.0 |
| V0 | 71.6 | 99.8 | 0.0 | 20.8 | 97.9 | 0.0 |
| V1 | 47.9 | 27.4 | 100.0 | 90.5 | 73.3 | 95.2 |
| V2 | 71.8 | 100.0 | 0.3 | 78.7 | 0.0 | 100.0 |
| V3 | 98.7 | 98.5 | 99.1 | 90.3 | 90.5 | 90.3 |
| V4 | 99.7 | 99.7 | 99.6 | 91.8 | 92.4 | 91.6 |

v1 re-run on 16 Dec with its original protocol, CIFAR-100 far-novel validation
(`experiments/v1_rerun/main_table.csv`). It matches the 15 Dec tables, and the regenerated prediction
file has the same superclass label as the uploaded file on every test image and the same subclass label
on 99.98%.

| Version | Super | Seen super | Unseen super | Sub | Seen sub | Unseen sub |
|---|---|---|---|---|---|---|
| R_always_novel | 28.3 | 0.0 | 100.0 | 78.7 | 0.0 | 100.0 |
| V0 | 71.2 | 99.3 | 0.0 | 20.5 | 96.6 | 0.0 |
| V1 | 45.1 | 23.5 | 100.0 | 86.8 | 57.6 | 94.7 |
| V2 | 71.9 | 100.0 | 0.5 | 78.7 | 0.0 | 100.0 |
| V3 | 97.4 | 97.1 | 98.2 | 89.0 | 78.1 | 91.9 |
| V4 | 98.5 | 98.4 | 98.6 | 89.8 | 82.9 | 91.7 |

### v2 ablations

Gate evidence, around the two-encoder model (`experiments/v2/ablation_evidence.csv`):

| Gate evidence | Super | Seen super | Unseen super | Sub | Seen sub | Unseen sub | Near AUROC |
|---|---|---|---|---|---|---|---|
| conf | 98.2 | 98.1 | 98.6 | 91.0 | 87.9 | 91.9 | 0.951 |
| dist | 98.6 | 98.4 | 99.2 | 89.7 | 86.4 | 90.6 | 0.918 |
| conf+dist | 98.9 | 99.0 | 98.8 | 91.1 | 91.5 | 91.0 | 0.952 |
| dist2 | 95.9 | 94.3 | 99.8 | 79.9 | 95.9 | 75.5 | 0.889 |
| conf+dist+dist2 | 98.5 | 98.0 | 99.8 | 86.6 | 94.4 | 84.5 | 0.940 |
| text | 99.4 | 99.8 | 98.6 | 90.6 | 77.4 | 94.1 | 0.933 |
| all | 99.4 | 99.3 | 99.8 | 87.8 | 95.3 | 85.7 | 0.960 |

Routing and prior correction, around V3 of the two-encoder model
(`ablation_routing.csv`, `ablation_prior.csv`):

| Setting | Super | Seen super | Unseen super | Sub | Seen sub | Unseen sub |
|---|---|---|---|---|---|---|
| routing=soft | 98.5 | 98.0 | 99.8 | 86.6 | 94.4 | 84.5 |
| routing=hard | 98.5 | 98.0 | 99.8 | 86.6 | 94.4 | 84.5 |
| routing=concat | 98.5 | 98.0 | 99.8 | 86.9 | 94.4 | 84.9 |
| prior=none | 94.9 | 92.9 | 100.0 | 85.9 | 95.1 | 83.4 |
| prior=published | 98.5 | 98.0 | 99.8 | 86.6 | 94.4 | 84.5 |

Soft, hard and concatenation routing are again within noise. The prior correction raises superclass
accuracy from 94.9 to 98.5.

### Why the second encoder hurt: a check on training data

`scripts/analyze_gate_shift.py`, outputs in `experiments/v2/gate_shift_*.csv`. No test image is read.

A novel-subclass gate is trained on scores from inner-fold models (one third of the subclasses held
out, 75% of the images of the rest) and deployed on scores from the model fitted on the whole training
split. The script measures how far each score moves between those two conditions. Shifts are in units
of the score's spread at training time; negative means "looks more like a seen class".

| Score | Shift, seen images | Shift, novel images | Novel shift as share of the novel-seen gap | AUROC when trained | AUROC when deployed |
|---|---|---|---|---|---|
| max logit | +0.32 | +0.49 | -19% | 0.953 | 0.940 |
| entropy | +0.03 | +0.00 | +0% | 0.947 | 0.932 |
| kNN distance, DFN | -0.06 | -0.40 | -21% | 0.926 | 0.911 |
| relative Mahalanobis, DFN | -0.29 | -1.17 | -84% | 0.899 | 0.888 |
| kNN distance, DINOv2 | -0.06 | -0.38 | -18% | 0.930 | 0.900 |
| relative Mahalanobis, DINOv2 | -0.33 | -1.41 | -85% | 0.921 | 0.879 |
| text score | -0.07 | -0.44 | -20% | 0.929 | 0.916 |

Decisions of a gate fitted on training-condition scores, with the threshold at the test prior:

| Gate evidence | Novel caught when trained (%) | Novel caught when deployed (%) | Change | Seen called novel when trained (%) | Seen called novel when deployed (%) |
|---|---|---|---|---|---|
| confidence | 92.7 | 87.8 | -4.9 | 14.8 | 9.8 |
| DFN distance | 92.3 | 81.2 | -11.1 | 16.6 | 10.0 |
| confidence + DFN distance | 94.5 | 88.1 | -6.4 | 11.5 | 6.2 |
| DINOv2 distance | 92.5 | 59.3 | -33.2 | 16.3 | 2.5 |
| confidence + both distances | 94.6 | 73.7 | -21.0 | 10.3 | 2.6 |
| confidence + DFN distance + text | 95.5 | 89.9 | -5.5 | 9.9 | 4.5 |
| all evidence | 95.7 | 81.7 | -14.0 | 9.0 | 1.8 |

What this shows:

* Every score drifts toward "seen" at deployment, because the deployed model knows more subclasses and
  more images per subclass than the fold models did. The relative Mahalanobis score drifts most: novel
  images move about 85% of the way to where seen images sat during gate training, in both encoder spaces.
* A gate on DINOv2 distance alone loses 33 points of novel recall between training and deployment. A
  gate on DFN distance alone loses 11, on confidence alone 5.
* Adding DINOv2 distance to the full evidence set raises the loss from 5.5 points to 14.
* So the second encoder did not rank novel subclasses worse (near AUROC 0.96 either way). Its distance
  scores are the least stable between the conditions the gate is trained in and the conditions it is
  used in, which moves the gate's operating point toward "seen". That matches the ladder: seen-subclass
  accuracy up, unseen-subclass accuracy down.

The same check on the single-encoder model is in `experiments/v2_dfn/gate_shift_*.csv`.

### Intervention test: remove the drifting score

`scripts/ablate_mahalanobis.py`, output `experiments/v2/ablation_mahalanobis.csv`. Two-encoder model,
usual validation (training data and outside images only). If the Mahalanobis drift is the reason the
second encoder hurt, taking that score out of the gates should undo the damage.

| Gate evidence | Super | Sub | Seen sub | Unseen sub | Near AUROC |
|---|---|---|---|---|---|
| confidence + DFN kNN + DFN Mahalanobis + text | 99.6 | 92.4 | 92.8 | 92.3 | 0.966 |
| all evidence (adds DINOv2 kNN and DINOv2 Mahalanobis) | 99.4 | 87.8 | 95.3 | 85.7 | 0.960 |
| all evidence without DINOv2 Mahalanobis | 99.5 | 91.9 | 92.5 | 91.8 | 0.964 |
| all evidence without either Mahalanobis score | 99.4 | 92.8 | 92.3 | 93.0 | 0.965 |
| confidence + DFN kNN + text | 99.8 | 93.3 | 91.8 | 93.6 | 0.967 |

It does. Dropping only the DINOv2 Mahalanobis score brings overall subclass accuracy back from 87.8 to
91.9 and restores the balance between seen and unseen. Dropping both Mahalanobis scores gives 92.8, and
the simplest gate (confidence, DFN kNN, text) gives the best validation numbers of any variant we ran
(99.8 superclass, 93.3 subclass). That last variant was found after the second submission and has not
been submitted.

### How far validation can be trusted

Validation with Tiny ImageNet far-novel images gives v1 97.1% unseen-superclass accuracy (row A0); the
leaderboard gave it 89.75%. The earlier CIFAR-100 validation said 98.6%. So this validation is closer
but still optimistic, and absolute numbers should not be read as leaderboard predictions. The ordering
of variants is the usable signal.

### Prediction files (none uploaded by any script)

| File | Architecture | Validation super / sub | sha256 (first 16) |
|---|---|---|---|
| `submissions_ready/v2_dfn_submission.csv` | v2-dfn: DFN ViT-H/14 alone, v2 vocabulary | 99.7 / 91.8 | `58b199e1968cd6f0` |
| `submissions_ready/v2_two_encoders_submission.csv` | v2: DFN ViT-H/14 + DINOv2 ViT-L/14 | 99.4 / 87.8 | `ce04b8fb6bb9f98c` |

`submissions_ready/` sits next to the repository folder.

### Leaderboard, second submission (16 Dec)

The single-encoder file was submitted (`experiments/v2_dfn/leaderboard.json`). Two of five graded
submissions are used. The two-encoder file was not submitted.

| | Super | Seen super | Unseen super | Sub | Seen sub | Unseen sub |
|---|---|---|---|---|---|---|
| CLIP B/32 baseline (handout) | 80.42 | 99.14 | 32.91 | 13.10 | 60.75 | 0.24 |
| v1, SigLIP 2 B/16 | 96.23 | 98.79 | 89.75 | 91.33 | 77.49 | 95.07 |
| v2-dfn, DFN ViT-H/14 | 99.50 | 99.80 | 98.73 | 94.59 | 90.28 | 95.75 |
| v2-dfn, validation at submission | 99.7 | 99.7 | 99.6 | 91.8 | 92.4 | 91.6 |

Misclassified test images, computed from these accuracies and the test mixture: novel-superclass
images missed 325 to 40; seen-superclass errors 97 to 16; seen-subclass errors 535 to 231;
novel-subclass errors 434 to 374.

### Compute

Embeddings: one T4 GPU (Google Cloud, us-east1). SigLIP 2 and DFN ViT-H/14 in full precision, DINOv2
ViT-L/14 in half precision. Heads, gates and validation: 8-CPU machine, no GPU. Software versions and
data sizes are in each `run_info.json`. Embeddings from the run are kept in `gcp_run_v2/final/cache/`.

## Files

| File | Content |
|---|---|
| `experiments/v1/main_table.csv`, `ablation_*.csv` | v1 validation tables from the 15 Dec cloud run (CIFAR far-novel protocol) |
| `experiments/v1/leaderboard.json` | v1 leaderboard row, checksum of the uploaded file, validation numbers at submission time |
| `experiments/v2/` | v2 (two encoders): main table, ladder, evidence / routing / prior ablations, `run_info.json` (config, encoders, data sizes, vocabulary sizes, software versions) and `submission_info.json` |
| `experiments/v2_dfn/` | v2-dfn (single encoder): main table, `run_info.json`, `submission_info.json` |
| `experiments/v1_rerun/` | v1 re-validated on 16 Dec with the current code |
| `configs/v1.yaml`, `configs/v2.yaml`, `configs/v2_dfn.yaml` | the architectures as run |

## Reproduce

```bash
# after prepare_data.py, the external sets, the vocabularies and the embeddings (see the top-level README)
python scripts/run_validation.py --config configs/v1.yaml --ablate evidence routing prior
python scripts/run_validation.py --config configs/v2.yaml --ablate ladder evidence routing prior
python scripts/make_submission.py --config configs/v2.yaml --version auto --out submissions/v2   # writes a file; uploads nothing
```
