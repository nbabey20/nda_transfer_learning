# Calibrated hierarchical open-set classification on frozen encoders

Implements versions **V1–V5** of the revised plan (plus the reference rows, V0, and every ablation in the plan)
for the Bird / Dog / Reptile transfer-learning project. Everything after embedding extraction is pure
numpy/scipy/scikit-learn and trains in seconds per head.

| id | what it is |
|---|---|
| R_always_novel, R_test_prior | reference rows: the score of not looking at the image |
| V0 | closed-set linear probe that never says novel (baseline reproduction) |
| V1 | flat linear probe, "novel" when max softmax is low (threshold chosen for overall subclass accuracy) |
| V2 | tree output, both gates fixed at the test priors (no novelty detection). **Submit this first.** |
| V3 | tree output, trained gates on confidence + distance scores, prior-corrected. The main model |
| V4 | V3 + text-vocabulary scores (sibling mass per superclass, "other" mass) |
| V5 | V4 + transductive train-vs-test density-ratio score + EM prior estimation. **Needs TA permission** to use unlabeled test images |

## Quick start (no dataset needed: synthetic embeddings)

```bash
pip install -r requirements.txt && pip install -e .
python -m pytest -q tests
python scripts/make_synthetic.py --out data/synthetic
python scripts/run_validation.py --config data/synthetic/config.yaml --ablate evidence routing prior
python scripts/make_submission.py --config data/synthetic/config.yaml --version V3 --out submissions/synthetic_v3
```

## Real data workflow

1. **Manifests.** `train.csv` with columns `path, superclass, subclass` (one row per training image);
   `test.csv` with `id, path`. Different column names: set `data.columns` in the config.
   Class names should be human-readable (they become text prompts); underscores are fine.
2. **Embeddings** (GPU recommended, once per encoder; `configs/encoders.yaml` lists the encoders):
   ```bash
   python scripts/extract_embeddings.py --encoder siglip2 --split train --manifest data/train.csv --image-root data/images
   python scripts/extract_embeddings.py --encoder siglip2 --split test  --manifest data/test.csv  --image-root data/images
   ```
   64×64 inputs are upsampled bicubically to the encoder's resolution; embedding = normalised mean of image and mirror.
3. **External far-novel images** (required for validation, see "Assumptions"):
   `python scripts/make_external.py --out external --folder <non-bird/dog/reptile images>`, then embed with `--split external`.
4. **Text evidence (V4/V5)**, only for encoders with a text tower:
   ```bash
   python scripts/build_vocab.py --train-manifest data/train.csv --roots bird=bird.n.01 dog=dog.n.01 reptile=reptile.n.01 --out vocab/vocab.json
   python scripts/extract_embeddings.py --encoder siglip2 --split text --train-manifest data/train.csv --vocab vocab/vocab.json
   ```
5. **Run.** Copy `configs/default.yaml`, then
   ```bash
   python scripts/run_validation.py --config configs/default.yaml                       # R, V0..V5
   python scripts/run_validation.py --config configs/default.yaml --only V2 V3          # subset
   python scripts/run_validation.py --config configs/default.yaml --ablate evidence routing prior encoder upsample
   python scripts/make_submission.py --config configs/default.yaml --version V2 --out submissions/v2
   ```
   Tables land in `run.out_dir` as CSV (`main_table.csv`, `ablation_*.csv`; the encoder table has per-superclass subclass accuracy).
   Upsampling ablation: extract with `--tag _128 --resolution 128`, list the tag under `ablation.tags`.

## How it maps to the plan

* `hoc/tree.py`: the probability tree (eqs. 1–4). Soft routing, hard routing, and the concatenation ablation
  (`hoc/heads.py: ConcatHead`, scheduled teacher forcing with out-of-fold superclass probabilities).
  `tests/test_core.py` checks Proposition 1 (novel superclass argmax ⇒ novel subclass argmax) and that both outputs sum to 1.
* `hoc/scores.py`: max logit, entropy, kNN cosine distance, relative Mahalanobis on L2-normalised features.
* `hoc/text.py` + `scripts/build_vocab.py`: sibling-vocabulary and other-vocabulary scores. Candidates carry `blocks`
  (synonyms/subcategories of known classes, NegRefine-style) and are removed at fit time, so inside a validation fold
  the held-out class names are *not* removed. That keeps vocabulary coverage honest instead of leaking the answer.
* `hoc/methods.py`: gate training. Near gates: subclass-hold-out folds, per superclass. Far gate: leave-one-superclass-out
  folds plus external images. Gates are always scored on folds they were not trained on.
* `hoc/priors.py`: handout arithmetic (`derive_priors`) and Saerens EM. Prior correction is the logit shift of eq. (5).
* `hoc/trans.py`: cross-fitted train-vs-unlabeled discriminator; dropped automatically if its AUC exceeds `trans_auc_max`.
* `hoc/validate.py`: the simulated test mixture. Held-out subclasses + held-out kept-subclass images + external images,
  subsampled to exactly 21.25 / 50.5 / 28.3. Nested: every gate is trained without ever seeing the evaluation classes.
  The uniform-mixing weight ε is tuned per level on this simulated set; the leaderboard is for confirmation only.

## Assumptions you must check (I could not)

* **Nothing here has run on the real dataset or real encoders.** The sandbox had no GPU, no torch and no dataset.
  The core pipeline is tested end to end on synthetic embeddings (10 tests, all passing); the three
  torch-dependent scripts (`extract_embeddings.py`, `make_external.py --cifar100`) are untested.
  Model identifiers in `configs/encoders.yaml` are best effort. Confirm each loads before the long run.
* **Handout priors.** The defaults (far 0.283, near 0.704) come from the baseline row, reading "1310" as 13.10.
  `hoc.priors.derive_priors` reproduces them; edit `method.far_prior/near_prior` if the handout says otherwise.
* **Submission format is a guess.** `make_submission.py` writes `predictions.csv` (id, superclass, subclass),
  `probabilities.csv` and `.npz`. Adapt the writer to the leaderboard's exact format and cross-entropy convention
  (the V2 submission is the cheap way to find out; expect sub accuracy ≈ 78.7%, 0% on seen, 100% on unseen).
* **External images are required** for validation (the far stratum has no other source in a 3-superclass system).
  `use_ext_for_far: false` keeps them validation-only if the TA says they may not train the far gate.
* **Class names.** Text evidence needs human-readable subclass names. If the labels are ids, add a name column.
* **V0** is a linear probe. If the handout baseline is CLIP zero-shot, V0 will not reproduce its numbers exactly.

## What the synthetic runs showed (read before trusting V5)

These are properties of the method that the harness will measure on your data too; they are not claims about real accuracy.

* V2 reproduces the plan's predicted pattern exactly; V3 and V4 clearly beat it.
* Soft, hard and concat routing landed within noise, as the plan predicted.
* **EM prior estimation over-estimated the far prior** (≈0.5 vs true 0.28), because the gate is trained on fold models and
  deployed on the full model, so it is not perfectly calibrated at test time (the Alexandari et al. caveat). On synthetic data
  `prior_mode=published` beat `em`. Run the `prior` ablation on real data and keep EM only if it wins.
* **The transductive score helped on harder data and hurt when the far gate was already near-perfect.** Run V5 against V4
  and keep it only if it wins on validation; V5 is also the only version that needs permission.

## Layout

```
hoc/            package (data, heads, scores, gates, text, trans, tree, methods, validate, metrics)
scripts/        make_synthetic, extract_embeddings, build_vocab, make_external, run_validation, make_submission
configs/        default.yaml, encoders.yaml
tests/          test_core.py
```
