#!/usr/bin/env bash
# From the released data to validation tables in one command. Works the same on a laptop or a cloud VM.
# It does NOT write a leaderboard file and never uploads anything.
#
#   bash scripts/run_pipeline.sh <DATA_DIR> [config]
#
# <DATA_DIR> holds train_data.csv, superclass_mapping.csv, subclass_mapping.csv, train_images/, test_images/.
# The encoder is the one named in the config (default configs/real.yaml). Steps whose output already
# exists are skipped, so the script can be re-run after an interruption.
set -euo pipefail

DATA=${1:?usage: bash scripts/run_pipeline.sh <DATA_DIR> [config]}
CFG=${2:-configs/real.yaml}
PY=${PYTHON:-python}
DATA=$(cd "$DATA" && pwd)
cd "$(dirname "$0")/.."

ENC=$($PY -c "import sys, yaml; d = yaml.safe_load(open(sys.argv[1]))['data']; print(d['encoder'] + d.get('tag', ''))" "$CFG")
ENC_NAME=$($PY -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['data']['encoder'])" "$CFG")
echo "== encoder: $ENC_NAME   cache: cache/$ENC   data: $DATA"

echo "== 1/5 manifests"
$PY scripts/prepare_data.py --data-dir "$DATA" --out data --expected-test-rows 11180

echo "== 2/5 image embeddings"
for split in train test; do
  if [ -f "cache/$ENC/$split.npy" ]; then echo "   cache/$ENC/$split.npy exists, skipped"
  else $PY scripts/extract_embeddings.py --encoder "$ENC_NAME" --split $split --manifest data/$split.csv --image-root "$DATA"; fi
done

echo "== 3/5 external far-novel images"
[ -f external/external.csv ] || $PY scripts/make_external.py --out external --cifar100
if [ -f "cache/$ENC/external.npy" ]; then echo "   cache/$ENC/external.npy exists, skipped"
else $PY scripts/extract_embeddings.py --encoder "$ENC_NAME" --split external --manifest external/external.csv --image-root external; fi

echo "== 4/5 text vocabulary"
[ -f vocab/vocab.json ] || $PY scripts/build_vocab.py --train-manifest data/train.csv \
    --roots bird=bird.n.01 dog=dog.n.01 reptile=reptile.n.01+amphibian.n.03 --imagenet-other --out vocab/vocab.json
if [ -f "cache/$ENC/text.npz" ]; then echo "   cache/$ENC/text.npz exists, skipped"
elif ! $PY scripts/extract_embeddings.py --encoder "$ENC_NAME" --split text --train-manifest data/train.csv --vocab vocab/vocab.json; then
  echo "   no text tower for $ENC_NAME: text evidence (V4) will be unavailable"
fi

echo "== 5/5 training and validation (heads, gates, simulated test mixture, ablations)"
$PY scripts/run_validation.py --config "$CFG" --ablate evidence routing prior

echo
echo "Done. Tables are in the run.out_dir of $CFG. Nothing was submitted."
echo "To write the leaderboard file when you are ready (still no upload):"
echo "  $PY scripts/make_submission.py --config $CFG --version auto --out submissions/best"
echo "  $PY scripts/check_submission.py --file submissions/best/submission.csv --config $CFG"
