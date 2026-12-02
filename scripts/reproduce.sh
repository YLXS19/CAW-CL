#!/usr/bin/env bash
# Full pipeline for one dataset: preprocess -> pretrain -> select checkpoint -> evaluate, plus CAW-E2E.
# Usage: bash scripts/reproduce.sh wikipedia   (or reddit)
set -euo pipefail

DATASET=${1:-wikipedia}
CFG=configs/${DATASET}.yaml

if [ ! -f "data/processed/ml_${DATASET}.csv" ]; then
  bash scripts/download_data.sh "${DATASET}"
  python scripts/preprocess.py --dataset "${DATASET}"
fi

for VARIANT in cawcl cawcl_context; do
  python scripts/pretrain.py --config "${CFG}" --variant "${VARIANT}"
  python scripts/select_checkpoint.py --run-dir "runs/${DATASET}/${VARIANT}"
  python scripts/evaluate.py --ckpt "runs/${DATASET}/${VARIANT}/best.pt"
done

python scripts/train_e2e.py --config "${CFG}" --task lp
python scripts/train_e2e.py --config "${CFG}" --task nc
