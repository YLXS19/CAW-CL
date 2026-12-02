#!/usr/bin/env bash
# Download the Wikipedia and Reddit interaction datasets released with JODIE (Kumar et al., 2019).
# Sizes: wikipedia.csv ~0.5 GB, reddit.csv ~2.4 GB.
# Usage: bash scripts/download_data.sh [wikipedia] [reddit]
set -euo pipefail

datasets=("$@")
if [ ${#datasets[@]} -eq 0 ]; then
  datasets=(wikipedia reddit)
fi

mkdir -p data/raw
for name in "${datasets[@]}"; do
  if [ -f "data/raw/${name}.csv" ]; then
    echo "data/raw/${name}.csv already exists, skipping"
    continue
  fi
  echo "Downloading ${name}.csv ..."
  curl -L --fail -o "data/raw/${name}.csv" "http://snap.stanford.edu/jodie/${name}.csv"
done
