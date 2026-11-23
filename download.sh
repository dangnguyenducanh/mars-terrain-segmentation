#!/usr/bin/env bash
# AI4MARS (Curiosity subset, Hugging Face: hassanjbara/AI4MARS) -> data/ai4mars/*.parquet (~6.5 GB)
set -euo pipefail
cd "$(dirname "$0")" && mkdir -p data/ai4mars
BASE=https://huggingface.co/datasets/hassanjbara/AI4MARS/resolve/main/data
{ for s in test_min1 test_min2 test_min3; do echo "$s-00000-of-00001.parquet"; done
  for i in $(seq -w 0 12); do echo "train-000$i-of-00013.parquet"; done; } |
  xargs -P 4 -I{} curl -sfL -C - -o data/ai4mars/{} "$BASE/{}"
ls -lh data/ai4mars
