#!/usr/bin/env bash
set -euo pipefail

cd /root/autodl-tmp/FastGen
source /root/autodl-tmp/fastgen_env.sh
source /root/miniconda3/etc/profile.d/conda.sh
conda activate fastgen

python examples/wan22_5b_diffusers_infer.py \
  --manifest examples/metadata.json \
  --case ti2v_long \
  --case ti2v_short \
  --steps 50 \
  --guidance-scale 5.0