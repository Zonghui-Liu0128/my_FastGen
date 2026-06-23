#!/usr/bin/env bash
set -euo pipefail

cd /root/autodl-tmp/FastGen
mkdir -p examples/results_wan22_5b_diffusers/logs

CUDA_VISIBLE_DEVICES=0 bash examples/run_wan22_5b_diffusers_ti2v_cases.sh \
  > examples/results_wan22_5b_diffusers/logs/ti2v_cases.log 2>&1 &
pid_ti2v=$!

CUDA_VISIBLE_DEVICES=1 bash examples/run_wan22_5b_diffusers_t2v_cases.sh \
  > examples/results_wan22_5b_diffusers/logs/t2v_cases.log 2>&1 &
pid_t2v=$!

echo "started ti2v pid=${pid_ti2v}, t2v pid=${pid_t2v}"
wait "${pid_ti2v}"
wait "${pid_t2v}"
echo "all Wan2.2-5B Diffusers example cases completed"
