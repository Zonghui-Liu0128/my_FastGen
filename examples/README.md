# Wan2.2-5B Diffusers Inference

本目录用于测试 `Wan-AI/Wan2.2-TI2V-5B-Diffusers` 的 T2V/TI2V 推理。

默认远端路径：

```bash
cd /root/autodl-tmp/FastGen
source /root/autodl-tmp/fastgen_env.sh
source /root/miniconda3/etc/profile.d/conda.sh
conda activate fastgen
```

模型目录：

```bash
/root/autodl-tmp/fastgen_models/Wan2.2-TI2V-5B-Diffusers
```

## 单 Case 推理

case 定义在 `examples/wan22_5b_diffusers_cases.json`。

TI2V 单 case：

```bash
CUDA_VISIBLE_DEVICES=0 python examples/wan22_5b_diffusers_infer.py \
  --manifest examples/wan22_5b_diffusers_cases.json \
  --case ti2v_long \
  --steps 50 \
  --guidance-scale 5.0 \
  --seed 1
```

T2V 单 case：

```bash
CUDA_VISIBLE_DEVICES=0 python examples/wan22_5b_diffusers_infer.py \
  --manifest examples/wan22_5b_diffusers_cases.json \
  --case t2v_long \
  --steps 50 \
  --guidance-scale 5.0 \
  --seed 101
```

输出会写到 case 里的 `output_file`，默认在：

```bash
examples/results_wan22_5b_diffusers/
```

## 多 Batch 推理

同一个进程只能跑同一种 task，这样 pipeline 只加载一次。

TI2V batch：

```bash
CUDA_VISIBLE_DEVICES=0 python examples/wan22_5b_diffusers_infer.py \
  --manifest examples/wan22_5b_diffusers_cases.json \
  --case ti2v_long \
  --case ti2v_short \
  --steps 50 \
  --guidance-scale 5.0 \
  --seed 1
```

T2V batch：

```bash
CUDA_VISIBLE_DEVICES=1 python examples/wan22_5b_diffusers_infer.py \
  --manifest examples/wan22_5b_diffusers_cases.json \
  --case t2v_long \
  --case t2v_short \
  --steps 50 \
  --guidance-scale 5.0 \
  --seed 101
```

双 GPU 并行跑全部 case：

```bash
bash examples/run_wan22_5b_diffusers_all_parallel.sh
```

该脚本会让 GPU0 跑 TI2V long/short，GPU1 跑 T2V long/short。

## 推理脚本 Example

```bash
#!/usr/bin/env bash
set -euo pipefail

cd /root/autodl-tmp/FastGen
source /root/autodl-tmp/fastgen_env.sh
source /root/miniconda3/etc/profile.d/conda.sh
conda activate fastgen

CUDA_VISIBLE_DEVICES=0 python examples/wan22_5b_diffusers_infer.py \
  --manifest examples/wan22_5b_diffusers_cases.json \
  --case ti2v_long \
  --steps 50 \
  --guidance-scale 5.0
```
