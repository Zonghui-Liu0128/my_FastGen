# AutoDL FastGen框架Wan2.2-5B Smoke 部署指导

- AutoDL(2张Pro6000)登录方式如下:

ssh -p 34156 root@connect.westd.seetacloud.com

密码: Czy7MhJ8dnJ6

注: 不要把密码写入任何文件或日志。

## 目标

在外部 AutoDL H100 实例上搭建一个用于模拟内网 H100 的 FastGen 训练环境：

- 模型：`Wan-AI/Wan2.2-TI2V-5B-Diffusers`
- 本地代码仓：/Users/zonghuiliu/Documents/Codex/VideoGen/FastGen/
- Smoke 数据：只下载 Hugging Face 数据集 `csusupergear/vipe_fliter_complete` 的 `short/000000.tar`
- 运行环境: 参考FastGen的运行环境安装教程https://github.com/NVlabs/FastGen/tree/main

## 参考依据

- AutoDL 学术资源加速：`https://www.autodl.com/docs/network_turbo/`
- AutoDL 实例目录：`https://www.autodl.com/docs/env/`
- AutoDL HuggingFace 缓存建议：`https://www.autodl.com/docs/huggingface/`
- AutoDL SCP 上传：`https://www.autodl.com/docs/scp/`
- Wan2.2 TI2V 5B Diffusers：`https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers`
- Smoke 数据目录：`https://huggingface.co/datasets/csusupergear/vipe_fliter_complete/tree/main/short`

## 远端目录约定

全部大文件放数据盘：

```bash
/root/autodl-tmp/FastGen                         # FastGen 代码仓
/root/autodl-tmp/fastgen_data/vipe_short         # 只放 short/000000.tar 和解包数据
/root/autodl-tmp/fastgen_data/vipe_short_latents # extract_latent 输出的 latent WebDataset
/root/autodl-tmp/fastgen_models                  # 本地模型目录
/root/autodl-tmp/cache/huggingface               # HF_HOME
/root/autodl-tmp/fastgen_outputs                 # FASTGEN_OUTPUT_ROOT, ckpt/log/config
/root/autodl-tmp/fastgen_env.sh                  # 每次进入 tmux 后 source 的环境文件
```

部署完成后，最终回复用户时按本文末尾“交付位置清单”填写。

## 1. 登录和基础检查

用户给出 SSH 后，在本地终端登录：

```bash
ssh -p <PORT> root@<HOST>
```

进入后启动 tmux，避免 SSH 断开影响部署：

```bash
tmux new -s fastgen
nvidia-smi
df -h / /root/autodl-tmp
```

记录 GPU 型号、显存、CUDA driver 和数据盘剩余空间。

## 2. AutoDL 加速和环境变量

创建统一环境文件：

```bash
cat >/root/autodl-tmp/fastgen_env.sh <<'BASH'
set -a
source /etc/network_turbo || true
export WORK=/root/autodl-tmp/FastGen
export DATA_ROOT=/root/autodl-tmp/fastgen_data
export MODEL_ROOT=/root/autodl-tmp/fastgen_models
export WAN22_MODEL_DIR=/root/autodl-tmp/fastgen_models/Wan2.2-TI2V-5B-Diffusers
export HF_HOME=/root/autodl-tmp/cache/huggingface
export FASTGEN_OUTPUT_ROOT=/root/autodl-tmp/fastgen_outputs
export DATA_ROOT_DIR=/root/autodl-tmp/fastgen_data
export CKPT_ROOT_DIR=/root/autodl-tmp/fastgen_models
export WANDB_MODE=disabled
export WANDB_UPLOAD_CODE=false
set +a
BASH

source /root/autodl-tmp/fastgen_env.sh
mkdir -p "$DATA_ROOT" "$MODEL_ROOT" "$HF_HOME" "$FASTGEN_OUTPUT_ROOT"
```

说明：

- `source /etc/network_turbo` 用于加速 GitHub、Hugging Face 等学术资源。
- 若 Hugging Face 仍不稳定，再临时加 `export HF_ENDPOINT=https://hf-mirror.com` 后重试。
- 如果不再下载 GitHub/HF 资源，可按 AutoDL 文档执行 `unset http_proxy && unset https_proxy`，但训练期间保留通常无妨。

## 3. 安装 FastGen 环境

参考https://github.com/NVlabs/FastGen/tree/main

安装系统工具：

```bash
source /root/autodl-tmp/fastgen_env.sh
apt-get update
apt-get install -y git git-lfs tmux aria2 wget ffmpeg libgl1 libglib2.0-0
git lfs install
```

克隆 FastGen：

```bash
source /root/autodl-tmp/fastgen_env.sh
git clone https://github.com/NVlabs/FastGen.git "$WORK"
cd "$WORK"
```

如果 GitHub clone 失败：

1. 先确认当前 shell 已 `source /etc/network_turbo`。
2. 打开 `https://ghproxy.link/` 查询当前可用代理域名。
3. 用该代理重试 clone，不要硬编码历史代理域名。

创建 conda 环境。若 AutoDL 镜像已提供合适环境，也可以直接激活已有环境：

```bash
source /root/miniconda3/etc/profile.d/conda.sh 2>/dev/null || true
conda create -y -n fastgen python=3.12.3 pip
conda activate fastgen
python -m pip install -U pip setuptools wheel
cd "$WORK"
python -m pip install -e .
python -m pip install -U "huggingface_hub[cli]" pytest
```

验证：

```bash
python - <<'PY'
import torch, fastgen
print("torch", torch.__version__)
print("cuda available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0))
    print("capability", torch.cuda.get_device_capability(0))
print("fastgen import ok")
PY
```

## 4. 上传本地代码

上传当前代码仓中的代码

## 5. 下载模型

优先下载 Diffusers 版本到数据盘本地目录，后续 config 指向本地路径，避免每次启动都查远端：

```bash
source /root/autodl-tmp/fastgen_env.sh
source /root/miniconda3/etc/profile.d/conda.sh 2>/dev/null || true
conda activate fastgen

mkdir -p "$MODEL_ROOT"
hf download Wan-AI/Wan2.2-TI2V-5B-Diffusers --local-dir "$WAN22_MODEL_DIR" \
  || huggingface-cli download Wan-AI/Wan2.2-TI2V-5B-Diffusers --local-dir "$WAN22_MODEL_DIR"
```

如果下载慢或失败：

```bash
export HF_ENDPOINT=https://hf-mirror.com
hf download Wan-AI/Wan2.2-TI2V-5B-Diffusers --local-dir "$WAN22_MODEL_DIR"
```

验证目录至少包含 `vae/`、`tokenizer/`、`text_encoder/` 和 transformer 相关子目录或权重文件：

```bash
find "$WAN22_MODEL_DIR" -maxdepth 2 -type f | sed -n '1,80p'
```

## 6. 只下载一个 smoke 数据包

固定下载 `short/000000.tar`。Hugging Face API 显示该文件约 143.8MB，适合作为 smoke 包。

```bash
source /root/autodl-tmp/fastgen_env.sh
mkdir -p "$DATA_ROOT/vipe_short"

BASE_URL="${HF_ENDPOINT:-https://huggingface.co}"
aria2c -x 8 -s 8 -c \
  -d "$DATA_ROOT/vipe_short" \
  -o 000000.tar \
  "$BASE_URL/datasets/csusupergear/vipe_fliter_complete/resolve/main/short/000000.tar" \
  || wget -c -O "$DATA_ROOT/vipe_short/000000.tar" \
  "$BASE_URL/datasets/csusupergear/vipe_fliter_complete/resolve/main/short/000000.tar"

tar -tf "$DATA_ROOT/vipe_short/000000.tar" | sed -n '1,40p'
```

不要下载 `short/` 目录下的其他 tar，除非用户明确要求扩展 smoke 集。

## 7. 生成 smoke metadata

`extract_latent` 读取 jsonl/csv/json metadata，而不是直接读取 tar。先解包一个 tar，再扫描 mp4 和同名文本：

```bash
source /root/autodl-tmp/fastgen_env.sh
mkdir -p "$DATA_ROOT/vipe_short/raw_000000"
tar -xf "$DATA_ROOT/vipe_short/000000.tar" -C "$DATA_ROOT/vipe_short/raw_000000"

python - <<'PY'
from pathlib import Path
import json
import re

root = Path("/root/autodl-tmp/fastgen_data/vipe_short/raw_000000")
out = Path("/root/autodl-tmp/fastgen_data/vipe_short/smoke_metadata.jsonl")
limit = 8
video_exts = {".mp4", ".webm", ".mov", ".mkv"}
text_exts = [".txt", ".caption", ".prompt"]

def clean_key(path: Path, idx: int) -> str:
    stem = re.sub(r"[^0-9A-Za-z_.-]+", "_", path.stem)
    return f"smoke_{idx:04d}_{stem}"

videos = sorted(p for p in root.rglob("*") if p.suffix.lower() in video_exts)
rows = []
for idx, video in enumerate(videos[:limit]):
    prompt = ""
    for ext in text_exts:
        candidate = video.with_suffix(ext)
        if candidate.exists():
            prompt = candidate.read_text(encoding="utf-8", errors="ignore").strip()
            break
    if not prompt:
        json_candidate = video.with_suffix(".json")
        if json_candidate.exists():
            data = json.loads(json_candidate.read_text(encoding="utf-8"))
            prompt = data.get("prompt") or data.get("caption") or data.get("text") or ""
    if not prompt:
        prompt = "a short video"
    rows.append({
        "key": clean_key(video, idx),
        "video_path": str(video),
        "prompt": prompt,
    })

if not rows:
    raise SystemExit(f"No video files found under {root}")

out.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
print(f"wrote {len(rows)} rows to {out}")
PY

sed -n '1,5p' "$DATA_ROOT/vipe_short/smoke_metadata.jsonl"
```

`limit = 8` 是 smoke/debug 限制。需要更快可改成 1-2；需要稍充分可改成 16。

## 8. 抽取 Wan2.2 latent(先不做)

```bash
source /root/autodl-tmp/fastgen_env.sh
source /root/miniconda3/etc/profile.d/conda.sh 2>/dev/null || true
conda activate fastgen
cd "$WORK"

python -m extract_latent \
  --metadata "$DATA_ROOT/vipe_short/smoke_metadata.jsonl" \
  --output-dir "$DATA_ROOT/vipe_short_latents" \
  --task ti2v \
  --model-id-or-local-path "$WAN22_MODEL_DIR" \
  --sequence-length 81 \
  --width 1280 \
  --height 704 \
  --save-dtype bfloat16 \
  --decode-max-samples 1 \
  --skip-errors
```

验证输出：

```bash
find "$DATA_ROOT/vipe_short_latents" -maxdepth 2 -type f | sort
python - <<'PY'
import json
from pathlib import Path
p = Path("/root/autodl-tmp/fastgen_data/vipe_short_latents/extract_report.json")
report = json.loads(p.read_text())
print("samples", len(report["samples"]))
print("errors", len(report["errors"]))
print("expected_latent_shape", report["expected_latent_shape"])
print("first sample", report["samples"][0] if report["samples"] else None)
PY
```

如果 `errors > 0`，先检查视频是否过短、tar 内文本命名是否不匹配、或显存是否不足。不要继续训练一个空 latent 目录。

## 9. 创建 smoke 训练 config(不做)

在远端创建本地配置文件：

```bash
source /root/autodl-tmp/fastgen_env.sh
cd "$WORK"
mkdir -p fastgen/configs/experiments/local

cat >fastgen/configs/experiments/local/wan22_i2v_dmd2_smoke_latent.py <<'PY'
from fastgen.configs.experiments.WanI2V.config_dmd2_wan22_5b import create_config as create_base_config
from fastgen.configs.data import VideoLatentLoaderConfig


LATENT_DIR = "/root/autodl-tmp/fastgen_data/vipe_short_latents"
MODEL_DIR = "/root/autodl-tmp/fastgen_models/Wan2.2-TI2V-5B-Diffusers"


def create_config():
    config = create_base_config()

    config.model.net.model_id_or_local_path = MODEL_DIR
    config.dataloader_train = VideoLatentLoaderConfig
    config.dataloader_train.datatags = [f"WDS:{LATENT_DIR}"]
    config.dataloader_train.batch_size = 1
    config.dataloader_train.num_workers = 1
    config.dataloader_train.key_map = {
        "real": "latent.pth",
        "condition": "txt_emb.pth",
        "first_frame_cond": "first_frame_cond.pth",
    }
    config.dataloader_train.files_map = {
        "neg_condition": f"{LATENT_DIR}/neg_prompt_emb.npy",
    }

    config.trainer.max_iter = 5
    config.trainer.logging_iter = 1
    config.trainer.save_ckpt_iter = 5
    config.trainer.validation_iter = 1000000
    config.trainer.resume = False
    config.trainer.fsdp = True
    config.trainer.ddp = False

    config.log_config.group = "autodl_smoke"
    config.log_config.name = "wan22_i2v_dmd2_latent_000000"
    config.log_config.wandb_mode = "disabled"
    return config
PY
```

说明：

- 该配置继承 `WanI2V/config_dmd2_wan22_5b.py`，因此仍使用 Wan2.2 5B DMD2。
- `model.net.model_id_or_local_path` 指向本地 Diffusers 模型目录；teacher/fake score 默认复用同一 net config。
- `VideoLatentLoaderConfig` 读取 `extract_latent` 生成的 `latent.pth`、`txt_emb.pth`、`first_frame_cond.pth` 和 `neg_prompt_emb.npy`。

快速解析验证：

```bash
source /root/autodl-tmp/fastgen_env.sh
source /root/miniconda3/etc/profile.d/conda.sh 2>/dev/null || true
conda activate fastgen
cd "$WORK"

python - <<'PY'
from fastgen.configs.experiments.local.wan22_i2v_dmd2_smoke_latent import create_config
c = create_config()
print(c.model.net.model_id_or_local_path)
print(c.dataloader_train.datatags)
print(c.dataloader_train.key_map)
print(c.log_config.save_path)
PY
```

## 10. 运行 smoke 训练(不做)

单卡 smoke：

```bash
source /root/autodl-tmp/fastgen_env.sh
source /root/miniconda3/etc/profile.d/conda.sh 2>/dev/null || true
conda activate fastgen
cd "$WORK"

torchrun --nproc_per_node=1 train.py \
  --config=fastgen/configs/experiments/local/wan22_i2v_dmd2_smoke_latent.py
```

多卡 smoke：

```bash
GPU_COUNT=$(nvidia-smi -L | wc -l)
torchrun --nproc_per_node="$GPU_COUNT" train.py \
  --config=fastgen/configs/experiments/local/wan22_i2v_dmd2_smoke_latent.py
```

成功标准：

- 进入训练 loop。
- 至少打印一次 loss 或 optimizer 日志。
- `$FASTGEN_OUTPUT_ROOT/fastgen/autodl_smoke/wan22_i2v_dmd2_latent_000000/config.yaml` 存在。
- 5 iter 完成后，`checkpoints/0000005.pth` 或对应 iteration checkpoint 存在。

若 OOM：

1. 记录 OOM 出现阶段：模型初始化、latent 抽取、student update、fake_score/discriminator update。
2. 保留 `nvidia-smi`、完整 traceback、当前 GPU 数量。
3. 若只有 1 卡 H100，优先改成多卡 FSDP 重试；不要先改模型或训练方法。

## 11. 可选：直接 raw WebDataset smoke(不做)

如果只想验证 FastGen 原始 `VideoLoaderConfig` 是否能读数据 tar，可创建一个 raw config，不经过 `extract_latent`：

```bash
cd "$WORK"
cat >fastgen/configs/experiments/local/wan22_i2v_dmd2_smoke_raw.py <<'PY'
from fastgen.configs.experiments.WanI2V.config_dmd2_wan22_5b import create_config as create_base_config


def create_config():
    config = create_base_config()
    config.model.net.model_id_or_local_path = "/root/autodl-tmp/fastgen_models/Wan2.2-TI2V-5B-Diffusers"
    config.dataloader_train.datatags = ["WDS:/root/autodl-tmp/fastgen_data/vipe_short"]
    config.dataloader_train.batch_size = 1
    config.dataloader_train.num_workers = 1
    config.trainer.max_iter = 
    config.trainer.logging_iter = 1
    config.trainer.save_ckpt_iter = 2
    config.trainer.validation_iter = 1000000
    config.trainer.resume = False
    config.trainer.fsdp = True
    config.log_config.group = "autodl_smoke"
    config.log_config.name = "wan22_i2v_dmd2_raw_000000"
    config.log_config.wandb_mode = "disabled"
    return config
PY

torchrun --nproc_per_node=1 train.py \
  --config=fastgen/configs/experiments/local/wan22_i2v_dmd2_smoke_raw.py
```

这个路径会在训练时在线编码视频和 prompt，适合验证原始 tar 读取；正式调试仍优先使用 latent smoke，速度和可重复性更好。

## 12. 交付位置清单

部署完成后，给用户的简洁回复应包含这些路径：

```text
FastGen 代码:
/root/autodl-tmp/FastGen

上传的 extract_latent:
/root/autodl-tmp/FastGen/extract_latent

可选上传的 extract_latent 测试:
/root/autodl-tmp/FastGen/tests/test_extract_latent.py

环境变量文件:
/root/autodl-tmp/fastgen_env.sh

Conda 环境:
fastgen

Wan2.2 TI2V 5B Diffusers 模型:
/root/autodl-tmp/fastgen_models/Wan2.2-TI2V-5B-Diffusers

HF cache:
/root/autodl-tmp/cache/huggingface

Smoke 原始数据包:
/root/autodl-tmp/fastgen_data/vipe_short/000000.tar

Smoke 解包数据:
/root/autodl-tmp/fastgen_data/vipe_short/raw_000000

Smoke metadata:
/root/autodl-tmp/fastgen_data/vipe_short/smoke_metadata.jsonl

Smoke latent WebDataset:(先不做)
/root/autodl-tmp/fastgen_data/vipe_short_latents

Smoke latent report:(先不做)
/root/autodl-tmp/fastgen_data/vipe_short_latents/extract_report.json

Smoke 训练 config:(先不做)
/root/autodl-tmp/FastGen/fastgen/configs/experiments/local/wan22_i2v_dmd2_smoke_latent.py

Smoke 训练输出:(先不做)
/root/autodl-tmp/fastgen_outputs/fastgen/autodl_smoke/wan22_i2v_dmd2_latent_000000
```
