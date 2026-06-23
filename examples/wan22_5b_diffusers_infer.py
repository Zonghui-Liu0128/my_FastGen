from __future__ import annotations

import argparse
import gc
import json
import re
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageOps
from diffusers import WanImageToVideoPipeline, WanPipeline
from diffusers.utils import export_to_video


def _collapse_ws(text: str) -> str:
    return " ".join(text.strip().split())


def read_prompt_file(path: Path) -> tuple[str, str]:
    text = path.read_text(encoding="utf-8")
    match = re.search(r"(?is)\bnegative\s+prompt\s*:\s*", text)
    if match:
        prompt_text = text[: match.start()]
        negative_text = text[match.end() :]
    else:
        prompt_text = text
        negative_text = ""
    prompt_text = re.sub(r"(?is)^\s*prompt\s*:\s*", "", prompt_text)
    return _collapse_ws(prompt_text), _collapse_ws(negative_text)


def resolve_case_path(manifest_dir: Path, value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value)
    if not path.is_absolute():
        path = manifest_dir / path
    return path


def cover_crop_image(image_path: Path, height: int, width: int, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
    scale = max(width / image.width, height / image.height)
    resized_width = round(image.width * scale)
    resized_height = round(image.height * scale)
    image = image.resize((resized_width, resized_height), Image.Resampling.LANCZOS)
    left = (resized_width - width) // 2
    top = (resized_height - height) // 2
    image = image.crop((left, top, left + width, top + height))
    image.save(output_path, quality=95)
    print(
        f"[preprocess] {image_path.name}: resized={resized_width}x{resized_height}, "
        f"crop=({left},{top},{width},{height}), saved={output_path}",
        flush=True,
    )
    return output_path


def load_pipeline(task: str, model_path: str, device: str, cpu_offload: bool):
    pipe_cls = WanImageToVideoPipeline if task == "ti2v" else WanPipeline
    pipe = pipe_cls.from_pretrained(model_path, torch_dtype=torch.bfloat16, local_files_only=True)
    if cpu_offload:
        pipe.enable_model_cpu_offload(device=device)
    else:
        pipe.to(device)
    return pipe


def validate_case(case: dict[str, Any], manifest_dir: Path) -> None:
    required = {"name", "task", "prompt_file", "height", "width", "num_frames", "fps", "output_file"}
    missing = sorted(required - set(case))
    if missing:
        raise ValueError(f"case {case.get('name', '<unnamed>')} missing fields: {missing}")
    if case["task"] not in {"t2v", "ti2v"}:
        raise ValueError(f"case {case['name']} has invalid task {case['task']}")
    if case["height"] % 16 != 0 or case["width"] % 16 != 0:
        raise ValueError(f"case {case['name']} height/width must be divisible by 16")
    if (case["num_frames"] - 1) % 4 != 0:
        raise ValueError(f"case {case['name']} num_frames must satisfy (num_frames - 1) % 4 == 0")
    prompt_file = resolve_case_path(manifest_dir, case["prompt_file"])
    if prompt_file is None or not prompt_file.is_file():
        raise FileNotFoundError(f"case {case['name']} prompt not found: {prompt_file}")
    image_file = resolve_case_path(manifest_dir, case.get("image_file"))
    if case["task"] == "ti2v" and (image_file is None or not image_file.is_file()):
        raise FileNotFoundError(f"case {case['name']} image not found: {image_file}")


def run_case(
    pipe,
    case: dict[str, Any],
    manifest_dir: Path,
    model_task: str,
    model_seed: int,
    steps: int,
    guidance_scale: float,
    device: str,
) -> Path:
    prompt_file = resolve_case_path(manifest_dir, case["prompt_file"])
    assert prompt_file is not None
    prompt, negative_prompt = read_prompt_file(prompt_file)

    output_path = resolve_case_path(manifest_dir, case["output_file"])
    assert output_path is not None
    output_path.parent.mkdir(parents=True, exist_ok=True)

    generator = torch.Generator(device=device).manual_seed(model_seed)
    kwargs = {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "height": int(case["height"]),
        "width": int(case["width"]),
        "num_frames": int(case["num_frames"]),
        "num_inference_steps": steps,
        "guidance_scale": guidance_scale,
        "generator": generator,
    }

    if model_task == "ti2v":
        image_file = resolve_case_path(manifest_dir, case.get("image_file"))
        assert image_file is not None
        first_frame_path = output_path.parent / "preprocessed_first_frames" / (
            output_path.stem + f"_first_frame_{case['height']}x{case['width']}.jpg"
        )
        kwargs["image"] = Image.open(
            cover_crop_image(image_file, int(case["height"]), int(case["width"]), first_frame_path)
        ).convert("RGB")

    print(
        f"[run] {case['name']} task={model_task} size={case['height']}x{case['width']} "
        f"frames={case['num_frames']} fps={case['fps']} steps={steps} guidance={guidance_scale}",
        flush=True,
    )
    start = time.time()
    result = pipe(**kwargs)
    video = result.frames[0]
    export_to_video(video, str(output_path), fps=int(case["fps"]))
    elapsed = time.time() - start
    print(f"[done] {case['name']} saved={output_path} elapsed_sec={elapsed:.1f}", flush=True)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Wan2.2-5B Diffusers T2V/TI2V examples.")
    parser.add_argument("--manifest", default="examples/wan22_5b_diffusers_cases.json")
    parser.add_argument("--case", action="append", dest="case_names", required=True)
    parser.add_argument("--model", default="/root/autodl-tmp/fastgen_models/Wan2.2-TI2V-5B-Diffusers")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance-scale", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cpu-offload", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    manifest_path = Path(args.manifest).resolve()
    manifest_dir = manifest_path.parent
    cases = json.loads(manifest_path.read_text(encoding="utf-8"))
    selected = [case for case in cases if case["name"] in set(args.case_names)]
    selected_names = {case["name"] for case in selected}
    missing_names = sorted(set(args.case_names) - selected_names)
    if missing_names:
        raise ValueError(f"case names not found in manifest: {missing_names}")
    for case in selected:
        validate_case(case, manifest_dir)

    tasks = {case["task"] for case in selected}
    if len(tasks) != 1:
        raise ValueError(f"selected cases must share one task so the pipeline is loaded once; got {sorted(tasks)}")
    task = tasks.pop()
    print(f"[manifest] {manifest_path}", flush=True)
    print(f"[cases] {', '.join(case['name'] for case in selected)}", flush=True)
    if args.dry_run:
        print("[dry-run] manifest and case files are valid", flush=True)
        return

    pipe = load_pipeline(task, args.model, args.device, args.cpu_offload)
    try:
        for idx, case in enumerate(selected):
            run_case(
                pipe=pipe,
                case=case,
                manifest_dir=manifest_dir,
                model_task=task,
                model_seed=args.seed + idx,
                steps=args.steps,
                guidance_scale=args.guidance_scale,
                device=args.device,
            )
    finally:
        del pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
