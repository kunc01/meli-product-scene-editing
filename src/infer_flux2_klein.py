"""Unified FLUX.2 [klein] 4B inference runner with matched seeds, latency & peak VRAM logging.

Supports:
  - prompt_only_base     : FLUX.2-klein-base-4B, 50 steps, CFG 4.0, strong zero-metadata prompt
  - lora_raw_base        : FLUX.2-klein-base-4B + LoRA (raw instructions), 50 steps, CFG 4.0
  - lora_recap_base      : FLUX.2-klein-base-4B + LoRA (recaptioned + style triggers), 50 steps, CFG 4.0
  - distilled_4step_base : FLUX.2-klein-4B (4-step distilled), 4 steps, CFG 1.0, NO adapter
  - distilled_4step_lora : FLUX.2-klein-4B (4-step distilled) + LoRA adapter, 4 steps, CFG 1.0
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import time
from pathlib import Path

import numpy as np
import torch
from diffusers import Flux2KleinPipeline
from PIL import Image
from tqdm import tqdm
import yaml

from src.prompts import (
    build_raw_prompt,
    build_recaptioned_infer_prompt,
    build_strong_prompt_only,
)


def get_env_versions() -> dict:
    pkgs = ["torch", "diffusers", "transformers", "peft", "accelerate", "safetensors"]
    versions = {}
    for p in pkgs:
        try:
            versions[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            versions[p] = "not-installed"
    return versions


def select_prompt(row: dict, prompt_mode: str) -> str:
    if prompt_mode == "raw":
        return build_raw_prompt(row)
    if prompt_mode == "strong":
        return build_strong_prompt_only(row)
    if prompt_mode == "recaptioned":
        return build_recaptioned_infer_prompt(row)
    raise ValueError(f"Unknown prompt_mode: {prompt_mode}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment_config.yaml"))
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=str, default=None, help="Override HF model ID")
    parser.add_argument("--use-distilled", action="store_true", help="Use 4-step FLUX.2-klein-4B")
    parser.add_argument("--lora-path", type=str, default=None, help="Directory or safetensors path for LoRA")
    parser.add_argument("--lora-weight-name", type=str, default="pytorch_lora_weights.safetensors")
    parser.add_argument("--lora-scale", type=float, default=1.0)
    parser.add_argument("--prompt-mode", choices=["raw", "strong", "recaptioned"], default="strong")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--guidance-scale", type=float, default=None)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16

    model_id = args.checkpoint or (
        cfg["project"]["distilled_checkpoint"] if args.use_distilled else cfg["project"]["base_checkpoint"]
    )
    steps = args.steps if args.steps is not None else (
        int(cfg["inference"]["distilled_steps"]) if args.use_distilled else int(cfg["inference"]["base_steps"])
    )
    guidance = args.guidance_scale if args.guidance_scale is not None else (
        float(cfg["inference"]["distilled_guidance_scale"]) if args.use_distilled else float(cfg["inference"]["base_guidance_scale"])
    )
    height = int(cfg["inference"]["height"])
    width = int(cfg["inference"]["width"])
    seed_base = int(cfg["inference"]["seed_base"])

    rows = [json.loads(l) for l in open(args.dataset_dir / "pairs.jsonl", encoding="utf-8")]
    target_rows = [(i, r) for i, r in enumerate(rows) if r["split"] == args.split]
    if args.limit > 0:
        target_rows = target_rows[: args.limit]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    print(f"[{args.run_name}] Loading {model_id} (steps={steps}, cfg={guidance}, prompt={args.prompt_mode}) ...")
    pipe = Flux2KleinPipeline.from_pretrained(model_id, torch_dtype=dtype)
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) if device == "cuda" else 0.0
    if device == "cuda" and total_vram_gb < 18.0:
        pipe.enable_model_cpu_offload()
        print(f"[{args.run_name}] Enabled model_cpu_offload for {total_vram_gb:.1f}GB GPU")
    else:
        pipe.to(device)

    lora_loaded = False
    if args.lora_path:
        lp = Path(args.lora_path)
        print(f"[{args.run_name}] Reloading LoRA weights from {lp} (scale={args.lora_scale}) ...")
        if lp.is_file():
            pipe.load_lora_weights(str(lp.parent), weight_name=lp.name)
        else:
            pipe.load_lora_weights(str(lp), weight_name=args.lora_weight_name)
        if args.lora_scale != 1.0:
            pipe.fuse_lora(lora_scale=args.lora_scale)
        lora_loaded = True

    latencies = []
    records = []

    for pair_idx, r in tqdm(target_rows, desc=args.run_name):
        sku = r["sku"]
        style_id = r["style_id"]
        seed = seed_base + pair_idx
        prompt = select_prompt(r, args.prompt_mode)
        ref_img = Image.open(args.dataset_dir / r["reference"]).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)

        gen = torch.Generator(device=device).manual_seed(seed)
        t0 = time.perf_counter()
        out_img = pipe(
            prompt=prompt,
            image=ref_img,
            height=height,
            width=width,
            num_inference_steps=steps,
            guidance_scale=guidance,
            generator=gen,
        ).images[0]
        if device == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        latencies.append(dt)

        out_path = args.out_dir / f"{sku}__{style_id}.png"
        out_img.save(out_path)
        records.append({
            "pair_idx": pair_idx,
            "sku": sku,
            "style_id": style_id,
            "seed": seed,
            "prompt": prompt,
            "latency_sec": round(dt, 3),
            "output_path": str(out_path),
        })

    peak_vram_gb = (
        torch.cuda.max_memory_allocated() / (1024 ** 3) if device == "cuda" else 0.0
    )
    meta = {
        "run_name": args.run_name,
        "checkpoint": model_id,
        "use_distilled": args.use_distilled,
        "lora_path": args.lora_path,
        "lora_loaded": lora_loaded,
        "lora_scale": args.lora_scale if lora_loaded else None,
        "prompt_mode": args.prompt_mode,
        "steps": steps,
        "guidance_scale": guidance,
        "height": height,
        "width": width,
        "seed_base": seed_base,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "num_images": len(records),
        "mean_latency_sec": round(float(np.mean(latencies)), 3),
        "p50_latency_sec": round(float(np.percentile(latencies, 50)), 3),
        "p95_latency_sec": round(float(np.percentile(latencies, 95)), 3),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "env_versions": get_env_versions(),
        "records": records,
    }
    with open(args.out_dir / "run_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"✅ [{args.run_name}] Done! mean={meta['mean_latency_sec']}s | p95={meta['p95_latency_sec']}s | peak_vram={meta['peak_vram_gb']}GB")


if __name__ == "__main__":
    main()
