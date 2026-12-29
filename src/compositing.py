"""Approach 2: Simple Foreground Compositing Baseline.

Extracts the catalog SKU using BiRefNet, generates a style-matched empty scene using the shared
FLUX.2 [klein] Base 4B checkpoint (matched seeds), adds a soft contact shadow, and composites the
catalog foreground cleanly onto the backdrop.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from diffusers import Flux2KleinPipeline
from PIL import Image, ImageFilter
from torchvision import transforms
from transformers import AutoModelForImageSegmentation
from tqdm import tqdm
import yaml

from src.prompts import build_bg_generation_prompt


def composite_foreground_with_shadow(
    catalog_rgb: Image.Image,
    alpha_mask_f32: np.ndarray,
    bg_rgb: Image.Image,
    shadow_opacity: float = 0.32,
    edge_erode_px: int = 1,
) -> Image.Image:
    """Alpha-composite foreground product onto background with gentle edge cleanup & contact shadow."""
    w, h = catalog_rgb.size
    bg = bg_rgb.resize((w, h), Image.Resampling.LANCZOS).convert("RGBA")
    fg = catalog_rgb.convert("RGBA")

    # Gentle morphological erosion (1px) + 1px feather to suppress white studio halo
    mask_u8 = np.clip(alpha_mask_f32 * 255.0, 0, 255).astype(np.uint8)
    mask_pil = Image.fromarray(mask_u8, mode="L")
    if edge_erode_px > 0:
        mask_pil = mask_pil.filter(ImageFilter.MinFilter(size=2 * edge_erode_px + 1))
    mask_pil = mask_pil.filter(ImageFilter.GaussianBlur(radius=0.8))

    # Synthesize a soft elliptical contact shadow under the product's bottom edge
    ys, xs = np.where(np.array(mask_pil) > 128)
    shadow_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    if len(ys) > 20:
        y_bot = int(ys.max())
        x_min, x_max = int(xs.min()), int(xs.max())
        bw = max(x_max - x_min, 20)
        sh_h = max(int(bw * 0.08), 14)
        sh_arr = np.zeros((h, w), dtype=np.float32)
        yy, xx = np.ogrid[:h, :w]
        cx = 0.5 * (x_min + x_max)
        cy = min(h - 1, y_bot - int(sh_h * 0.15))
        rx = max(bw * 0.44, 10.0)
        ry = max(sh_h * 0.55, 6.0)
        dist2 = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
        ell = np.clip(1.0 - dist2, 0.0, 1.0) ** 1.6
        sh_alpha = np.clip(ell * 255.0 * shadow_opacity, 0, 255).astype(np.uint8)
        sh_pil = Image.fromarray(sh_alpha, mode="L").filter(ImageFilter.GaussianBlur(radius=14))
        shadow_layer.putalpha(sh_pil)

    comp = Image.alpha_composite(bg, shadow_layer)
    fg.putalpha(mask_pil)
    comp = Image.alpha_composite(comp, fg)
    return comp.convert("RGB")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment_config.yaml"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--limit", type=int, default=0, help="0 means all rows in split")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16

    rows = [json.loads(l) for l in open(args.dataset_dir / "pairs.jsonl", encoding="utf-8")]
    target_rows = [(i, r) for i, r in enumerate(rows) if r["split"] == args.split]
    if args.limit > 0:
        target_rows = target_rows[: args.limit]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    mask_dir = args.out_dir / "_masks"
    mask_dir.mkdir(parents=True, exist_ok=True)

    # Phase 1: Extract BiRefNet masks for all unique SKUs first (then free VRAM cleanly)
    print(f"[Compositing] Stage 1: Extracting foreground masks with {cfg['project']['segmentation_model']} ...")
    seg_model = AutoModelForImageSegmentation.from_pretrained(
        cfg["project"]["segmentation_model"], trust_remote_code=True
    ).to(device).eval()
    seg_tf = transforms.Compose([
        transforms.Resize((1024, 1024)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    sku_masks: dict[str, np.ndarray] = {}
    seg_times: dict[str, float] = {}
    with torch.no_grad():
        for _, r in target_rows:
            sku = r["sku"]
            if sku in sku_masks:
                continue
            img = Image.open(args.dataset_dir / r["reference"]).convert("RGB")
            t0 = time.perf_counter()
            x = seg_tf(img).unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
                pred = seg_model(x)[-1].sigmoid()[0, 0].float().cpu().numpy()
            if device == "cuda":
                torch.cuda.synchronize()
            seg_times[sku] = time.perf_counter() - t0
            sku_masks[sku] = pred
            Image.fromarray((pred * 255).astype(np.uint8)).save(mask_dir / f"{sku}_mask.png")

    del seg_model
    torch.cuda.empty_cache()

    # Phase 2: Generate style backdrops with FLUX.2 [klein] Base 4B and composite
    print(f"[Compositing] Stage 2: Generating backdrops with {cfg['project']['base_checkpoint']} ...")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    pipe = Flux2KleinPipeline.from_pretrained(
        cfg["project"]["base_checkpoint"], torch_dtype=dtype
    )
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) if device == "cuda" else 0.0
    if device == "cuda" and total_vram_gb < 18.0:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)

    seed_base = int(cfg["inference"]["seed_base"])
    steps = int(cfg["inference"]["base_steps"])
    guidance = float(cfg["inference"]["base_guidance_scale"])
    height = int(cfg["inference"]["height"])
    width = int(cfg["inference"]["width"])

    latencies = []
    records = []
    for pair_idx, r in tqdm(target_rows, desc="Compositing baseline"):
        sku = r["sku"]
        style_id = r["style_id"]
        seed = seed_base + pair_idx
        bg_prompt = build_bg_generation_prompt(r)

        t0 = time.perf_counter()
        gen = torch.Generator(device=device).manual_seed(seed)
        bg_img = pipe(
            prompt=bg_prompt,
            height=height,
            width=width,
            num_inference_steps=steps,
            guidance_scale=guidance,
            generator=gen,
        ).images[0]

        cat_img = Image.open(args.dataset_dir / r["reference"]).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
        mask_resized = np.array(
            Image.fromarray((sku_masks[sku] * 255).astype(np.uint8)).resize((width, height), Image.Resampling.BILINEAR)
        ).astype(np.float32) / 255.0
        comp_img = composite_foreground_with_shadow(cat_img, mask_resized, bg_img)
        if device == "cuda":
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) + seg_times[sku]
        latencies.append(dt)

        out_path = args.out_dir / f"{sku}__{style_id}.png"
        comp_img.save(out_path)
        records.append({
            "pair_idx": pair_idx,
            "sku": sku,
            "style_id": style_id,
            "seed": seed,
            "latency_sec": round(dt, 3),
            "output_path": str(out_path),
        })

    peak_vram_gb = (
        torch.cuda.max_memory_allocated() / (1024 ** 3) if device == "cuda" else 0.0
    )
    meta = {
        "method": "simple_compositing",
        "base_checkpoint": cfg["project"]["base_checkpoint"],
        "segmentation_model": cfg["project"]["segmentation_model"],
        "steps": steps,
        "guidance_scale": guidance,
        "num_images": len(records),
        "mean_latency_sec": round(float(np.mean(latencies)), 3),
        "p50_latency_sec": round(float(np.percentile(latencies, 50)), 3),
        "p95_latency_sec": round(float(np.percentile(latencies, 95)), 3),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "records": records,
    }
    with open(args.out_dir / "run_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"✅ Compositing done -> {args.out_dir} | mean={meta['mean_latency_sec']}s | peak_vram={meta['peak_vram_gb']}GB")


if __name__ == "__main__":
    main()
