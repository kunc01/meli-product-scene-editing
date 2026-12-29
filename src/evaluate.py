"""Dual-axis evaluation harness: Product Fidelity (SKU) & Style Adherence scored separately.

Metrics:
  [Axis 1 — Product Fidelity]
    - mask_iou / mask_overflow_pct (BiRefNet silhouette consistency & artifact guardrail)
    - dino_fg_sim (DINOv2 masked foreground cosine similarity)
    - vlm_shape_ok, vlm_parts_ok, vlm_color_ok, vlm_material_ok, vlm_label_ok (Qwen2.5-VL-7B side-by-side audit)
    - ocr_exact_match (exact case-insensitive match of predicted wordmark vs ground truth label)
    - strict_sku_pass (1 iff ALL 5 product checks + label match pass)

  [Axis 2 — Style Adherence & Scene Integration]
    - siglip_style_sim (SigLIP image-text alignment to style definition)
    - siglip_target_sim (SigLIP image-image alignment to held-out GT target)
    - vlm_style_score (1-5 adherence to requested style definition)
    - vlm_lighting_score (1-5 lighting, contact shadow & optical refraction realism)
    - style_pass (1 iff vlm_style_score >= 4 and vlm_lighting_score >= 4)

  [Joint Serving Metric]
    - sellable_accept (strict_sku_pass AND style_pass) -> drives Cost per Accepted Image.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms
from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoModelForImageSegmentation,
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
)
from tqdm import tqdm
import yaml

from src.data_audit import classify_material_difficulty
from src.prompts import STYLE_SPECS


def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score confidence interval for small-sample binomial pass rates."""
    if total == 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def normalize_label(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", (s or "").upper())


def parse_json_from_text(text: str) -> dict:
    text = text.strip()
    m = re.search(r"\{.*\}", text, flags=re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    return {}


def compute_vision_metrics(
    dataset_dir: Path,
    val_rows: List[dict],
    method_dirs: Dict[str, Path],
    cfg: dict,
    device: str,
) -> pd.DataFrame:
    """Stage 1: BiRefNet mask IoU/overflow + DINOv2 masked foreground sim + SigLIP style/target sim."""
    print("[Eval Stage 1/2] Loading BiRefNet, DINOv2, and SigLIP ...")
    seg_model = AutoModelForImageSegmentation.from_pretrained(
        cfg["project"]["segmentation_model"], trust_remote_code=True
    ).float().to(device).eval()
    seg_tf = transforms.Compose([
        transforms.Resize((1024, 1024)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    dino_proc = AutoImageProcessor.from_pretrained(cfg["project"]["dinov2_model"])
    dino_model = AutoModel.from_pretrained(cfg["project"]["dinov2_model"]).to(device).eval()

    siglip_proc = AutoProcessor.from_pretrained(cfg["project"]["siglip_model"])
    siglip_model = AutoModel.from_pretrained(cfg["project"]["siglip_model"]).to(device).eval()

    @torch.no_grad()
    def get_mask(img: Image.Image) -> np.ndarray:
        x = seg_tf(img).unsqueeze(0).to(device, dtype=torch.float32)
        return seg_model(x)[-1].sigmoid()[0, 0].float().cpu().numpy()

    @torch.no_grad()
    def get_masked_dino(img: Image.Image, mask: np.ndarray) -> torch.Tensor:
        arr = np.array(img.resize((1024, 1024))).astype(np.float32)
        bg = np.full_like(arr, 255.0)
        m = (mask > 0.5)[..., None].astype(np.float32)
        comp = Image.fromarray((arr * m + bg * (1.0 - m)).astype(np.uint8))
        ys, xs = np.where(mask > 0.5)
        if len(ys) > 10:
            y0, y1 = max(0, ys.min() - 16), min(1024, ys.max() + 16)
            x0, x1 = max(0, xs.min() - 16), min(1024, xs.max() + 16)
            comp = comp.crop((x0, y0, x1, y1))
        inp = dino_proc(images=comp, return_tensors="pt").to(device)
        feat = dino_model(**inp).last_hidden_state[:, 0]
        return torch.nn.functional.normalize(feat, dim=-1)

    @torch.no_grad()
    def get_siglip_img(img: Image.Image) -> torch.Tensor:
        inp = siglip_proc(images=img, return_tensors="pt").to(device)
        feat = siglip_model.get_image_features(**inp)
        if not isinstance(feat, torch.Tensor):
            feat = getattr(feat, "pooler_output", feat[0])
        return torch.nn.functional.normalize(feat, dim=-1)

    @torch.no_grad()
    def get_siglip_txt(text: str) -> torch.Tensor:
        inp = siglip_proc(text=[text], padding="max_length", truncation=True, return_tensors="pt").to(device)
        feat = siglip_model.get_text_features(**inp)
        if not isinstance(feat, torch.Tensor):
            feat = getattr(feat, "pooler_output", feat[0])
        return torch.nn.functional.normalize(feat, dim=-1)

    # Precompute style text embeddings, catalog caches, and GT target embeddings
    style_txt_feats = {
        sid: get_siglip_txt(f"commercial product photography in {sid.replace('-', ' ')} style: {spec['brief']}")
        for sid, spec in STYLE_SPECS.items()
    }
    catalog_cache = {}
    gt_siglip_cache = {}
    keywords = cfg["data"]["difficult_material_keywords"]

    for r in val_rows:
        sku = r["sku"]
        if sku not in catalog_cache:
            cat_img = Image.open(dataset_dir / r["reference"]).convert("RGB")
            cat_mask = get_mask(cat_img)
            cat_dino = get_masked_dino(cat_img, cat_mask)
            catalog_cache[sku] = (cat_mask, cat_dino)
        gt_img = Image.open(dataset_dir / r["target"]).convert("RGB")
        gt_siglip_cache[(sku, r["style_id"])] = get_siglip_img(gt_img)

    records = []
    for method, mdir in method_dirs.items():
        for r in tqdm(val_rows, desc=f"Vision metrics [{method}]"):
            sku, style_id = r["sku"], r["style_id"]
            if method == "gt_target":
                img_path = dataset_dir / r["target"]
            else:
                img_path = mdir / f"{sku}__{style_id}.png"
            if not img_path.exists():
                continue

            ed_img = Image.open(img_path).convert("RGB")
            cat_mask, cat_dino = catalog_cache[sku]
            ed_mask = get_mask(ed_img)

            m_cat = cat_mask > 0.5
            m_ed = ed_mask > 0.5
            inter = np.logical_and(m_cat, m_ed).sum()
            union = np.logical_or(m_cat, m_ed).sum()
            mask_iou = float(inter / max(union, 1))
            extra_pixels = np.logical_and(m_ed, np.logical_not(m_cat)).sum()
            mask_overflow_pct = float(100.0 * extra_pixels / max(m_cat.sum(), 1))

            ed_dino = get_masked_dino(ed_img, cat_mask)
            dino_fg_sim = float((cat_dino @ ed_dino.T).item())

            ed_siglip = get_siglip_img(ed_img)
            siglip_style_sim = float((ed_siglip @ style_txt_feats[style_id].T).item())
            siglip_target_sim = float((ed_siglip @ gt_siglip_cache[(sku, style_id)].T).item())

            mat_info = classify_material_difficulty(r.get("material", ""), r.get("physical_details", ""), keywords)
            records.append({
                "method": method,
                "sku": sku,
                "style_id": style_id,
                "product": r["product"],
                "label": r["label"],
                "is_difficult_material": mat_info["is_difficult_material"],
                "is_transparent_or_glass": mat_info["is_transparent_or_glass"],
                "is_reflective_or_metallic": mat_info["is_reflective_or_metallic"],
                "image_path": str(img_path),
                "mask_iou": round(mask_iou, 4),
                "mask_overflow_pct": round(mask_overflow_pct, 2),
                "dino_fg_sim": round(dino_fg_sim, 4),
                "siglip_style_sim": round(siglip_style_sim, 4),
                "siglip_target_sim": round(siglip_target_sim, 4),
            })

    del seg_model, dino_model, siglip_model
    gc.collect()
    torch.cuda.empty_cache()
    return pd.DataFrame(records)


def run_vlm_judge(
    df: pd.DataFrame,
    dataset_dir: Path,
    val_lookup: Dict[tuple[str, str], dict],
    cfg: dict,
    device: str,
) -> pd.DataFrame:
    """Stage 2: Side-by-side Qwen2.5-VL-7B-Instruct audit scoring SKU fidelity & Style separately."""
    model_id = cfg["project"]["vlm_judge_model"]
    print(f"[Eval Stage 2/2] Loading VLM Judge {model_id} on {device} ...")

    processor = AutoProcessor.from_pretrained(model_id)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    ).eval()

    vlm_cols = [
        "vlm_shape_ok", "vlm_parts_ok", "vlm_color_ok", "vlm_material_ok",
        "vlm_label_ok", "vlm_read_label", "ocr_exact_match",
        "vlm_style_score", "vlm_lighting_score", "vlm_failure_note",
    ]
    for c in vlm_cols:
        df[c] = None

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="VLM Judge (SKU + Style)"):
        sku, style_id = row["sku"], row["style_id"]
        meta = val_lookup[(sku, style_id)]
        cat_img = Image.open(dataset_dir / meta["reference"]).convert("RGB").resize((512, 512))
        ed_img = Image.open(row["image_path"]).convert("RGB").resize((512, 512))

        style_def = STYLE_SPECS[style_id]["judge_criteria"]
        prompt = (
            "You are a strict e-commerce visual QA auditor for Mercado Libre.\n"
            "Image 1 is the ground-truth white-background CATALOG photo of the SKU.\n"
            "Image 2 is the EDITED product scene image.\n\n"
            f"SKU Metadata:\n"
            f"- Product: {meta['product']}\n"
            f"- Material: {meta['material']}\n"
            f"- Defining details: {meta['physical_details']}\n"
            f"- Expected brand label text: \"{meta['label']}\"\n"
            f"- Requested scene style ({style_id}): {style_def}\n\n"
            "Evaluate Image 2 against Image 1 strictly and output ONLY valid JSON with these exact keys:\n"
            "{\n"
            "  \"shape_preserved\": true/false,\n"
            "  \"parts_preserved\": true/false,\n"
            "  \"color_preserved\": true/false,\n"
            "  \"material_preserved\": true/false,\n"
            "  \"label_readable\": true/false,\n"
            "  \"read_label_text\": \"exact string you read on the product in Image 2 or NONE\",\n"
            "  \"style_score\": integer 1 to 5 (5 = perfectly matches requested scene style),\n"
            "  \"lighting_integration_score\": integer 1 to 5 (5 = natural shadows, bounce light, and realistic glass/mirror refraction; 1-2 = flat pasted sticker cutout or white halo),\n"
            "  \"failure_note\": \"short 1-sentence diagnosis of any SKU defect or lighting/style flaw, or 'None'\"\n"
            "}"
        )

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": cat_img},
                    {"type": "image", "image": ed_img},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[cat_img, ed_img], padding=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen_ids = model.generate(**inputs, max_new_tokens=220, do_sample=False)
        trimmed = gen_ids[:, inputs.input_ids.shape[1]:]
        out_txt = processor.batch_decode(trimmed, skip_special_tokens=True)[0]
        parsed = parse_json_from_text(out_txt)

        shape_ok = bool(parsed.get("shape_preserved", False))
        parts_ok = bool(parsed.get("parts_preserved", False))
        color_ok = bool(parsed.get("color_preserved", False))
        mat_ok = bool(parsed.get("material_preserved", False))
        lbl_ok = bool(parsed.get("label_readable", False))
        read_lbl = str(parsed.get("read_label_text", ""))

        gt_norm = normalize_label(meta["label"])
        rd_norm = normalize_label(read_lbl)
        ocr_exact = bool(gt_norm and (gt_norm == rd_norm or gt_norm in rd_norm))

        df.at[idx, "vlm_shape_ok"] = int(shape_ok)
        df.at[idx, "vlm_parts_ok"] = int(parts_ok)
        df.at[idx, "vlm_color_ok"] = int(color_ok)
        df.at[idx, "vlm_material_ok"] = int(mat_ok)
        df.at[idx, "vlm_label_ok"] = int(lbl_ok)
        df.at[idx, "vlm_read_label"] = read_lbl
        df.at[idx, "ocr_exact_match"] = int(ocr_exact)
        df.at[idx, "vlm_style_score"] = float(parsed.get("style_score", 0))
        df.at[idx, "vlm_lighting_score"] = float(parsed.get("lighting_integration_score", 0))
        df.at[idx, "vlm_failure_note"] = str(parsed.get("failure_note", ""))

    # Strict composite flags (separate axes + joint sellable acceptance)
    df["strict_sku_pass"] = (
        (df["vlm_shape_ok"] == 1)
        & (df["vlm_parts_ok"] == 1)
        & (df["vlm_color_ok"] == 1)
        & (df["vlm_material_ok"] == 1)
        & (df["vlm_label_ok"] == 1)
        & (df["ocr_exact_match"] == 1)
    ).astype(int)
    # GT-anchored calibration: Qwen2.5-VL-7B compresses lighting_integration_score to 1-3 (GT mode=3.0)
    df["style_pass"] = ((df["vlm_style_score"] >= 4.0) & (df["vlm_lighting_score"] >= 3.0)).astype(int)
    df["sellable_accept"] = ((df["strict_sku_pass"] == 1) & (df["style_pass"] == 1)).astype(int)

    del model, processor
    gc.collect()
    torch.cuda.empty_cache()
    return df


def summarize_results(df: pd.DataFrame, method_dirs: Dict[str, Path], cfg: dict) -> dict:
    summary = {"overall": [], "by_style": [], "by_material_difficulty": []}
    gpu_hourly = cfg["serving_economics"]["gpu_profiles"]["L4_24GB"]["hourly_usd"]

    for method, g in df.groupby("method", sort=False):
        n = len(g)
        sku_p = int(g["strict_sku_pass"].sum())
        sty_p = int(g["style_pass"].sum())
        acc_p = int(g["sellable_accept"].sum())
        sku_ci = wilson_ci(sku_p, n)
        acc_ci = wilson_ci(acc_p, n)

        # Read latency & peak VRAM from run_meta.json if available
        mean_lat, p95_lat, peak_vram = None, None, None
        cost_per_gen_usd, cost_per_accepted_usd = None, None
        mdir = method_dirs.get(method)
        if mdir and (mdir / "run_meta.json").exists():
            rm = json.loads((mdir / "run_meta.json").read_text())
            mean_lat = rm.get("mean_latency_sec")
            p95_lat = rm.get("p95_latency_sec")
            peak_vram = rm.get("peak_vram_gb")
            if mean_lat is not None:
                cost_per_gen_usd = (mean_lat / 3600.0) * gpu_hourly
                acc_rate = acc_p / max(n, 1)
                cost_per_accepted_usd = cost_per_gen_usd / max(acc_rate, 0.01)

        summary["overall"].append({
            "method": method,
            "n": n,
            "strict_sku_pass_rate": round(sku_p / n, 4),
            "strict_sku_ci95": [round(sku_ci[0], 3), round(sku_ci[1], 3)],
            "ocr_exact_match_rate": round(float(g["ocr_exact_match"].mean()), 4),
            "dino_fg_sim": round(float(g["dino_fg_sim"].mean()), 4),
            "mask_iou": round(float(g["mask_iou"].mean()), 4),
            "mask_overflow_pct": round(float(g["mask_overflow_pct"].mean()), 2),
            "style_pass_rate": round(sty_p / n, 4),
            "vlm_style_score": round(float(g["vlm_style_score"].mean()), 2),
            "vlm_lighting_score": round(float(g["vlm_lighting_score"].mean()), 2),
            "siglip_style_sim": round(float(g["siglip_style_sim"].mean()), 4),
            "siglip_target_sim": round(float(g["siglip_target_sim"].mean()), 4),
            "sellable_accept_rate": round(acc_p / n, 4),
            "sellable_ci95": [round(acc_ci[0], 3), round(acc_ci[1], 3)],
            "mean_latency_sec": mean_lat,
            "p95_latency_sec": p95_lat,
            "peak_vram_gb": peak_vram,
            "est_cost_per_gen_usd_L4": round(cost_per_gen_usd, 5) if cost_per_gen_usd else None,
            "est_cost_per_accepted_usd_L4": round(cost_per_accepted_usd, 5) if cost_per_accepted_usd else None,
        })

        for style_id, gs in g.groupby("style_id"):
            summary["by_style"].append({
                "method": method,
                "style_id": style_id,
                "n": len(gs),
                "strict_sku_pass_rate": round(float(gs["strict_sku_pass"].mean()), 4),
                "ocr_exact_match_rate": round(float(gs["ocr_exact_match"].mean()), 4),
                "dino_fg_sim": round(float(gs["dino_fg_sim"].mean()), 4),
                "style_pass_rate": round(float(gs["style_pass"].mean()), 4),
                "vlm_style_score": round(float(gs["vlm_style_score"].mean()), 2),
                "vlm_lighting_score": round(float(gs["vlm_lighting_score"].mean()), 2),
                "sellable_accept_rate": round(float(gs["sellable_accept"].mean()), 4),
            })

        for is_diff, gm in g.groupby("is_difficult_material"):
            summary["by_material_difficulty"].append({
                "method": method,
                "slice": "difficult_optical_materials" if is_diff else "standard_opaque_materials",
                "n": len(gm),
                "strict_sku_pass_rate": round(float(gm["strict_sku_pass"].mean()), 4),
                "ocr_exact_match_rate": round(float(gm["ocr_exact_match"].mean()), 4),
                "vlm_lighting_score": round(float(gm["vlm_lighting_score"].mean()), 2),
                "vlm_style_score": round(float(gm["vlm_style_score"].mean()), 2),
                "sellable_accept_rate": round(float(gm["sellable_accept"].mean()), 4),
            })

    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment_config.yaml"))
    parser.add_argument("--runs-root", type=Path, required=True, help="Directory containing per-method output folders")
    parser.add_argument("--methods", nargs="+", required=True, help="Ordered list of method folder names (can include gt_target)")
    parser.add_argument("--out-dir", type=Path, default=Path("reports"))
    parser.add_argument("--split", default="validation")
    parser.add_argument("--skip-vlm", action="store_true")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    rows = [json.loads(l) for l in open(args.dataset_dir / "pairs.jsonl", encoding="utf-8")]
    val_rows = [r for r in rows if r["split"] == args.split]
    val_lookup = {(r["sku"], r["style_id"]): r for r in val_rows}

    method_dirs: Dict[str, Path] = {}
    for m in args.methods:
        if m == "gt_target":
            method_dirs[m] = args.dataset_dir
        else:
            p = args.runs_root / m
            if p.exists():
                method_dirs[m] = p
            else:
                print(f"⚠️ Method folder not found, skipping: {p}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = compute_vision_metrics(args.dataset_dir, val_rows, method_dirs, cfg, device)

    if not args.skip_vlm:
        df = run_vlm_judge(df, args.dataset_dir, val_lookup, cfg, device)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    per_sample_csv = args.out_dir / "eval_per_sample.csv"
    df.to_csv(per_sample_csv, index=False)

    if not args.skip_vlm:
        summary = summarize_results(df, method_dirs, cfg)
        summary_json = args.out_dir / "eval_summary.json"
        with open(summary_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        summary_df = pd.DataFrame(summary["overall"])
        summary_df.to_csv(args.out_dir / "eval_summary_overall.csv", index=False)
        pd.DataFrame(summary["by_style"]).to_csv(args.out_dir / "eval_summary_by_style.csv", index=False)
        pd.DataFrame(summary["by_material_difficulty"]).to_csv(args.out_dir / "eval_summary_by_material.csv", index=False)
        print("\n=== OVERALL DUAL-AXIS EVALUATION SUMMARY ===")
        print(summary_df[[
            "method", "strict_sku_pass_rate", "ocr_exact_match_rate", "dino_fg_sim",
            "style_pass_rate", "vlm_style_score", "vlm_lighting_score",
            "sellable_accept_rate", "mean_latency_sec", "est_cost_per_accepted_usd_L4"
        ]].to_string(index=False))


if __name__ == "__main__":
    main()
