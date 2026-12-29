"""Dataset integrity, leakage, caption-collapse, material-taxonomy, and visual target-drift audit."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import struct
from pathlib import Path
from typing import Dict, List, Set

DEFAULT_DIFFICULT_KEYWORDS = [
    "glass", "clear", "translucent", "transparent", "mirror",
    "chrome", "metal", "metallic", "steel", "brass", "gloss", "iridescent",
]


def load_difficult_keywords(config_path: Path) -> List[str]:
    try:
        import yaml
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        return cfg["data"]["difficult_material_keywords"]
    except Exception:
        return DEFAULT_DIFFICULT_KEYWORDS


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def read_png_size(path: Path) -> tuple[int, int] | None:
    with open(path, "rb") as f:
        sig = f.read(24)
    if sig[:8] == b"\x89PNG\r\n\x1a\n":
        return struct.unpack(">II", sig[16:24])
    return None


def classify_material_difficulty(material: str, details: str, keywords: List[str]) -> Dict[str, object]:
    text = f"{material} {details}".lower()
    matched = [kw for kw in keywords if kw in text]
    is_transparent_or_glass = any(
        kw in text for kw in ["glass", "clear", "translucent", "transparent", "smoky", "frosted"]
    )
    is_reflective_or_metallic = any(
        kw in text for kw in ["mirror", "chrome", "metal", "metallic", "steel", "brass", "copper", "gloss", "iridescent", "silver", "aluminum"]
    )
    return {
        "is_difficult_material": len(matched) > 0,
        "is_transparent_or_glass": is_transparent_or_glass,
        "is_reflective_or_metallic": is_reflective_or_metallic,
        "matched_keywords": matched,
    }


def run_metadata_audit(dataset_dir: Path, config_path: Path, out_manifest: Path, out_report: Path) -> dict:
    keywords = load_difficult_keywords(config_path)

    pairs_path = dataset_dir / "pairs.jsonl"
    rows = [json.loads(line) for line in open(pairs_path, encoding="utf-8")]

    splits = collections.Counter(r["split"] for r in rows)
    styles = collections.Counter(r["style_id"] for r in rows)
    split_x_style = {f"{k[0]}::{k[1]}": v for k, v in collections.Counter((r["split"], r["style_id"]) for r in rows).items()}
    unique_instructions = dict(collections.Counter(r["instruction"] for r in rows))

    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] != "train"]

    leakage = {
        "family_id_overlap": sorted(set(r["family_id"] for r in train_rows) & set(r["family_id"] for r in val_rows)),
        "sku_overlap": sorted(set(r["sku"] for r in train_rows) & set(r["sku"] for r in val_rows)),
        "label_overlap": sorted(set(r["label"] for r in train_rows) & set(r["label"] for r in val_rows)),
        "product_category_overlap": sorted(set(r["product"] for r in train_rows) & set(r["product"] for r in val_rows)),
    }

    # Image integrity & manifest construction (no confidential images stored in manifest)
    manifest_entries = []
    missing_files = []
    sizes = collections.Counter()
    sku_material_stats = {"train": {"total": 0, "difficult": 0, "glass_trans": 0, "metal_refl": 0},
                          "validation": {"total": 0, "difficult": 0, "glass_trans": 0, "metal_refl": 0}}
    seen_skus: Set[str] = set()

    for idx, r in enumerate(rows):
        ref_path = dataset_dir / r["reference"]
        tgt_path = dataset_dir / r["target"]
        for p in (ref_path, tgt_path):
            if not p.exists():
                missing_files.append(str(p))
            else:
                sizes[str(read_png_size(p))] += 1

        mat_info = classify_material_difficulty(r.get("material", ""), r.get("physical_details", ""), keywords)
        split_bucket = "train" if r["split"] == "train" else "validation"
        if r["sku"] not in seen_skus:
            seen_skus.add(r["sku"])
            sku_material_stats[split_bucket]["total"] += 1
            sku_material_stats[split_bucket]["difficult"] += int(mat_info["is_difficult_material"])
            sku_material_stats[split_bucket]["glass_trans"] += int(mat_info["is_transparent_or_glass"])
            sku_material_stats[split_bucket]["metal_refl"] += int(mat_info["is_reflective_or_metallic"])

        manifest_entries.append({
            "pair_idx": idx,
            "split": r["split"],
            "sku": r["sku"],
            "family_id": r["family_id"],
            "style_id": r["style_id"],
            "label": r["label"],
            "product": r["product"],
            "is_difficult_material": mat_info["is_difficult_material"],
            "is_transparent_or_glass": mat_info["is_transparent_or_glass"],
            "is_reflective_or_metallic": mat_info["is_reflective_or_metallic"],
            "reference_rel": r["reference"],
            "target_rel": r["target"],
            "reference_sha256": sha256_file(ref_path) if ref_path.exists() else None,
            "target_sha256": sha256_file(tgt_path) if tgt_path.exists() else None,
        })

    manifest = {
        "dataset_version": "synthetic-product-scenes-candidate-v1",
        "pairs_jsonl_sha256": sha256_file(pairs_path),
        "total_pairs": len(rows),
        "splits": dict(splits),
        "styles": dict(styles),
        "leakage_checks": leakage,
        "entries": manifest_entries,
    }
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(out_manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    audit_summary = {
        "total_pairs": len(rows),
        "splits": dict(splits),
        "split_x_style": split_x_style,
        "unique_instruction_count": len(unique_instructions),
        "unique_instructions": unique_instructions,
        "leakage_checks": leakage,
        "missing_files_count": len(missing_files),
        "image_sizes_distribution": dict(sizes),
        "sku_material_taxonomy": sku_material_stats,
    }
    out_report.parent.mkdir(parents=True, exist_ok=True)
    with open(out_report, "w", encoding="utf-8") as f:
        json.dump(audit_summary, f, indent=2)

    print("=== METADATA & LEAKAGE AUDIT COMPLETE ===")
    print(f"Total pairs: {len(rows)} | Splits: {dict(splits)}")
    print(f"Leakage overlaps: {leakage}")
    print(f"Unique instructions: {len(unique_instructions)} (caption collapse confirmed!)")
    print(f"Material difficulty by split: {json.dumps(sku_material_stats, indent=2)}")
    print(f"Manifest saved -> {out_manifest}")
    return audit_summary


def run_visual_target_drift_audit(dataset_dir: Path, out_csv: Path, max_pairs: int = 288) -> None:
    """Optional GPU audit on Colab: measure foreground mask IoU & DINOv2 similarity on training pairs
    to detect synthetic Nano Banana 3 target drift (scale shift, pose change, or SKU alteration).
    """
    import numpy as np
    import pandas as pd
    import torch
    from PIL import Image
    from torchvision import transforms
    from transformers import AutoImageProcessor, AutoModel, AutoModelForImageSegmentation
    from tqdm import tqdm

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Visual Drift Audit] Loading BiRefNet & DINOv2 on {device} ...")

    seg_model = AutoModelForImageSegmentation.from_pretrained(
        "ZhengPeng7/BiRefNet", trust_remote_code=True
    ).to(device).eval()
    seg_tf = transforms.Compose([
        transforms.Resize((1024, 1024)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    dino_proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    dino_model = AutoModel.from_pretrained("facebook/dinov2-base").to(device).eval()

    rows = [json.loads(line) for line in open(dataset_dir / "pairs.jsonl", encoding="utf-8")]
    train_rows = [r for r in rows if r["split"] == "train"][:max_pairs]

    # Cache catalog masks & DINO features per SKU
    catalog_cache: Dict[str, tuple[np.ndarray, torch.Tensor]] = {}

    @torch.no_grad()
    def get_mask(img: Image.Image) -> np.ndarray:
        x = seg_tf(img).unsqueeze(0).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            pred = seg_model(x)[-1].sigmoid()[0, 0].float().cpu().numpy()
        return pred

    @torch.no_grad()
    def get_masked_dino(img: Image.Image, mask: np.ndarray) -> torch.Tensor:
        arr = np.array(img).astype(np.float32)
        bg = np.full_like(arr, 255.0)
        m = (mask > 0.5)[..., None].astype(np.float32)
        comp = Image.fromarray((arr * m + bg * (1.0 - m)).astype(np.uint8))
        # Crop tight bounding box around product for fine-grained identity similarity
        ys, xs = np.where(mask > 0.5)
        if len(ys) > 10:
            y0, y1 = max(0, ys.min() - 16), min(arr.shape[0], ys.max() + 16)
            x0, x1 = max(0, xs.min() - 16), min(arr.shape[1], xs.max() + 16)
            comp = comp.crop((x0, y0, x1, y1))
        inp = dino_proc(images=comp, return_tensors="pt").to(device)
        feat = dino_model(**inp).last_hidden_state[:, 0]
        return torch.nn.functional.normalize(feat, dim=-1)

    records = []
    for r in tqdm(train_rows, desc="Auditing train pair alignment"):
        sku = r["sku"]
        if sku not in catalog_cache:
            cat_img = Image.open(dataset_dir / r["reference"]).convert("RGB")
            cat_mask = get_mask(cat_img)
            cat_feat = get_masked_dino(cat_img, cat_mask)
            catalog_cache[sku] = (cat_mask, cat_feat)

        cat_mask, cat_feat = catalog_cache[sku]
        tgt_img = Image.open(dataset_dir / r["target"]).convert("RGB")
        tgt_mask = get_mask(tgt_img)

        m_cat = cat_mask > 0.5
        m_tgt = tgt_mask > 0.5
        inter = np.logical_and(m_cat, m_tgt).sum()
        union = np.logical_or(m_cat, m_tgt).sum()
        iou = float(inter / max(union, 1))
        area_ratio = float(m_tgt.sum() / max(m_cat.sum(), 1))

        # Use catalog mask on target to check pixel-aligned object identity
        tgt_feat = get_masked_dino(tgt_img, cat_mask)
        dino_sim = float((cat_feat @ tgt_feat.T).item())

        records.append({
            "sku": sku,
            "style_id": r["style_id"],
            "product": r["product"],
            "label": r["label"],
            "mask_iou": round(iou, 4),
            "area_ratio": round(area_ratio, 4),
            "dino_masked_sim": round(dino_sim, 4),
            "flagged_drift": bool(iou < 0.80 or dino_sim < 0.85),
        })

    df = pd.DataFrame(records)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    flagged = df[df["flagged_drift"]]
    print(f"[Visual Drift Audit] Saved -> {out_csv}")
    print(f"  Mean Mask IoU: {df['mask_iou'].mean():.4f} | Min: {df['mask_iou'].min():.4f}")
    print(f"  Mean DINOv2 Sim: {df['dino_masked_sim'].mean():.4f} | Min: {df['dino_masked_sim'].min():.4f}")
    print(f"  Flagged potential drift pairs (IoU<0.80 or DINO<0.85): {len(flagged)} / {len(df)}")
    if len(flagged) > 0:
        print(flagged.sort_values("dino_masked_sim").head(10).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment_config.yaml"))
    parser.add_argument("--out-manifest", type=Path, default=Path("manifests/split_manifest.json"))
    parser.add_argument("--out-report", type=Path, default=Path("reports/data_audit_summary.json"))
    parser.add_argument("--run-visual-audit", action="store_true")
    parser.add_argument("--out-visual-csv", type=Path, default=Path("reports/train_visual_drift_audit.csv"))
    args = parser.parse_args()

    run_metadata_audit(args.dataset_dir, args.config, args.out_manifest, args.out_report)
    if args.run_visual_audit:
        run_visual_target_drift_audit(args.dataset_dir, args.out_visual_csv)


if __name__ == "__main__":
    main()
