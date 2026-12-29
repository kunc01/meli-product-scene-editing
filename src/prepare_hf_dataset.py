"""Build local HuggingFace Datasets (Parquet with embedded Images) for FLUX.2 [klein] img2img LoRA training."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from datasets import Dataset, Features, Image as HFImage, Value, load_dataset

from src.prompts import build_raw_prompt, build_recaptioned_train_prompt


def build_paired_dataset(
    dataset_dir: Path,
    out_dir: Path,
    prompt_mode: str = "raw",
    metadata_dropout: float = 0.5,
    seed: int = 42,
    drift_csv: Path | None = None,
    min_dino_sim: float = 0.0,
) -> Path:
    assert prompt_mode in ("raw", "recaptioned"), f"Unsupported prompt_mode: {prompt_mode}"
    rows = [json.loads(line) for line in open(dataset_dir / "pairs.jsonl", encoding="utf-8")]
    train_rows = [r for r in rows if r["split"] == "train"]

    excluded_keys = set()
    if drift_csv is not None and drift_csv.exists() and min_dino_sim > 0.0:
        import pandas as pd
        df = pd.read_csv(drift_csv)
        bad = df[df["dino_masked_sim"] < min_dino_sim]
        excluded_keys = set(zip(bad["sku"], bad["style_id"]))
        print(f"[Filter] Excluding {len(excluded_keys)} train pairs with dino_masked_sim < {min_dino_sim}")

    rng = random.Random(seed)
    cond_paths, target_paths, captions, skus, style_ids = [], [], [], [], []
    meta_anchored_count = 0

    for r in train_rows:
        if (r["sku"], r["style_id"]) in excluded_keys:
            continue
        cond_paths.append(str((dataset_dir / r["reference"]).resolve()))
        target_paths.append(str((dataset_dir / r["target"]).resolve()))
        if prompt_mode == "raw":
            cap = build_raw_prompt(r)
        else:
            cap = build_recaptioned_train_prompt(r, rng=rng, metadata_dropout=metadata_dropout)
            if "Subject:" in cap:
                meta_anchored_count += 1
        captions.append(cap)
        skus.append(r["sku"])
        style_ids.append(r["style_id"])

    features = Features({
        "cond_image": HFImage(),
        "target_image": HFImage(),
        "caption": Value("string"),
        "sku": Value("string"),
        "style_id": Value("string"),
    })
    ds = Dataset.from_dict(
        {
            "cond_image": cond_paths,
            "target_image": target_paths,
            "caption": captions,
            "sku": skus,
            "style_id": style_ids,
        },
        features=features,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / "train-00000-of-00001.parquet"
    ds.to_parquet(str(parquet_path))

    # Immediate verification via load_dataset(str(out_dir)) — exact path used by diffusers script!
    reloaded = load_dataset(str(out_dir))
    print(f"✅ Built HF img2img dataset [{prompt_mode}] -> {out_dir}")
    print(f"   Rows: {len(reloaded['train'])} | Columns: {reloaded['train'].column_names}")
    if prompt_mode == "recaptioned":
        print(f"   Metadata-anchored rows: {meta_anchored_count}/{len(captions)} (dropout={metadata_dropout})")
    print(f"   Sample caption[0]: {reloaded['train'][0]['caption'][:160]}...")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, default=Path("/content/hf_datasets"))
    parser.add_argument("--mode", choices=["raw", "recaptioned", "both"], default="both")
    parser.add_argument("--metadata-dropout", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--drift-csv", type=Path, default=None)
    parser.add_argument("--min-dino-sim", type=float, default=0.0)
    args = parser.parse_args()

    if args.mode in ("raw", "both"):
        build_paired_dataset(
            args.dataset_dir, args.out_root / "flux2_edit_raw",
            prompt_mode="raw", seed=args.seed,
        )
    if args.mode in ("recaptioned", "both"):
        build_paired_dataset(
            args.dataset_dir, args.out_root / "flux2_edit_recaptioned",
            prompt_mode="recaptioned", metadata_dropout=args.metadata_dropout,
            seed=args.seed, drift_csv=args.drift_csv, min_dino_sim=args.min_dino_sim,
        )


if __name__ == "__main__":
    main()
