#!/usr/bin/env bash
# End-to-End Orchestration Script for Colab Pro (G4 96GB / A100 80GB)
# Usage: bash scripts/run_all_colab.sh /content/dataset /content/outputs
set -euo pipefail

DATASET_DIR="${1:-/content/dataset}"
OUT_ROOT="${2:-/content/outputs}"
HF_DS_ROOT="/content/hf_datasets"
ADAPTERS_ROOT="${OUT_ROOT}/adapters"
RUNS_ROOT="${OUT_ROOT}/runs"
LOGS_ROOT="${OUT_ROOT}/logs"

mkdir -p "${HF_DS_ROOT}" "${ADAPTERS_ROOT}" "${RUNS_ROOT}" "${LOGS_ROOT}" reports/figures

echo "============================================================"
echo "[1/7] Data Audit (Metadata, Leakage & Visual Target Drift)"
echo "============================================================"
python -m src.data_audit \
  --dataset-dir "${DATASET_DIR}" \
  --run-visual-audit \
  --out-manifest manifests/split_manifest.json \
  --out-report reports/data_audit_summary.json \
  --out-visual-csv reports/train_visual_drift_audit.csv \
  2>&1 | tee "${LOGS_ROOT}/01_data_audit.log"

echo "============================================================"
echo "[2/7] Build Paired HF Datasets (Raw vs Recaptioned Ablation)"
echo "============================================================"
python -m src.prepare_hf_dataset \
  --dataset-dir "${DATASET_DIR}" \
  --out-root "${HF_DS_ROOT}" \
  --mode both \
  --metadata-dropout 0.5 \
  --seed 42 \
  --drift-csv reports/train_visual_drift_audit.csv \
  --min-dino-sim 0.80 \
  2>&1 | tee "${LOGS_ROOT}/02_prepare_datasets.log"

echo "============================================================"
echo "[3/7] Baseline 1 (Prompt-Only 4B Base) & Baseline 2 (Compositing)"
echo "============================================================"
python -m src.infer_flux2_klein \
  --dataset-dir "${DATASET_DIR}" \
  --run-name prompt_only_base \
  --out-dir "${RUNS_ROOT}/prompt_only_base" \
  --prompt-mode strong \
  2>&1 | tee "${LOGS_ROOT}/03a_prompt_only_base.log"

python -m src.compositing \
  --dataset-dir "${DATASET_DIR}" \
  --out-dir "${RUNS_ROOT}/simple_compositing" \
  2>&1 | tee "${LOGS_ROOT}/03b_simple_compositing.log"

echo "============================================================"
echo "[4/7] Download Official FLUX.2 [klein] Img2Img LoRA Trainer"
echo "============================================================"
TRAIN_SCRIPT="/content/train_dreambooth_lora_flux2_klein_img2img.py"
if [ ! -f "${TRAIN_SCRIPT}" ]; then
  curl -fsSL "https://raw.githubusercontent.com/huggingface/diffusers/main/examples/dreambooth/train_dreambooth_lora_flux2_klein_img2img.py" \
    -o "${TRAIN_SCRIPT}"
fi

echo "============================================================"
echo "[5/7] Train Shared LoRA-v1 (Raw Prompts) & LoRA-v2 (Recaptioned)"
echo "============================================================"
# Run 1: Shared LoRA trained with raw boilerplate instructions
accelerate launch --mixed_precision=bf16 "${TRAIN_SCRIPT}" \
  --pretrained_model_name_or_path="black-forest-labs/FLUX.2-klein-base-4B" \
  --dataset_name="${HF_DS_ROOT}/flux2_edit_raw" \
  --instance_prompt="Place this product in a commercial scene while preserving the exact product and its label." \
  --cond_image_column="cond_image" \
  --image_column="target_image" \
  --caption_column="caption" \
  --output_dir="${ADAPTERS_ROOT}/lora_raw_r16" \
  --mixed_precision="bf16" \
  --resolution=768 \
  --train_batch_size=1 \
  --gradient_accumulation_steps=4 \
  --learning_rate=1e-4 \
  --lr_scheduler="cosine" \
  --lr_warmup_steps=40 \
  --rank=16 \
  --max_train_steps=400 \
  --checkpointing_steps=200 \
  --use_8bit_adam \
  --gradient_checkpointing \
  --cache_latents \
  --seed=42 \
  2>&1 | tee "${LOGS_ROOT}/05a_train_lora_raw.log"

# Run 2 (Ablation): Shared LoRA trained with recaptioned metadata-anchored prompts (50% dropout)
accelerate launch --mixed_precision=bf16 "${TRAIN_SCRIPT}" \
  --pretrained_model_name_or_path="black-forest-labs/FLUX.2-klein-base-4B" \
  --dataset_name="${HF_DS_ROOT}/flux2_edit_recaptioned" \
  --instance_prompt="Place this product in a commercial scene while preserving the exact product and its label." \
  --cond_image_column="cond_image" \
  --image_column="target_image" \
  --caption_column="caption" \
  --output_dir="${ADAPTERS_ROOT}/lora_recap_r16" \
  --mixed_precision="bf16" \
  --resolution=768 \
  --train_batch_size=1 \
  --gradient_accumulation_steps=4 \
  --learning_rate=1e-4 \
  --lr_scheduler="cosine" \
  --lr_warmup_steps=40 \
  --rank=16 \
  --max_train_steps=400 \
  --checkpointing_steps=200 \
  --use_8bit_adam \
  --gradient_checkpointing \
  --cache_latents \
  --seed=42 \
  2>&1 | tee "${LOGS_ROOT}/05b_train_lora_recap.log"

echo "============================================================"
echo "[6/7] Reload Adapters & Run Matched Inference (Base 50s + Distilled 4s)"
echo "============================================================"
python -m src.infer_flux2_klein \
  --dataset-dir "${DATASET_DIR}" \
  --run-name lora_raw_base \
  --out-dir "${RUNS_ROOT}/lora_raw_base" \
  --lora-path "${ADAPTERS_ROOT}/lora_raw_r16" \
  --prompt-mode raw \
  2>&1 | tee "${LOGS_ROOT}/06a_infer_lora_raw.log"

python -m src.infer_flux2_klein \
  --dataset-dir "${DATASET_DIR}" \
  --run-name lora_recap_base \
  --out-dir "${RUNS_ROOT}/lora_recap_base" \
  --lora-path "${ADAPTERS_ROOT}/lora_recap_r16" \
  --prompt-mode recaptioned \
  2>&1 | tee "${LOGS_ROOT}/06b_infer_lora_recap.log"

# 4-step distilled serving comparison: matched 4-step settings WITHOUT vs WITH adapter
python -m src.infer_flux2_klein \
  --dataset-dir "${DATASET_DIR}" \
  --run-name distilled_4step_base \
  --out-dir "${RUNS_ROOT}/distilled_4step_base" \
  --use-distilled \
  --prompt-mode strong \
  2>&1 | tee "${LOGS_ROOT}/06c_infer_distilled_base.log"

python -m src.infer_flux2_klein \
  --dataset-dir "${DATASET_DIR}" \
  --run-name distilled_4step_lora \
  --out-dir "${RUNS_ROOT}/distilled_4step_lora" \
  --use-distilled \
  --lora-path "${ADAPTERS_ROOT}/lora_recap_r16" \
  --prompt-mode recaptioned \
  2>&1 | tee "${LOGS_ROOT}/06d_infer_distilled_lora.log"

echo "============================================================"
echo "[7/7] Dual-Axis Quantitative Evaluation & Publication Grids"
echo "============================================================"
METHODS=(gt_target simple_compositing prompt_only_base lora_raw_base lora_recap_base distilled_4step_base distilled_4step_lora)

python -m src.evaluate \
  --dataset-dir "${DATASET_DIR}" \
  --runs-root "${RUNS_ROOT}" \
  --methods "${METHODS[@]}" \
  --out-dir reports \
  2>&1 | tee "${LOGS_ROOT}/07_evaluate.log"

python -m src.visualize \
  --dataset-dir "${DATASET_DIR}" \
  --runs-root "${RUNS_ROOT}" \
  --methods "${METHODS[@]}" \
  --showcase-skus FLT33 GOG34 HRD35 \
  --out-dir reports/figures \
  2>&1 | tee "${LOGS_ROOT}/08_visualize.log"

echo "✅ ALL PIPELINES COMPLETE! Results in reports/ and ${OUT_ROOT}"
