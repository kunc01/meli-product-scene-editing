# Product Scene Editing with FLUX.2 [klein] Base 4B

**Mercado Libre · Media AI Technical Challenge (Technical Leader / Expert)**  
**Author:** Kun Chen  
**Base Reference Model:** `black-forest-labs/FLUX.2-klein-base-4B` (Apache 2.0)  
**Serving Comparison Checkpoint:** `black-forest-labs/FLUX.2-klein-4B` (4-step distilled)

> **Confidentiality Notice:** Raw challenge dataset PNGs (`synthetic-product-scenes-candidate.zip`) and the original challenge prompt HTML are intentionally excluded from this public repository (`.gitignore`). This repository contains the reproducible code, frozen configs, SHA256 split manifest, trained LoRA adapter weights, training/inference logs, quantitative metrics, and curated visual result grids.

---

## 1. Executive Summary & Hypothesis

* **Problem:** Transform clean white-background seller catalog photos into commercial product photography across three house styles (`premium-studio`, `everyday-lifestyle`, `bold-campaign`) while strictly preserving exact SKU identity (shape, defining parts, color variant, material, and readable wordmark label).
* **Core Hypothesis:**
  1. **Simple foreground compositing** (`BiRefNet` cutout + generated backdrop) preserves raw SKU pixels mechanically, but **fails severely on optical realism**—especially transparent/translucent glass, mirror, and metallic SKUs (which account for **>40% of the catalog**)—by pasting white studio background through glass ribs and breaking lighting/shadow integration.
  2. **Prompt-only `FLUX.2 [klein] Base 4B` editing** delivers strong lighting integration, but under generic short prompts suffers from inconsistent house-style adherence and subtle **SKU/wordmark drift** (altered characters, missing details, or geometry shift).
  3. **Post-training a single shared style-conditioned Edit LoRA** (with an ablation comparing raw boilerplate instructions vs. metadata-anchored recaptioning with 50% attribute dropout) can simultaneously improve style adherence and SKU preservation—while keeping serving footprint minimal (one adapter in VRAM).

*(Full quantitative metrics, serving recommendation, and latency/cost-per-accepted-image tables will be populated immediately after the Colab G4 run completes.)*

---

## 2. Repository Structure

```text
meli-product-scene-editing/
├── configs/experiment_config.yaml     # Frozen model IDs, seeds, LoRA hyperparams & economics
├── manifests/split_manifest.json      # Leak-checked SHA256 split manifest (288 train / 36 val)
├── src/
│   ├── prompts.py                     # Style specs, strong prompt-only & recaptioning (50% dropout)
│   ├── data_audit.py                  # Leakage, caption-collapse, material taxonomy & visual drift audit
│   ├── prepare_hf_dataset.py          # Converts audited pairs into HF Parquet img2img datasets
│   ├── compositing.py                 # Baseline 2: BiRefNet cutout + FLUX.2 backdrop + contact shadow
│   ├── infer_flux2_klein.py           # Unified runner: Prompt-Only, LoRA v1/v2, 4-Step Distilled ± LoRA
│   ├── evaluate.py                    # Separate Product Fidelity & Style Adherence + Wilson 95% CI
│   └── visualize.py                   # 3-style validation grids, failure diagnostics & Pareto charts
├── scripts/run_all_colab.sh           # End-to-end CLI script
├── colab_run.ipynb                    # 1-click Colab Pro (G4 96GB / A100) reproducible notebook
├── reports/                           # Audit JSON/CSV, dual-axis eval tables & figures
└── artifacts/                         # LoRA safetensors weights, training/inference logs & run_meta
```

---

## 3. Reproducibility & Quick Start

1. Place `synthetic-product-scenes-candidate.zip` in Google Drive at `MyDrive/meli_tech_challenge/` (or unzip locally to `/content/dataset`).
2. Open `colab_run.ipynb` on Colab Pro (G4 96GB or A100 80GB) or execute `bash scripts/run_all_colab.sh /content/dataset /content/outputs`.
3. All inference runs use deterministic per-pair seeds (`seed = 2026 + pair_idx`), identical `1024×1024` resolution, matched `50 steps / CFG 4.0` for `FLUX.2-klein-base-4B`, and matched `4 steps / CFG 1.0` for `FLUX.2-klein-4B`.

---

## 4. AI Tool Disclosure & Verification

Per the challenge instructions:
* **Tools used:** Antigravity AI coding assistant (for scaffolding modular Python scripts, evaluation harness boilerplate, visualization layout, and drafting documentation/presentation outlines).
* **Human ownership & verification:** All research hypotheses, data-audit criteria (e.g., 50% metadata-dropout recaptioning to prevent unseen-SKU prompt gap, mask-overflow artifact guardrails derived from prior e-commerce production experience, and difficult-material slicing), experiment parameters, visual inspection of generated validation outputs/failure cases, and final ship/iterate decisions were designed, executed on GPU, and manually audited by the author.
