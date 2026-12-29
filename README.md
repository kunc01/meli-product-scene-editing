# Product Scene Editing with FLUX.2 [klein] Base 4B

**Mercado Libre · Media AI Technical Challenge (Technical Leader / Expert)**  
**Author:** Kun Chen (`sjtuchenkun@gmail.com`)  
**Shared Base Checkpoint:** `black-forest-labs/FLUX.2-klein-base-4B` (Apache 2.0)  
**4-Step Serving Checkpoint:** `black-forest-labs/FLUX.2-klein-4B`  
**Final Benchmark GPU:** `NVIDIA A100-SXM4-80GB` (with early `L4 24GB` latency reference)

> **Confidentiality Notice:** Raw challenge dataset images (`synthetic-product-scenes-candidate.zip`) and the original challenge prompt HTML are excluded from this public repository (`.gitignore`). This repository contains all reproducible code, frozen configs, SHA256 split manifest, trained LoRA weights (`31.9 MB` each), full training/inference logs, dual-axis evaluation CSV/JSONs, and curated visual result grids.

---

## 1. Executive Summary & Serving Recommendation

* **Decision:** **SHIP (Gated Two-Tier Pilot)**
  * **Tier 1 (Interactive Seller Studio):** **`FLUX.2-klein-4B` (4-step distilled) + Shared Recaptioned LoRA v2** — achieves **86.1% sellable accept**, **100.0% exact label OCR**, **1.71% mask overflow** (4.3× lower than unadapted 4-step's 7.30%), at **1.27s/img** on A100 (**$0.0009 / accepted image**).
  * **Tier 2 (Async Catalog Batching & Guardrail Retry):** **`FLUX.2-klein-base-4B` (20-step) + Shared Recaptioned LoRA v2** — matches Synthetic GT at **88.9% strict SKU fidelity**, **100.0% exact OCR**, **97.2% calibrated style pass**, **0.57% mask overflow**, at **10.45s/img** on A100 (**$0.0072 / accepted image**).
  * **Guardrail & Fallback:** Run automated `BiRefNet` mask-overflow (>5% reject) + exact OCR label check + VLM gate; retry once on alternate seed (or escalate to Tier 2); fall back cleanly to the standardized catalog photo if hard SKU fidelity fails.
* **Key Ablation Proof:** Post-training a **single 32 MB shared style-conditioned LoRA** (only **5 min 06 s** on 1×A100, <$0.20 compute) lifts 20-step strict SKU fidelity from **66.7% (Prompt-Only Base) → 77.8% (LoRA v1 Raw) → 88.9% (LoRA v2 Recaptioned)** (+22.2 pp total, +11.1 pp from metadata-anchored recaptioning with 50% attribute dropout!), and dramatically fixes `premium-studio` acceptance (**41.7% → 50.0% → 83.3%**).

---

## 2. Hypothesis & Data Audit

### Split Integrity, Leakage & Material Taxonomy (`manifests/split_manifest.json`)
* **Zero Leakage:** 288 training pairs (96 SKU families × 3 styles) and 36 held-out validation pairs (12 SKU families × 3 styles), all `1024×1024` PNG, 0 missing files, **0 overlap** across `family_id`, `sku`, `label`, and `product` category.
* **High Optical Complexity:** **69/96 (71.9%) train SKUs** and **9/12 (75.0%) validation SKUs** contain difficult optical materials (clear/ribbed glass, translucent polymer, mirror lenses, brushed/glossy metals) — directly exposing why **Simple Foreground Compositing** fails on refraction and lighting realism despite preserving raw pixels.
* **Caption Collapse:** All 324 rows in `pairs.jsonl` repeat only **3 identical boilerplate `instruction` templates** (108× each), leaving rich per-SKU metadata (`product`, `material`, `physical_details`, `label`) unused.

### Visual Target-Drift Audit Across All 288 Training Pairs (`reports/train_visual_drift_audit.csv`)
Running `BiRefNet` Mask IoU + masked `DINOv2-base` across all 288 training pairs yielded **Mean Mask IoU = 0.9901** and **Mean DINOv2 = 0.9809**, flagging only **6 outliers (2.1%)**. Manual inspection of all 6 outliers proved why **blind automated filtering would hurt performance**:
1. **Desirable Optical Physics (Keep!):** `SKU069` (glossy black lacquer tray reflecting window/vase, `DINO=0.678`) and `SKU055` (smoked acrylic refracting campaign colors, `DINO=0.830`) — blind DINO filtering would selectively delete the exact optical-realism supervision we need!
2. **Benign Plinth Shift & Saliency Bleed (Keep with Metric Caveat!):** `BWL25` (`IoU=0.531`) and `BLN09` (`IoU=0.708`) shifted downward onto campaign plinths while keeping the SKU 100% intact; `BOT02 bold` (`area_ratio=1.32`) had an adjacent pink geometric cylinder bleed into `BiRefNet`'s saliency mask — proving evaluation cannot rely on static Mask IoU alone.
3. **Borderline Content Addition (Policy Flag):** `BOT02` (`everyday-lifestyle`, `DINO=0.786`) filled an empty water bottle with water & bubbles — natural in lifestyle ads, but a borderline SKU modification to document under strict e-commerce QA policy.

---

## 3. Experimental Setup & Matched Controls

* **Why 1 Shared Style-Conditioned LoRA over 3 Per-Style LoRAs:** Pooling all 288 pairs gives 3× more SKU diversity per adapter (vs. 96 pairs/style) to learn shared SKU preservation and optical refraction, while keeping serving minimal (**1 × 31.9 MB** `rank=16` adapter in VRAM, zero dynamic LoRA hot-swap overhead).
* **Recaptioning Ablation (`src/prompts.py`):**
  * `lora_raw_r16`: Trained & evaluated on the exact 3 boilerplate `instruction` strings from `pairs.jsonl`.
  * `lora_recap_r16`: Trained with explicit style tags (`[STYLE_PREMIUM_STUDIO]`, `[STYLE_EVERYDAY_LIFESTYLE]`, `[STYLE_BOLD_CAMPAIGN]`) + rich style/fidelity directives + **50% Metadata Dropout** (50% of training rows append `product / material / physical_details / label`; 50% omit metadata). At inference time, **zero SKU metadata is passed** — guaranteeing 100% fairness and zero train/test prompt gap on the unseen 54 test requests.
* **Frozen Training Hyperparameters (`A100-SXM4-80GB`):** Official Diffusers `train_dreambooth_lora_flux2_klein_img2img.py` with `--cond_image_column`, `bf16`, `resolution=512`, `train_batch_size=4`, `rank=16`, `lr=1e-4` cosine (`warmup=25`), `max_train_steps=250` (~3.5 epochs), `seed=42`, runtime **5m 06s** per adapter.
* **Matched Validation Inference (`N=36`):** Deterministic per-pair seeds (`seed = 2026 + pair_idx`), matched `768×768` resolution, `20 steps / CFG 4.0` for all `FLUX.2-klein-base-4B` runs, and matched `4 steps / CFG 1.0` for `FLUX.2-klein-4B` without vs. with LoRA.
* **Environment Versions (Verified from `artifacts/logs/prompt_only_base_run_meta.json`):** `torch 2.14.1+cu130`, `diffusers 0.44.0.dev0`, `transformers 5.27.1`, `peft 0.22.0`, `accelerate 1.16.0`, `safetensors 0.8.0`.

---

## 4. Dual-Axis Quantitative Results (`N=36` Held-Out Validation Pairs)

> **VLM Judge Calibration Note:** Using Synthetic GT (`gt_target`) as a calibration anchor revealed scale compression in `Qwen2.5-VL-7B` (`lighting_integration_score` compressed to 1–3, GT mode = `3.0`, mean = `2.89`), and leniency toward subtle trapped-white cutouts in `simple_compositing`. We therefore anchor `Style Pass` at `vlm_style_score >= 4.0` and `vlm_lighting_score >= 3.0`, and evaluate alongside `BiRefNet` Mask Overflow, `DINOv2`, `SigLIP-GT`, and mandatory human visual inspection grids.

| Configuration | Strict SKU Pass | Exact OCR | Mask IoU | Mask Overflow | DINO FG | Calib. Style Pass | Style /5 | Light /5 | SigLIP-GT | **Sellable Accept [95% CI]** | Mean Lat. (A100) | Peak VRAM | **$/Accept (A100)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Synthetic GT (Nano Banana 3)* | *88.9%* | *100.0%* | *0.978* | *0.68%* | *0.972* | *88.9%* | *3.89* | *2.89* | *1.000* | *88.9% [75–96%]* | — | — | — |
| Simple Compositing (`BiRefNet` + 4B BG) | 86.1% | 100.0% | 0.954 | 3.34% | 0.992 | 91.7%* | 3.92 | 2.89* | 0.951 | 86.1%* [71–94%] | 5.28s | 16.3 GB | $0.0037 |
| Prompt-Only `FLUX.2 Base 4B` (20s) | 66.7% | 97.2% | 0.829 | 4.32% | 0.889 | 88.9% | 3.89 | 2.94 | 0.916 | 66.7% [50–80%] | 9.45s | 16.3 GB | $0.0087 |
| Shared `LoRA v1` Raw (20s) | 77.8% | 100.0% | 0.979 | 0.66% | 0.937 | 91.7% | 3.92 | 2.89 | 0.946 | 77.8% [62–88%] | 10.46s | 16.3 GB | $0.0082 |
| **Shared `LoRA v2` Recaptioned (20s)** | **88.9%** | **100.0%** | **0.980** | **0.57%** | **0.917** | **97.2%** | **3.97** | **2.97** | **0.951** | **88.9% [75–96%]** | **10.45s** | **16.3 GB** | **$0.0072** |
| 4-Step Distilled `FLUX.2-4B` No LoRA (4s) | 77.8% | 94.4% | 0.808 | 7.30% | 0.897 | 94.4% | 3.94 | 3.00 | 0.925 | 77.8% [62–88%] | 1.16s | 16.3 GB | $0.0009 |
| **4-Step Distilled + `LoRA v2` (4s)** | **86.1%** | **100.0%** | **0.922** | **1.71%** | **0.923** | **94.4%** | **3.94** | **2.94** | **0.947** | **86.1% [71–94%]** | **1.27s** | **16.3 GB** | **$0.0009** |

*\*Note: Visually, `Simple Compositing` fails severely on transparent/ribbed glass (`FLT33`) and floating shadow alignment (`SKU112`), exposing 7B VLM leniency on subtle optical cutouts.*

### Per-Style Sellable Acceptance Breakdown (`reports/eval_summary_by_style.csv`)
| Configuration | `premium-studio` (n=12) | `everyday-lifestyle` (n=12) | `bold-campaign` (n=12) | Difficult Optical (n=27) | Standard Opaque (n=9) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Prompt-Only Base (20s) | 41.7% | 75.0% | 83.3% | 70.4% | 55.6% |
| LoRA v1 Raw (20s) | 50.0% | 91.7% | 91.7% | 81.5% | 66.7% |
| **LoRA v2 Recaptioned (20s)** | **83.3%** | **91.7%** | **91.7%** | **88.9%** | **88.9%** |
| 4-Step Distilled No LoRA (4s) | 66.7% | 83.3% | 83.3% | 77.8% | 77.8% |
| **4-Step Distilled + LoRA v2 (4s)** | **75.0%** | **91.7%** | **91.7%** | **92.6%** | **66.7%** |

### Cross-GPU Serving Reference
* **L4 24GB (`1024px, 50 steps`):** `182.4s/img` (`18.7 GB` VRAM) — unviable for online serving.
* **L4 24GB (`768px, 20 steps`):** `39.8s/img` (`17.2 GB` VRAM) — async batch only (`Compositing = 20.4s/img`).
* **A100 80GB (`768px, 20 steps`):** `9.45s` (Base) / `10.45s` (+LoRA), `16.3 GB` VRAM.
* **A100 80GB (`768px, 4 steps`):** `1.16s` (Base) / **`1.27s` (+LoRA)**, `16.3 GB` VRAM (~5s est. on L4) — interactive-ready!

---

## 5. Visual Evidence & Failure Diagnostics

![Dual-Axis Summary & Reliability Slicing](reports/figures/chart_dual_axis_summary.png)

### Held-Out Validation SKUs Across All 3 Scene Styles
* **Clear Borosilicate Glass (`FLT33` — `BEROVA`):** `Simple Compositing` traps white studio pixels inside glass ribs; `Prompt-Only` bleeds neon green onto the mint silicone base; `4-Step No LoRA` warps the ring base into a solid puck — **`LoRA v2` (both 20-step and 4-step) preserves glass refraction, mint silicone, ring geometry, and crisp `BEROVA` text!**
![FLT33 All 3 Styles](reports/figures/grid_FLT33_all_3_styles.png)

* **Pearlescent Plum Hair Dryer (`HRD35` — `VOLTIRA`):** `Prompt-Only` shifts plum enamel to chrome/silver in lifestyle and neon magenta in bold campaign; **`LoRA v2` locks the exact plum finish and `VOLTIRA` label across all 3 styles!**
![HRD35 All 3 Styles](reports/figures/grid_HRD35_all_3_styles.png)

* **Diagnostic Failure Cases (`reports/figures/grid_failure_cases.png`):** Highlights floating sticker shadows on `SKU112` (Compositing), wordmark hallucination on `SKU114` (`MAVELUN` → `DANUSCLIN` in Prompt-Only and `WANGOR` in 4-Step No LoRA), and overly dark studio tinting on translucent yellow poncho in `LoRA v1 Raw`.
![Diagnostic Failure Cases](reports/figures/grid_failure_cases.png)

---

## 6. Unseen 54-SKU Test Protocol & Prioritized Next Experiments

1. **54-Request Unseen SKU Evaluation (18 Families × 3 Styles):** Run frozen `Prompt-Only Base`, `LoRA v2 (20s)`, and `4-Step Distilled ± LoRA v2` under identical seeds. Report paired McNemar's test & Wilson 95% CIs (at `N=54`, 95% CI half-width is ~±11–13 pp; require ≥+10 pp sellable lift and zero >2 pp regression on exact OCR or difficult optical materials). Pair automated `Qwen2.5-VL` + `PaddleOCR`/`CER < 0.05` with **blind human review** on glass/mirror refraction and small curved labels.
2. **Prioritized Next Experiments:**
   * **P0 — Native 1024px LoRA Training + Minimal `<4-word` Subject Anchor:** Eliminate 512→768 small-label softening on A100/H100, and inject a short SKU noun (auto-extracted from `catalog.png` via VLM if absent, strictly avoiding long descriptive attributes that cause color bleeding).
   * **P1 — Verifiable-Reward DPO / GRPO:** Optimize preference pairs scored by exact OCR + DINOv2 + human-calibrated VLM lighting judge.
   * **P2 — Native 4-Step Distilled LoRA Distillation:** Distill the 20-step LoRA directly into `FLUX.2-klein-4B` to close the remaining 2.8 pp gap (86.1% → 89%+) at 1.27s latency.

---

## 7. Reproducibility & Repository Layout

```text
meli-product-scene-editing/
├── configs/experiment_config.yaml      # Frozen model IDs, seeds, hyperparams & economics
├── manifests/split_manifest.json       # Leak-checked SHA256 split manifest (288 train / 36 val)
├── src/                                # Modular data audit, dataset prep, compositing, inference, eval & viz
├── scripts/                            # run_all_colab.sh, finalize_metrics_and_charts.py, build_presentation.py
├── colab_run.ipynb                     # Reproducible Colab notebook
├── artifacts/
│   ├── adapters/lora_raw_r16/          # 31.9 MB safetensors (Raw instructions)
│   ├── adapters/lora_recap_r16/        # 31.9 MB safetensors (Recaptioned + 50% metadata dropout)
│   └── logs/                           # Full training/inference/eval logs & *_run_meta.json
└── reports/                            # eval_per_sample.csv, eval_summary*.csv/json & figures/
```

To reproduce end-to-end on Colab Pro (`A100 80GB` or `L4 24GB`), upload `synthetic-product-scenes-candidate.zip` to Google Drive and execute `colab_run.ipynb` or `bash scripts/run_all_colab.sh /content/dataset /content/outputs`.

---

## 8. AI Tool Disclosure & Human Verification

Per the submission guidelines:
* **AI tools used:** **Antigravity AI coding assistant** for scaffolding modular Python scripts (`src/*.py`), Colab orchestration, visualization/slide HTML templates, and drafting documentation structure.
* **Human ownership, verification & adaptation:** All hypotheses, architectural trade-offs (shared adapter vs. per-style adapters, 50% metadata dropout to eliminate unseen-SKU prompt gap, mask-overflow production guardrail), live GPU debugging (`BiRefNet` FP32 fix, `transformers v5` SigLIP `pooler_output` fix, L4→A100 compute-budget trade-offs), manual visual audits of all 6 flagged training outliers (`SKU069`, `BWL25`, `BOT02`) and validation grids (`FLT33`, `GOG34`, `HRD35`), VLM judge GT-anchored calibration, and the final two-tier serving recommendation were directed, inspected, and verified by the author.
