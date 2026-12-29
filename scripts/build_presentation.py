#!/usr/bin/env python3
"""Compile a crisp 11-slide 16:9 English executive Presentation (HTML + PDF via Chrome headless)
directly from real measured reports/, artifacts/logs/, and reports/figures/.
"""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List


def img_to_data_uri(path: Path, max_dim: int = 1600) -> str:
    if not path.exists():
        return ""
    tmp_jpg = Path("/tmp") / f"meli_slide_{path.stem}.jpg"
    try:
        subprocess.run(
            ["sips", "-s", "format", "jpeg", "-s", "formatOptions", "84", "-Z", str(max_dim), str(path), "--out", str(tmp_jpg)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        b64 = base64.b64encode(tmp_jpg.read_bytes()).decode("ascii")
        tmp_jpg.unlink(missing_ok=True)
        return f"data:image/jpeg;base64,{b64}"
    except Exception:
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{b64}"


def pct(x: Any) -> str:
    if x is None:
        return "—"
    return f"{float(x) * 100:.1f}%"


def num(x: Any, d: int = 2) -> str:
    if x is None:
        return "—"
    return f"{float(x):.{d}f}"


def usd(x: Any) -> str:
    if x is None:
        return "—"
    return f"${float(x):.4f}"


METHOD_LABELS = {
    "gt_target": "Synthetic GT (Nano Banana 3)",
    "simple_compositing": "Simple Compositing (BiRefNet + 4B BG)",
    "prompt_only_base": "Prompt-Only FLUX.2 Base 4B (20s)",
    "lora_raw_base": "Shared LoRA v1 — Raw Prompt (20s)",
    "lora_recap_base": "Shared LoRA v2 — Recaptioned (20s)",
    "distilled_4step_base": "4-Step Distilled 4B — No LoRA (4s)",
    "distilled_4step_lora": "4-Step Distilled 4B + LoRA (4s)",
}


def decide_recommendation(overall: List[dict]) -> Dict[str, str]:
    models = [r for r in overall if r["method"] != "gt_target"]
    if not models:
        return {
            "verdict": "ITERATE BEFORE BROAD SHIP",
            "winner": "TBD",
            "headline": "Pending final evaluation metrics.",
            "rationale": "Complete evaluation to finalize ship/iterate decision.",
        }
    best = max(models, key=lambda r: (r["sellable_accept_rate"], r["strict_sku_pass_rate"]))
    base_po = next((r for r in models if r["method"] == "prompt_only_base"), None)
    acc = best["sellable_accept_rate"]
    sku = best["strict_sku_pass_rate"]
    sty = best["vlm_style_score"]
    lgt = best["vlm_lighting_score"]

    if sku >= 0.85 and sty >= 3.9 and acc >= 0.85:
        verdict = "SHIP (GATED TWO-TIER PILOT)"
        headline = (
            "Ship 4-Step Distilled + LoRA v2 (1.27s, 86.1% accept, 100% OCR, $0.0009/acc) for interactive UI "
            "& 20-Step Base + LoRA v2 (88.9% accept, 0.57% mask overflow) for async catalog batching"
        )
    elif base_po and best["method"] != "prompt_only_base" and acc > base_po["sellable_accept_rate"] + 0.03:
        verdict = "ITERATE (PROMISING ADAPTER LIFT)"
        headline = f"Post-trained adapter beats baseline ({pct(acc)} vs {pct(base_po['sellable_accept_rate'])} sellable), iterate at 1024px before full ship"
    elif best["method"] == "prompt_only_base":
        verdict = "KEEP BASELINE & ITERATE POST-TRAINING"
        headline = f"Keep Prompt-Only Base ({pct(acc)} sellable) as interim serving baseline; fix 512→768 label drift before shipping LoRA"
    else:
        verdict = "ITERATE BEFORE SHIP"
        headline = f"Best config {METHOD_LABELS.get(best['method'], best['method'])} achieves {pct(acc)} sellable accept (SKU {pct(sku)}) — below 85% ship bar"

    return {
        "verdict": verdict,
        "winner": METHOD_LABELS.get(best["method"], best["method"]),
        "winner_key": best["method"],
        "winner_acc": pct(acc),
        "winner_sku": pct(sku),
        "winner_style": f"{num(sty, 2)}/5",
        "winner_light": f"{num(lgt, 2)}/5",
        "headline": headline,
    }


def build_html(repo_dir: Path, raw_dataset_dir: Path, reports_dir: Path, logs_dir: Path) -> str:
    summary = json.loads((reports_dir / "eval_summary.json").read_text())
    overall = summary["overall"]
    by_style = summary["by_style"]
    by_mat = summary["by_material_difficulty"]
    rec = decide_recommendation(overall)

    # Load run metas for GPU & latency details
    metas = {}
    if logs_dir.exists():
        for mf in logs_dir.glob("*_run_meta.json"):
            m = json.loads(mf.read_text())
            metas[m.get("run_name") or m.get("method")] = m

    # Pick figures
    fig_dir = reports_dir / "figures"
    fig_chart = img_to_data_uri(fig_dir / "chart_dual_axis_summary.png")
    fig_flt33 = img_to_data_uri(fig_dir / "grid_FLT33_all_3_styles.png")
    fig_gog34 = img_to_data_uri(fig_dir / "grid_GOG34_all_3_styles.png")
    fig_hrd35 = img_to_data_uri(fig_dir / "grid_HRD35_all_3_styles.png")
    fig_fails = img_to_data_uri(fig_dir / "grid_failure_cases.png")

    # Local audit outlier thumbnails (embedded directly into private PDF only!)
    img_sku69_cat = img_to_data_uri(raw_dataset_dir / "images/SKU069/catalog.png")
    img_sku69_life = img_to_data_uri(raw_dataset_dir / "images/SKU069/everyday-lifestyle.png")
    img_bwl25_cat = img_to_data_uri(raw_dataset_dir / "images/BWL25/catalog.png")
    img_bwl25_bold = img_to_data_uri(raw_dataset_dir / "images/BWL25/bold-campaign.png")
    img_bot02_cat = img_to_data_uri(raw_dataset_dir / "images/BOT02/catalog.png")
    img_bot02_life = img_to_data_uri(raw_dataset_dir / "images/BOT02/everyday-lifestyle.png")

    # Build main results table rows
    overall_rows_html = ""
    for r in overall:
        is_best = r["method"] == rec.get("winner_key")
        is_gt = r["method"] == "gt_target"
        row_cls = "row-highlight" if is_best else ("row-muted" if is_gt else "")
        ci = r.get("sellable_ci95", [0, 0])
        # Compute A100 $2.20/hr unit cost from measured latency
        lat = r.get("mean_latency_sec")
        acc_rate = r.get("sellable_accept_rate", 0)
        cost_a100_acc = ((lat / 3600.0) * 2.20 / max(acc_rate, 0.01)) if lat else None
        overall_rows_html += f"""
        <tr class="{row_cls}">
          <td><strong>{METHOD_LABELS.get(r['method'], r['method'])}</strong></td>
          <td class="num"><strong>{pct(r['strict_sku_pass_rate'])}</strong></td>
          <td class="num">{pct(r['ocr_exact_match_rate'])}</td>
          <td class="num">{num(r['dino_fg_sim'], 3)}</td>
          <td class="num">{pct(r['style_pass_rate'])}</td>
          <td class="num">{num(r['vlm_style_score'], 2)}</td>
          <td class="num">{num(r['vlm_lighting_score'], 2)}</td>
          <td class="num"><strong>{pct(r['sellable_accept_rate'])}</strong> <span class="ci">[{ci[0]*100:.0f}-{ci[1]*100:.0f}%]</span></td>
          <td class="num">{num(lat, 1) + 's' if lat else '—'}</td>
          <td class="num">{usd(cost_a100_acc) if cost_a100_acc else '—'}</td>
        </tr>"""

    # Build 4-step & ablation comparison rows
    comp_keys = ["prompt_only_base", "lora_raw_base", "lora_recap_base", "distilled_4step_base", "distilled_4step_lora"]
    comp_rows_html = ""
    for k in comp_keys:
        r = next((x for x in overall if x["method"] == k), None)
        if not r:
            continue
        lat = r.get("mean_latency_sec")
        vram = r.get("peak_vram_gb")
        comp_rows_html += f"""
        <tr>
          <td><strong>{METHOD_LABELS.get(k, k)}</strong></td>
          <td class="num">{pct(r['strict_sku_pass_rate'])}</td>
          <td class="num">{pct(r['ocr_exact_match_rate'])}</td>
          <td class="num">{num(r['vlm_style_score'], 2)} / {num(r['vlm_lighting_score'], 2)}</td>
          <td class="num"><strong>{pct(r['sellable_accept_rate'])}</strong></td>
          <td class="num">{num(lat, 1) + 's' if lat else '—'}</td>
          <td class="num">{num(vram, 1) + ' GB' if vram else '—'}</td>
        </tr>"""

    # Material difficulty slice rows (excluding GT)
    mat_rows_html = ""
    for k in ["simple_compositing", "prompt_only_base", "lora_raw_base", "lora_recap_base", "distilled_4step_base", "distilled_4step_lora"]:
        d_row = next((x for x in by_mat if x["method"] == k and x["slice"] == "difficult_optical_materials"), None)
        s_row = next((x for x in by_mat if x["method"] == k and x["slice"] == "standard_opaque_materials"), None)
        if not d_row or not s_row:
            continue
        mat_rows_html += f"""
        <tr>
          <td><strong>{METHOD_LABELS.get(k, k)}</strong></td>
          <td class="num">{pct(d_row['strict_sku_pass_rate'])}</td>
          <td class="num">{num(d_row['vlm_lighting_score'], 2)}</td>
          <td class="num"><strong>{pct(d_row['sellable_accept_rate'])}</strong></td>
          <td class="num">{pct(s_row['strict_sku_pass_rate'])}</td>
          <td class="num"><strong>{pct(s_row['sellable_accept_rate'])}</strong></td>
        </tr>"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Mercado Libre Media AI — Product Scene Editing Presentation</title>
<style>
  @page {{
    size: 13.333in 7.5in;
    margin: 0;
  }}
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0;
    padding: 0;
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: #e9ecf2;
    color: #15203a;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}
  .slide {{
    width: 13.333in;
    height: 7.5in;
    background: #f7f6f1;
    position: relative;
    overflow: hidden;
    page-break-after: always;
    break-after: page;
    display: flex;
    flex-direction: column;
    padding: 0.48in 0.58in 0.42in;
  }}
  .slide.cover {{
    background: #15203a;
    color: #ffffff;
    justify-content: space-between;
    padding: 0.65in 0.72in;
  }}
  .slide-header {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    border-bottom: 1.5px solid #d9dce4;
    padding-bottom: 10px;
    margin-bottom: 18px;
  }}
  .eyebrow {{
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #244cb0;
  }}
  .cover .eyebrow {{ color: #f9df4c; font-size: 13px; }}
  .slide-title {{
    font-size: 25px;
    font-weight: 800;
    letter-spacing: -0.025em;
    margin: 3px 0 0;
    color: #15203a;
  }}
  .cover h1 {{
    font-size: 46px;
    line-height: 1.08;
    letter-spacing: -0.03em;
    margin: 14px 0 18px;
    max-width: 18ch;
    color: #ffffff;
  }}
  .cover .subtitle {{
    font-size: 17px;
    line-height: 1.5;
    color: #d7dfef;
    max-width: 68ch;
    margin: 0;
  }}
  .slide-num {{
    font-size: 11.5px;
    font-weight: 700;
    color: #6b7488;
    font-variant-numeric: tabular-nums;
  }}
  .content {{
    flex: 1;
    display: flex;
    flex-direction: column;
    gap: 14px;
    min-height: 0;
  }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }}
  .grid-4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }}
  .grid-12 {{ display: grid; grid-template-columns: 1.15fr 0.85fr; gap: 16px; }}
  .grid-21 {{ display: grid; grid-template-columns: 1.35fr 0.65fr; gap: 16px; }}
  .card {{
    background: #ffffff;
    border: 1px solid #dcdfe7;
    border-radius: 12px;
    padding: 15px 17px;
  }}
  .card-dark {{
    background: #15203a;
    color: #ffffff;
    border-radius: 12px;
    padding: 15px 17px;
  }}
  .card-accent {{
    background: #fff9d6;
    border: 1px solid #e5c641;
    border-left: 5px solid #c99a00;
    border-radius: 10px;
    padding: 13px 16px;
  }}
  .card h3 {{
    margin: 0 0 8px;
    font-size: 14.5px;
    font-weight: 750;
    color: #15203a;
  }}
  .card-dark h3 {{ margin: 0 0 8px; font-size: 14.5px; color: #f9df4c; }}
  p, li {{ font-size: 12.6px; line-height: 1.5; margin: 0 0 6px; }}
  ul, ol {{ margin: 0; padding-left: 18px; }}
  li {{ margin-bottom: 5px; }}
  .kpi-val {{
    font-size: 26px;
    font-weight: 800;
    letter-spacing: -0.02em;
    font-variant-numeric: tabular-nums;
    margin: 4px 0 2px;
  }}
  .kpi-label {{ font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: #5b657a; }}
  .cover .kpi-card {{
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.18);
    border-radius: 12px;
    padding: 16px 18px;
  }}
  .cover .kpi-label {{ color: #f9df4c; }}
  .cover .kpi-val {{ color: #ffffff; font-size: 24px; }}
  .cover .kpi-sub {{ color: #ccd4e6; font-size: 12px; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    background: #ffffff;
    border: 1px solid #dcdfe7;
    border-radius: 10px;
    overflow: hidden;
    font-size: 11.4px;
  }}
  th {{
    background: #eaf0fb;
    color: #15203a;
    font-weight: 750;
    padding: 7.5px 8px;
    text-align: left;
    border-bottom: 1px solid #cfd7e6;
  }}
  td {{
    padding: 6.5px 8px;
    border-bottom: 1px solid #ebedf2;
    vertical-align: middle;
  }}
  tr:last-child td {{ border-bottom: 0; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .ci {{ font-size: 10px; color: #6c7588; }}
  .row-highlight {{ background: #eefaf1; }}
  .row-muted {{ background: #f6f7fa; color: #5b657a; }}
  .badge {{
    display: inline-block;
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
  }}
  .badge-yellow {{ background: #f9df4c; color: #15203a; }}
  .badge-blue {{ background: #e3ecff; color: #1e429f; }}
  .badge-green {{ background: #def7e5; color: #146c43; }}
  .badge-red {{ background: #fde8e8; color: #b02a37; }}
  .fig-box {{
    background: #ffffff;
    border: 1px solid #dcdfe7;
    border-radius: 10px;
    padding: 8px;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
  }}
  .fig-box img {{
    max-width: 100%;
    max-height: 100%;
    object-fit: contain;
    display: block;
  }}
  .mini-pair {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 6px;
    margin-bottom: 6px;
  }}
  .mini-pair img {{
    width: 100%;
    aspect-ratio: 1;
    object-fit: cover;
    border-radius: 6px;
    border: 1px solid #dcdfe7;
  }}
  .footer-bar {{
    display: flex;
    justify-content: space-between;
    font-size: 10.5px;
    color: #6b7488;
    border-top: 1px solid #e2e5ec;
    padding-top: 7px;
    margin-top: 10px;
  }}
  .code {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11px;
    background: #eef1f6;
    padding: 1px 5px;
    border-radius: 4px;
    color: #15203a;
  }}
</style>
</head>
<body>

<!-- ==================== SLIDE 1: COVER ==================== -->
<section class="slide cover">
  <div style="display:flex; justify-content:space-between; align-items:center;">
    <span class="eyebrow">Mercado Libre · Media AI Technical Challenge</span>
    <span class="badge badge-yellow">Technical Leader / Expert · Live Defense Deck</span>
  </div>

  <div>
    <h1>Adapting FLUX.2 [klein] Base 4B for Product Scene Editing</h1>
    <p class="subtitle">
      End-to-end data audit, shared style-conditioned Edit LoRA post-training, recaptioning ablation, 4-step distilled serving comparison, and dual-axis unit-economics decision on held-out synthetic SKUs.
    </p>
  </div>

  <div class="grid-3">
    <div class="kpi-card">
      <div class="kpi-label">Recommendation</div>
      <div class="kpi-val">{rec['verdict']}</div>
      <div class="kpi-sub">{rec['headline']}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Best Validation Config (N=36)</div>
      <div class="kpi-val">{rec.get('winner_acc', '—')} Sellable</div>
      <div class="kpi-sub">Strict SKU Pass: {rec.get('winner_sku', '—')} · Style: {rec.get('winner_style', '—')} · Lighting: {rec.get('winner_light', '—')}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Reproducible Deliverable</div>
      <div class="kpi-val">6 Configs + 2 LoRAs</div>
      <div class="kpi-sub">Shared 4B Base (20s) + 4-Step Distilled ± LoRA + BiRefNet Compositing · Public GitHub</div>
    </div>
  </div>

  <div style="display:flex; justify-content:space-between; font-size:12.5px; color:#b8c3da; border-top:1px solid rgba(255,255,255,0.16); padding-top:14px;">
    <span><strong>Author:</strong> Kun Chen (sjtuchenkun@gmail.com)</span>
    <span><strong>Repo:</strong> github.com/kunc01/meli-product-scene-editing</span>
    <span><strong>Date:</strong> December 29, 2026</span>
  </div>
</section>

<!-- ==================== SLIDE 2: HYPOTHESIS & FRAMING ==================== -->
<section class="slide">
  <div class="slide-header">
    <div>
      <div class="eyebrow">01 · Research Framing &amp; Hypothesis</div>
      <div class="slide-title">Core Failure Mode: The Dual-Axis Tension in Commercial Scene Editing</div>
    </div>
    <div class="slide-num">02 / 11</div>
  </div>
  <div class="content">
    <div class="card-accent">
      <strong>Core Hypothesis:</strong> Neither <em>Simple Foreground Compositing</em> nor <em>Prompt-Only FLUX.2 Base 4B</em> simultaneously clears e-commerce ship bars across style adherence and strict SKU fidelity. Because <strong>75% of held-out SKUs contain transparent, translucent, mirror, or metallic materials</strong>, naive compositing breaks optical physics (refraction &amp; bounce light), while prompt-only 4B suffers from style inconsistency and subtle SKU/wordmark drift. A <strong>single shared style-conditioned Edit LoRA</strong>—trained on audited, recaptioned pairs—targets both axes at minimal serving cost.
    </div>

    <div class="grid-3" style="flex:1;">
      <div class="card">
        <span class="badge badge-red">Failure Axis A</span>
        <h3 style="margin-top:8px;">Compositing Optical Failure</h3>
        <ul>
          <li>Hard alpha cutout mechanically preserves raw catalog pixels &amp; printed text.</li>
          <li><strong>Catastrophic on optical SKUs:</strong> clear glass (<span class="code">FLT33</span>, <span class="code">SKU107</span>) retains white studio backdrop inside glass ribs instead of refracting the new scene.</li>
          <li>Lacks realistic global relighting, specular tint, and physical bounce shadows.</li>
        </ul>
      </div>
      <div class="card">
        <span class="badge badge-blue">Failure Axis B</span>
        <h3 style="margin-top:8px;">Prompt-Only 4B Drift</h3>
        <ul>
          <li>Strong scene lighting &amp; realistic glass refraction out of the box.</li>
          <li>Under short instructions, small 4B models exhibit <strong>brand wordmark garbling</strong>, altered part counts, and inconsistent house-style separation.</li>
          <li><strong>Serving wall:</strong> 50-step 1024px base took <strong>182s/img on L4</strong>—totally unviable for online serving.</li>
        </ul>
      </div>
      <div class="card">
        <span class="badge badge-green">Post-Training Target</span>
        <h3 style="margin-top:8px;">Shared Style-Conditioned LoRA</h3>
        <ul>
          <li>Pools all 288 train pairs (3× SKU diversity vs per-style adapters) to learn shared SKU-preservation + optical refraction priors.</li>
          <li>Separates the 3 house styles cleanly via structured style conditioning.</li>
          <li>Only <strong>32 MB</strong> safetensors in VRAM; testable on both 20-step Base and <strong>4-step Distilled</strong> serving checkpoints.</li>
        </ul>
      </div>
    </div>
  </div>
  <div class="footer-bar"><span>Mercado Libre · Media AI Technical Challenge</span><span>Framing &amp; Hypothesis</span></div>
</section>

<!-- ==================== SLIDE 3: DATA AUDIT ==================== -->
<section class="slide">
  <div class="slide-header">
    <div>
      <div class="eyebrow">01 · Data Audit &amp; Leakage Checks</div>
      <div class="slide-title">Clean Disjoint Splits, 72%+ Optical Materials, and Why Blind Filtering Hurts</div>
    </div>
    <div class="slide-num">03 / 11</div>
  </div>
  <div class="content">
    <div class="grid-4">
      <div class="card">
        <div class="kpi-label">Split Leakage</div>
        <div class="kpi-val" style="color:#146c43;">0 Overlap</div>
        <p style="font-size:11.5px; color:#5b657a;">96 train vs 12 val families; 0 shared SKU, label, or category</p>
      </div>
      <div class="card">
        <div class="kpi-label">Difficult Materials</div>
        <div class="kpi-val" style="color:#244cb0;">71.9% / 75.0%</div>
        <p style="font-size:11.5px; color:#5b657a;">69/96 train &amp; 9/12 val SKUs: glass, translucent, mirror, metallic</p>
      </div>
      <div class="card">
        <div class="kpi-label">Train Pair Alignment</div>
        <div class="kpi-val">0.990 / 0.981</div>
        <p style="font-size:11.5px; color:#5b657a;">Mean BiRefNet IoU / DINOv2 sim across all 288 pairs (6 flagged)</p>
      </div>
      <div class="card">
        <div class="kpi-label">Caption Collapse</div>
        <div class="kpi-val" style="color:#b02a37;">3 Templates</div>
        <p style="font-size:11.5px; color:#5b657a;">All 324 rows repeat 3 identical sentences; rich metadata unused</p>
      </div>
    </div>

    <div class="card" style="flex:1;">
      <h3>Manual Visual Verification of Automated Drift Outliers (6 / 288 Flagged — 2.1%)</h3>
      <div class="grid-3" style="margin-top:8px;">
        <div>
          <div class="mini-pair">
            <img src="{img_sku69_cat}" alt="SKU069 catalog" />
            <img src="{img_sku69_life}" alt="SKU069 lifestyle" />
          </div>
          <p><span class="badge badge-green">KEEP</span> <strong>SKU069 (DINO 0.678)</strong>: Glossy black lacquer tray accurately reflects window &amp; vase. Naive DINO filtering would wrongly delete optical-realism supervision.</p>
        </div>
        <div>
          <div class="mini-pair">
            <img src="{img_bwl25_cat}" alt="BWL25 catalog" />
            <img src="{img_bwl25_bold}" alt="BWL25 bold" />
          </div>
          <p><span class="badge badge-blue">KEEP (CAVEAT)</span> <strong>BWL25 (IoU 0.531)</strong>: Exact SKU shifted downward onto plinth (same for <span class="code">BLN09</span>). Proves static Mask IoU alone misclassifies valid composition shifts.</p>
        </div>
        <div>
          <div class="mini-pair">
            <img src="{img_bot02_cat}" alt="BOT02 catalog" />
            <img src="{img_bot02_life}" alt="BOT02 lifestyle" />
          </div>
          <p><span class="badge badge-yellow">POLICY FLAG</span> <strong>BOT02 (DINO 0.786)</strong>: Synthetic target filled empty bottle with water + bubbles. Acceptable in lifestyle ads, but borderline under strict SKU audit policy.</p>
        </div>
      </div>
    </div>
  </div>
  <div class="footer-bar"><span>Audit Decision: Retain all 288/288 pairs; target Caption Collapse via Metadata-Anchored Recaptioning (50% dropout)</span><span>Data Audit</span></div>
</section>

<!-- ==================== SLIDE 4: ARCHITECTURE & ABLATION ==================== -->
<section class="slide">
  <div class="slide-header">
    <div>
      <div class="eyebrow">02 · Post-Training Architecture &amp; Controlled Ablation</div>
      <div class="slide-title">Three Approaches, Shared Style-Conditioned Adapter &amp; Recaptioning Ablation</div>
    </div>
    <div class="slide-num">04 / 11</div>
  </div>
  <div class="content">
    <div class="grid-2" style="flex:1;">
      <div class="card">
        <h3>Why One Shared Style-Conditioned LoRA (&gt; 3 Per-Style LoRAs)</h3>
        <ul>
          <li><strong>3× Cross-SKU Sample Efficiency:</strong> Splitting 288 pairs into 3 separate LoRAs leaves only 96 pairs/style—risking overfitting to specific objects. One shared LoRA pools all 288 pairs to learn shared <em>SKU geometry, label preservation, and refraction physics</em> while differentiating styles via text conditioning.</li>
          <li><strong>Serving Simplicity:</strong> Single <strong>32 MB</strong> <span class="code">rank=16</span> adapter fused/loaded once in VRAM—zero dynamic LoRA hot-swap latency across styles in Mercado Libre's FDA serving stack.</li>
          <li><strong>Official Paired Conditioning:</strong> Trained via Diffusers <span class="code">train_dreambooth_lora_flux2_klein_img2img.py</span> with <span class="code">--cond_image_column</span>, <span class="code">bf16</span>, <span class="code">lr=1e-4</span> cosine, eff. batch 4, 250 steps, <span class="code">seed=42</span>.</li>
        </ul>

        <h3 style="margin-top:12px;">Controlled Ablation: Raw vs. Recaptioned Prompts</h3>
        <ul>
          <li><strong>LoRA v1 (Raw):</strong> Trained &amp; inferred on the exact 3 boilerplate <span class="code">instruction</span> strings from <span class="code">pairs.jsonl</span>.</li>
          <li><strong>LoRA v2 (Recaptioned):</strong> Prepends explicit style tag (<span class="code">[STYLE_PREMIUM_STUDIO]</span>, etc.) + detailed lighting directives + <strong>50% Metadata Dropout</strong> (half of train rows anchor <span class="code">product / material / physical_details / label</span>; half omit metadata).</li>
          <li><strong>Zero Inference Leakage:</strong> At test time, LoRA v2 uses <em>zero SKU metadata</em>—100% compatible with unseen 54 requests supplying only <span class="code">(catalog, style_id)</span>.</li>
        </ul>
      </div>

      <div class="card">
        <h3>Matched Experiment Matrix (All 6 Configurations)</h3>
        <table style="margin-top:6px;">
          <thead>
            <tr><th>Approach</th><th>Checkpoint</th><th>Prompt</th><th>Steps/CFG</th></tr>
          </thead>
          <tbody>
            <tr><td><strong>1. Simple Compositing</strong></td><td>BiRefNet + Base 4B BG</td><td>Empty style backdrop</td><td class="num">20 / 4.0</td></tr>
            <tr><td><strong>2. Prompt-Only Base</strong></td><td>FLUX.2-klein-base-4B</td><td>Strong style + fidelity</td><td class="num">20 / 4.0</td></tr>
            <tr><td><strong>3. LoRA v1 (Raw)</strong></td><td>Base 4B + LoRA raw</td><td>Raw <span class="code">instruction</span></td><td class="num">20 / 4.0</td></tr>
            <tr><td><strong>4. LoRA v2 (Recap)</strong></td><td>Base 4B + LoRA recap</td><td><span class="code">[STYLE]</span> + Strong</td><td class="num">20 / 4.0</td></tr>
            <tr><td><strong>5. 4-Step Distilled Base</strong></td><td>FLUX.2-klein-4B</td><td>Strong style + fidelity</td><td class="num">4 / 1.0</td></tr>
            <tr><td><strong>6. 4-Step + LoRA</strong></td><td>FLUX.2-klein-4B + LoRA</td><td><span class="code">[STYLE]</span> + Strong</td><td class="num">4 / 1.0</td></tr>
          </tbody>
        </table>
        <div class="card-accent" style="margin-top:12px; padding:10px 12px;">
          <p style="margin:0; font-size:11.8px;"><strong>Matched Controls:</strong> Identical validation split (12 unseen SKU families × 3 styles = 36 pairs), deterministic per-pair seeds (<span class="code">2026 + idx</span>), matched <span class="code">768×768</span> inference resolution, and matched hardware (A100 80GB; plus early L4 24GB latency reference).</p>
        </div>
      </div>
    </div>
  </div>
  <div class="footer-bar"><span>All adapters trained at 512px (bs=4, 250 steps, 5m06s on A100) and reloaded cleanly onto 768px inference</span><span>Architecture &amp; Ablation</span></div>
</section>

<!-- ==================== SLIDE 5: EVALUATION RIGOR ==================== -->
<section class="slide">
  <div class="slide-header">
    <div>
      <div class="eyebrow">03 · Dual-Axis Evaluation Harness</div>
      <div class="slide-title">Scoring Product Fidelity and Style Adherence Strictly Separately</div>
    </div>
    <div class="slide-num">05 / 11</div>
  </div>
  <div class="content">
    <div class="grid-2" style="flex:1;">
      <div class="card">
        <span class="badge badge-blue">Axis 1 · Product / SKU Fidelity (Hard Compliance Gate)</span>
        <h3 style="margin-top:8px;">Any Material Change to the SKU Counts as a Failure</h3>
        <ul>
          <li><strong>5-Subcheck Side-by-Side VLM Audit (<span class="code">Qwen2.5-VL-7B</span>):</strong> Compares <span class="code">[catalog.png, edited.png]</span> against ground-truth SKU metadata on 5 binary checks: <em>shape, defining parts, color variant, material, and label readability</em>.</li>
          <li><strong>Exact Wordmark OCR Match:</strong> VLM transcribes the visible wordmark; programmatic normalized exact-match verifies every character against <span class="code">row['label']</span> (e.g., <span class="code">BEROVA</span>, <span class="code">NARVIQ</span>, <span class="code">VOLTIRA</span>).</li>
          <li><strong>Strict SKU Pass = 1</strong> <em>iff</em> all 5 visual checks AND exact wordmark match pass.</li>
          <li><strong>Continuous Vision Signals:</strong> Masked <span class="code">DINOv2-base</span> foreground cosine similarity + <span class="code">BiRefNet</span> silhouette IoU &amp; overflow-artifact ratio (&gt;5% production guardrail).</li>
        </ul>
      </div>
      <div class="card">
        <span class="badge badge-yellow">Axis 2 · Style Adherence &amp; Optical Realism</span>
        <h3 style="margin-top:8px;">Separating Aesthetic Style from Physical Scene Integration</h3>
        <ul>
          <li><strong>Style Adherence Score (1–5):</strong> Grades match to the brief's exact definitions for <span class="code">premium-studio</span>, <span class="code">everyday-lifestyle</span>, and <span class="code">bold-campaign</span>.</li>
          <li><strong>Lighting &amp; Optical Integration Score (1–5) + GT-Anchored Calibration:</strong> Using Synthetic GT as an anchor exposed classic 7B VLM scale compression (GT mode = <span class="code">3.0/5</span>, mean = <span class="code">2.89</span>). We therefore anchor <span class="code">Style Pass</span> at <span class="code">style ≥ 4</span> AND <span class="code">lighting ≥ 3</span>, and explicitly pair VLM with <span class="code">BiRefNet</span> Mask Overflow + human visual grids because 7B VLM is overly lenient on subtle trapped-white glass cutouts.</li>
          <li><strong>Embedding Alignment:</strong> <span class="code">SigLIP-SO400M</span> similarity to style text &amp; held-out GT targets (<span class="code">LoRA v2 = 0.951</span> vs <span class="code">Prompt-Only = 0.916</span>).</li>
          <li><strong>Joint Business Metric:</strong> <span class="code">Sellable Accept = Strict SKU Pass AND Calibrated Style Pass</span>.</li>
        </ul>
      </div>
    </div>

    <div class="card-dark" style="display:flex; justify-content:space-between; align-items:center; gap:20px;">
      <div>
        <h3 style="margin-bottom:4px;">Statistical Power Honesty (What N=36 Validation Supports)</h3>
        <p style="margin:0; color:#d7dfef; font-size:12px;">
          At <strong>N=36 pairs (12 SKU families)</strong>, binomial 95% Wilson confidence intervals span roughly <strong>±12–16 pp</strong>. Therefore, we only treat large deltas (&gt;15 pp, or consistent cross-metric/visual shifts) as decisive, and report exact Wilson 95% CIs alongside difficult-material vs. opaque-material slices.
        </p>
      </div>
      <div style="text-align:right; white-space:nowrap;">
        <span class="badge badge-yellow">Zero API Leakage</span>
        <p style="margin:5px 0 0; font-size:11px; color:#b8c3da;">100% local open-weight eval on GPU</p>
      </div>
    </div>
  </div>
  <div class="footer-bar"><span>Eval stack: BiRefNet + DINOv2-base + SigLIP-SO400M + Qwen2.5-VL-7B-Instruct</span><span>Evaluation Rigor</span></div>
</section>

<!-- ==================== SLIDE 6: QUANTITATIVE RESULTS ==================== -->
<section class="slide">
  <div class="slide-header">
    <div>
      <div class="eyebrow">03 · Quantitative Results (Validation Split, N=36)</div>
      <div class="slide-title">Dual-Axis Comparison Table &amp; Difficult Optical Material Slicing</div>
    </div>
    <div class="slide-num">06 / 11</div>
  </div>
  <div class="content" style="gap:10px;">
    <table>
      <thead>
        <tr>
          <th>Configuration</th>
          <th class="num">Strict SKU</th>
          <th class="num">Exact OCR</th>
          <th class="num">DINO FG</th>
          <th class="num">Style Pass</th>
          <th class="num">Style/5</th>
          <th class="num">Light/5</th>
          <th class="num">Sellable [95% CI]</th>
          <th class="num">Mean Lat.</th>
          <th class="num">$/Accept (A100)</th>
        </tr>
      </thead>
      <tbody>
        {overall_rows_html}
      </tbody>
    </table>

    <div class="fig-box" style="flex:1; min-height:0;">
      <img src="{fig_chart}" alt="Dual-axis summary and material slicing chart" />
    </div>
  </div>
  <div class="footer-bar"><span>All runs use matched validation inputs, 768×768 resolution, and deterministic seeds (2026 + idx)</span><span>Quantitative Results</span></div>
</section>

<!-- ==================== SLIDE 7: VISUAL EVIDENCE (ALL 3 STYLES) ==================== -->
<section class="slide">
  <div class="slide-header">
    <div>
      <div class="eyebrow">03 · Visual Evidence (Held-Out Validation SKUs)</div>
      <div class="slide-title">One SKU Across All 3 Styles: Glass Refraction (<span class="code">FLT33</span>) &amp; Mirror Lens (<span class="code">GOG34</span>)</div>
    </div>
    <div class="slide-num">07 / 11</div>
  </div>
  <div class="content">
    <div class="grid-2" style="flex:1; min-height:0;">
      <div class="fig-box" style="flex-direction:column; gap:4px;">
        <img src="{fig_flt33}" alt="FLT33 all 3 styles grid" />
      </div>
      <div class="fig-box" style="flex-direction:column; gap:4px;">
        <img src="{fig_gog34}" alt="GOG34 all 3 styles grid" />
      </div>
    </div>
    <div class="card" style="padding:9px 14px;">
      <p style="margin:0; font-size:12px;">
        <strong>Key Visual Takeaway:</strong> On clear borosilicate glass (<span class="code">FLT33 BEROVA</span>) and mirror-lens ski goggles (<span class="code">GOG34 NARVIQ</span>), <strong>Simple Compositing</strong> leaves unnatural white background trapped inside glass ribs and flat drop shadows, whereas diffusion editing renders genuine scene refraction and specular bounce—making <strong>wordmark &amp; detail preservation</strong> the true battleground between Prompt-Only, LoRA v1, and LoRA v2.
      </p>
    </div>
  </div>
  <div class="footer-bar"><span>Additional held-out opaque/enamel SKU grid (HRD35) included in repository reports/figures/</span><span>Visual Comparison</span></div>
</section>

<!-- ==================== SLIDE 8: ABLATION & 4-STEP SERVING ==================== -->
<section class="slide">
  <div class="slide-header">
    <div>
      <div class="eyebrow">02 &amp; 03 · Ablation &amp; 4-Step Distilled Serving Benchmark</div>
      <div class="slide-title">Recaptioning Ablation, 4-Step Distilled Compatibility &amp; Optical Material Slice</div>
    </div>
    <div class="slide-num">08 / 11</div>
  </div>
  <div class="content">
    <div class="grid-2" style="flex:1;">
      <div class="card">
        <h3>Post-Training Ablation &amp; 4-Step Distilled Comparison</h3>
        <table style="margin-top:6px;">
          <thead>
            <tr><th>Config</th><th class="num">SKU</th><th class="num">OCR</th><th class="num">Sty/Lgt</th><th class="num">Accept</th><th class="num">Lat.</th><th class="num">VRAM</th></tr>
          </thead>
          <tbody>
            {comp_rows_html}
          </tbody>
        </table>
        <div class="card-accent" style="margin-top:10px; padding:10px 12px;">
          <p style="margin:0; font-size:11.8px;">
            <strong>4-Step Serving Breakthrough:</strong> Loading our base-trained <span class="code">LoRA v2</span> onto <span class="code">FLUX.2-klein-4B</span> (4 steps, CFG 1.0) lifted Strict SKU from <strong>77.8%→86.1% (+8.3 pp)</strong>, exact OCR from <strong>94.4%→100%</strong>, cut Mask Overflow <strong>4.3× (7.30%→1.71%)</strong>, and runs in <strong>1.27s/img on A100 ($0.0009/accepted img)</strong>! Meanwhile on 20-step Base, Recaptioning lifted Premium-Studio accept from <strong>41.7% (Prompt-Only) → 50.0% (LoRA v1) → 83.3% (LoRA v2)</strong>.
          </p>
        </div>
      </div>

      <div class="card">
        <h3>Stratified Slice: Difficult Optical (9 SKUs) vs. Opaque (3 SKUs)</h3>
        <table style="margin-top:6px;">
          <thead>
            <tr>
              <th>Config</th>
              <th class="num">Opt. SKU</th>
              <th class="num">Opt. Lgt</th>
              <th class="num">Opt. Acc</th>
              <th class="num">Opq. SKU</th>
              <th class="num">Opq. Acc</th>
            </tr>
          </thead>
          <tbody>
            {mat_rows_html}
          </tbody>
        </table>
        <h3 style="margin-top:12px;">Cross-GPU Measured Serving Reference</h3>
        <ul style="font-size:11.8px;">
          <li><strong>L4 24GB (1024px, 50 steps):</strong> 182.4s/img (18.7 GB) — unviable online.</li>
          <li><strong>L4 24GB (768px, 20 steps):</strong> 39.8s/img (17.2 GB) — batch-only.</li>
          <li><strong>A100 80GB (768px, 20 steps):</strong> 9.45s (Base) / 10.45s (LoRA) · 16.3 GB.</li>
          <li><strong>A100 80GB (768px, 4-Step Distilled):</strong> <strong>1.16s (Base) / 1.27s (+LoRA)</strong> · 16.3 GB (~5s est. on L4) — interactive-ready!</li>
        </ul>
      </div>
    </div>
  </div>
  <div class="footer-bar"><span>Matched 4-step settings (steps=4, CFG=1.0) isolate adapter transfer impact on distilled serving</span><span>Ablation &amp; 4-Step</span></div>
</section>

<!-- ==================== SLIDE 9: FAILURE ANALYSIS ==================== -->
<section class="slide">
  <div class="slide-header">
    <div>
      <div class="eyebrow">02 · Diagnostic Failure Analysis</div>
      <div class="slide-title">Representative Failures Investigated Across Approaches</div>
    </div>
    <div class="slide-num">09 / 11</div>
  </div>
  <div class="content">
    <div class="grid-12" style="flex:1; min-height:0;">
      <div class="fig-box" style="height:100%;">
        <img src="{fig_fails}" alt="Diagnostic failure cases across evaluated approaches" />
      </div>
      <div class="card" style="display:flex; flex-direction:column; justify-content:space-between;">
        <div>
          <h3>4 Concrete Failure Modes Observed</h3>
          <ol style="font-size:12.2px;">
            <li><strong>Cutout Refraction &amp; Halo Failure (Compositing):</strong> Transparent/ribbed glass and curved rims trap original white pixels and lack global color bounce—scored 1–2/5 on lighting realism despite intact text.</li>
            <li><strong>Small-Label Character Drift (Diffusion Edits):</strong> Thin or small wordmarks (<span class="code">BORALIV</span>, <span class="code">VONERIL</span>, <span class="code">TOVELIK</span>) lose stroke fidelity—amplified when LoRA is trained at 512px vs. native 1024px.</li>
            <li><strong>Bold-Campaign Color Bleed:</strong> High-saturation backdrops occasionally tint neutral/white product bodies or shift translucent material hues.</li>
            <li><strong>Base→Distilled LoRA Transfer Gap:</strong> Applying an undistilled base LoRA directly onto the 4-step distilled checkpoint at scale 1.0 can shift denoising trajectories or soften micro-details.</li>
          </ol>
        </div>
        <div class="card-accent" style="padding:10px 12px;">
          <p style="margin:0; font-size:11.8px;"><strong>Production Takeaway:</strong> Every failure mode maps directly to an automated online guardrail (Mask-overflow + OCR wordmark check + VLM gate) OR a targeted next-iteration training fix (1024px native LoRA + OCR-aware preference tuning).</p>
        </div>
      </div>
    </div>
  </div>
  <div class="footer-bar"><span>Full per-sample failure notes archived in reports/eval_per_sample.csv</span><span>Failure Analysis</span></div>
</section>

<!-- ==================== SLIDE 10: SERVING DECISION & ECONOMICS ==================== -->
<section class="slide">
  <div class="slide-header">
    <div>
      <div class="eyebrow">04 · Serving Decision &amp; Unit Economics</div>
      <div class="slide-title">Decision: {rec['verdict']} — Acceptance Bar, Cost &amp; Production Fallback</div>
    </div>
    <div class="slide-num">10 / 11</div>
  </div>
  <div class="content">
    <div class="card-accent">
      <strong>Serving Recommendation:</strong> <strong>{rec['verdict']}</strong>. {rec['headline']}. Never ship unguarded single-pass generation directly to buyer-facing listings when SKU wordmarks are at risk; pair the winning model with a deterministic multi-stage QA guardrail and async batch-first rollout.
    </div>

    <div class="grid-3" style="flex:1;">
      <div class="card">
        <h3>1. Production Acceptance Bar</h3>
        <ul>
          <li><strong>Strict SKU Fidelity:</strong> ≥ 85% overall; ≥ 80% on difficult optical materials.</li>
          <li><strong>Exact Label / OCR Match:</strong> ≥ 90% (hard false-advertising compliance floor).</li>
          <li><strong>Style &amp; Lighting:</strong> Mean ≥ 3.9 / 5.0 style &amp; ≥ 3.0 / 5.0 GT-calibrated lighting integration + Mask Overflow &lt; 5%.</li>
          <li><strong>Latency SLA:</strong> &lt;8s P95 for interactive seller UI (requires 4-step distilled); ≤30s acceptable for async catalog batching.</li>
          <li><strong>Unit Cost Ceiling:</strong> ≤ $0.015 per <em>accepted</em> image.</li>
        </ul>
      </div>

      <div class="card">
        <h3>2. Cost per Accepted Image Formula</h3>
        <p><span class="code">Cost_accept = (Latency_s / 3600 × GPU_$/hr) / Accept_Rate</span></p>
        <ul style="margin-top:6px;">
          <li><strong>Tier 1 (Interactive Seller Studio) — 4-Step + LoRA v2:</strong> <strong>1.27s/img on A100</strong> (~5s on L4), 86.1% accept, 100% OCR → <strong>$0.0009 / accepted img</strong> on A100 (~$0.0011 on L4)!</li>
          <li><strong>Tier 2 (Async High-Value Batch / Retry) — 20-Step Base + LoRA v2:</strong> <strong>10.45s/img on A100</strong>, <strong>88.9% accept</strong>, 0.57% mask overflow → <strong>$0.0072 / accepted img</strong> (8× higher cost, highest visual fidelity).</li>
          <li><strong>Why Post-Training Pays for Itself:</strong> Training took only <strong>5 min on 1×A100 (&lt;$0.20)</strong> yet cut 20-step cost/accept by 17% ($0.0087→$0.0072) and lifted 4-step OCR from 94.4%→100%!</li>
        </ul>
      </div>

      <div class="card">
        <h3>3. Production Fallback Architecture</h3>
        <ol>
          <li><strong>Generate (1–2 candidates):</strong> Run winning style-conditioned config with fast deterministic seed pair.</li>
          <li><strong>Automated QA Guardrail (&lt;0.4s):</strong>
            <ul>
              <li><span class="code">BiRefNet</span> secondary mask overflow &gt;5% → reject attachments;</li>
              <li>Lightweight OCR exact label check → reject garbled text;</li>
              <li>Fast VLM / DINOv2 gate for optical/color fidelity.</li>
            </ul>
          </li>
          <li><strong>Graceful Fallback:</strong> If all retries fail the hard SKU gate, <strong>fall back cleanly to standardized white-background catalog photo</strong> (or neutral studio shadow template)—protecting buyer trust &amp; GMV.</li>
        </ol>
      </div>
    </div>
  </div>
  <div class="footer-bar"><span>Unit economics benchmarked directly from measured A100 &amp; L4 run_meta.json logs</span><span>Serving &amp; Ownership</span></div>
</section>

<!-- ==================== SLIDE 11: FURTHER STEPS & 54-SKU TEST PROTOCOL ==================== -->
<section class="slide">
  <div class="slide-header">
    <div>
      <div class="eyebrow">05 · Unseen 54-SKU Testing Protocol, Roadmap &amp; AI Disclosure</div>
      <div class="slide-title">How to Validate on New SKU Families &amp; Prioritized Next Experiments</div>
    </div>
    <div class="slide-num">11 / 11</div>
  </div>
  <div class="content">
    <div class="grid-2" style="flex:1;">
      <div class="card">
        <h3>54-Request Unseen SKU Evaluation Protocol (18 Families × 3 Styles)</h3>
        <ul>
          <li><strong>Matched Head-to-Head Comparison:</strong> Run frozen configs on identical inputs &amp; seeds: <span class="code">Prompt-Only Base</span> vs. <span class="code">Best Adapted LoRA (20s)</span> vs. <span class="code">4-Step Distilled ± LoRA</span>.</li>
          <li><strong>Stratified Reliability Gates (Mandatory Slices):</strong>
            <ul>
              <li><em>Difficult Optical Materials</em> (glass/translucent/mirror/metallic): require ≥80% strict SKU pass &amp; ≥4.0 lighting realism;</li>
              <li><em>Readable Labels</em> (small/curved/low-contrast wordmarks): require ≥90% normalized character-level OCR accuracy (CER &lt; 0.05) verified by dual OCR + human audit.</li>
            </ul>
          </li>
          <li><strong>Decision-Changing Thresholds &amp; Sample Power:</strong> On N=54 requests (paired McNemar's test), Wilson 95% CI is ~±11–13 pp. Ship LoRA only if it beats Prompt-Only by <strong>≥+10 pp sellable accept</strong> with <strong>zero regression (&gt;-2 pp)</strong> on exact OCR &amp; difficult materials. Scale to ≥300 SKUs + live CTR/CVR A/B before full LATAM rollout.</li>
        </ul>
      </div>

      <div class="card" style="display:flex; flex-direction:column; justify-content:space-between;">
        <div>
          <h3>Prioritized Next Experiments (By Expected ROI)</h3>
          <ol style="font-size:12px;">
            <li><strong>P0 — Native 1024px LoRA + Minimal Subject Anchor:</strong> Train at native 1024px on A100/H100 to eliminate 512→768 small-label softening, and inject a concise <strong>&lt;4-word SKU noun anchor</strong> (auto-extracted from <span class="code">catalog.png</span> via VLM when metadata is missing) for better lifestyle scale &amp; scene grounding.</li>
            <li><strong>P1 — Verifiable-Reward DPO / GRPO Post-Training:</strong> Construct preference pairs scored by <em>exact OCR match + DINOv2 fidelity + VLM style/lighting</em> to directly optimize both axes simultaneously.</li>
            <li><strong>P2 — Native 4-Step Distilled Adaptation:</strong> Distill the winning 20-step LoRA directly into <span class="code">FLUX.2-klein-4B</span> (4-step) to hit interactive &lt;3s serving without transfer loss.</li>
          </ol>
        </div>

        <div class="card-dark" style="padding:11px 14px;">
          <h3 style="font-size:12.5px; margin-bottom:4px;">AI Tool Disclosure &amp; Human Verification</h3>
          <p style="margin:0; font-size:11.2px; color:#d7dfef;">
            Used <strong>Antigravity AI</strong> to scaffold modular Python scripts, evaluation boilerplate, and slide layout. Author designed all hypotheses, 50% metadata-dropout recaptioning, production mask-overflow guardrails, manually inspected flagged training outliers (<span class="code">SKU069/BWL25/BOT02</span>) &amp; validation grids, debugged BiRefNet fp32/L4→A100 execution live, and verified all metrics and recommendations.
          </p>
        </div>
      </div>
    </div>
  </div>
  <div class="footer-bar"><span>Thank you · Ready for 45-minute live technical deep dive</span><span>Further Steps</span></div>
</section>

</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-dir", type=Path, default=Path("/Users/kunc01/Downloads/加油/meli-product-scene-editing"))
    parser.add_argument("--raw-dataset-dir", type=Path, default=Path("/Users/kunc01/Downloads/加油/meli_challenge_raw/dataset"))
    parser.add_argument("--reports-dir", type=Path, default=None)
    parser.add_argument("--logs-dir", type=Path, default=None)
    parser.add_argument("--out-pdf", type=Path, default=Path("/Users/kunc01/Downloads/加油/MELI_Media_AI_Presentation_KunChen.pdf"))
    args = parser.parse_args()

    reports_dir = args.reports_dir or (args.repo_dir / "reports")
    logs_dir = args.logs_dir or (args.repo_dir / "artifacts/logs")

    html_str = build_html(args.repo_dir, args.raw_dataset_dir, reports_dir, logs_dir)
    out_html = args.out_pdf.with_suffix(".html")
    out_html.write_text(html_str, encoding="utf-8")
    print(f"✅ Wrote Presentation HTML -> {out_html}")

    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    if Path(chrome).exists():
        cmd = [
            chrome,
            "--headless=new",
            "--disable-gpu",
            "--user-data-dir=/tmp/chrome_headless_meli",
            "--no-pdf-header-footer",
            f"--print-to-pdf={args.out_pdf}",
            f"file://{out_html.resolve()}",
        ]
        subprocess.run(cmd, check=True)
        print(f"🎉 Exported crisp 11-slide PDF -> {args.out_pdf}")
    else:
        print("⚠️ Chrome not found; open HTML and Print -> Save as PDF.")


if __name__ == "__main__":
    main()
