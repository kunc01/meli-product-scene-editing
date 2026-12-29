#!/usr/bin/env python3
"""Apply GT-anchored VLM lighting calibration (mode=3.0 on Synthetic GT) to eval_per_sample.csv,
regenerate eval_summary.json + CSVs, and render a crisp dual-axis summary PNG via headless Chrome.
"""

from __future__ import annotations

import csv
import json
import math
import subprocess
from pathlib import Path

ROOT = Path("/Users/kunc01/Downloads/加油/meli-product-scene-editing")
REPORTS = ROOT / "reports"
LOGS = ROOT / "artifacts/logs"

METHODS = [
    "gt_target",
    "simple_compositing",
    "prompt_only_base",
    "lora_raw_base",
    "lora_recap_base",
    "distilled_4step_base",
    "distilled_4step_lora",
]

SHORT_LABELS = {
    "simple_compositing": ["Simple", "Compositing"],
    "prompt_only_base": ["Prompt-Only", "4B Base (20s)"],
    "lora_raw_base": ["LoRA v1 Raw", "4B Base (20s)"],
    "lora_recap_base": ["LoRA v2 Recap", "4B Base (20s)"],
    "distilled_4step_base": ["4-Step Dist.", "No LoRA (4s)"],
    "distilled_4step_lora": ["4-Step Dist.", "+ LoRA (4s)"],
}


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / d
    return (max(0.0, c - h), min(1.0, c + h))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    per_sample_path = REPORTS / "eval_per_sample.csv"
    raw_rows = list(csv.DictReader(open(per_sample_path, encoding="utf-8")))

    # Recompute calibrated style_pass & sellable_accept (GT-anchored: style>=4, lighting>=3)
    for r in raw_rows:
        sku_p = int(float(r["strict_sku_pass"]))
        sty = float(r["vlm_style_score"])
        lgt = float(r["vlm_lighting_score"])
        sty_p = int(sty >= 4.0 and lgt >= 3.0)
        acc_p = int(sku_p == 1 and sty_p == 1)
        r["style_pass"] = str(sty_p)
        r["sellable_accept"] = str(acc_p)

    write_csv(per_sample_path, raw_rows)

    summary = {
        "calibration_note": (
            "Qwen2.5-VL-7B compressed lighting_integration_score to a 1-3 effective scale "
            "(Synthetic GT mean=2.89, mode=3.0). Style pass is therefore GT-anchored at "
            "vlm_style_score >= 4.0 and vlm_lighting_score >= 3.0."
        ),
        "overall": [],
        "by_style": [],
        "by_material_difficulty": [],
    }

    a100_hourly = 2.20
    l4_hourly = 0.70

    for m in METHODS:
        g = [r for r in raw_rows if r["method"] == m]
        if not g:
            continue
        n = len(g)
        sku_k = sum(int(r["strict_sku_pass"]) for r in g)
        sty_k = sum(int(r["style_pass"]) for r in g)
        acc_k = sum(int(r["sellable_accept"]) for r in g)
        sku_ci = wilson_ci(sku_k, n)
        acc_ci = wilson_ci(acc_k, n)

        mean_lat = p95_lat = peak_vram = None
        cost_gen_a100 = cost_acc_a100 = est_cost_acc_l4 = None
        mf = LOGS / f"{m}_run_meta.json"
        if mf.exists():
            rm = json.loads(mf.read_text())
            mean_lat = rm.get("mean_latency_sec")
            p95_lat = rm.get("p95_latency_sec")
            peak_vram = rm.get("peak_vram_gb")
            if mean_lat is not None:
                cost_gen_a100 = (mean_lat / 3600.0) * a100_hourly
                acc_rate = acc_k / max(n, 1)
                cost_acc_a100 = cost_gen_a100 / max(acc_rate, 0.01)
                # Measured L4/A100 ratio on 768px 20-step Base = 39.8s / 9.45s = 4.21x (compositing 20.4s / 5.28s = 3.86x)
                l4_factor = 3.86 if m == "simple_compositing" else 4.0
                est_l4_lat = mean_lat * l4_factor
                est_cost_acc_l4 = ((est_l4_lat / 3600.0) * l4_hourly) / max(acc_rate, 0.01)

        summary["overall"].append({
            "method": m,
            "n": n,
            "strict_sku_pass_rate": round(sku_k / n, 4),
            "strict_sku_ci95": [round(sku_ci[0], 3), round(sku_ci[1], 3)],
            "ocr_exact_match_rate": round(sum(int(float(r["ocr_exact_match"])) for r in g) / n, 4),
            "dino_fg_sim": round(sum(float(r["dino_fg_sim"]) for r in g) / n, 4),
            "mask_iou": round(sum(float(r["mask_iou"]) for r in g) / n, 4),
            "mask_overflow_pct": round(sum(float(r["mask_overflow_pct"]) for r in g) / n, 2),
            "style_pass_rate": round(sty_k / n, 4),
            "vlm_style_score": round(sum(float(r["vlm_style_score"]) for r in g) / n, 2),
            "vlm_lighting_score": round(sum(float(r["vlm_lighting_score"]) for r in g) / n, 2),
            "siglip_style_sim": round(sum(float(r["siglip_style_sim"]) for r in g) / n, 4),
            "siglip_target_sim": round(sum(float(r["siglip_target_sim"]) for r in g) / n, 4),
            "sellable_accept_rate": round(acc_k / n, 4),
            "sellable_ci95": [round(acc_ci[0], 3), round(acc_ci[1], 3)],
            "mean_latency_sec": mean_lat,
            "p95_latency_sec": p95_lat,
            "peak_vram_gb": peak_vram,
            "cost_per_gen_usd_A100": round(cost_gen_a100, 5) if cost_gen_a100 else None,
            "cost_per_accepted_usd_A100": round(cost_acc_a100, 5) if cost_acc_a100 else None,
            "est_cost_per_accepted_usd_L4": round(est_cost_acc_l4, 5) if est_cost_acc_l4 else None,
        })

        for st in ["premium-studio", "everyday-lifestyle", "bold-campaign"]:
            gs = [r for r in g if r["style_id"] == st]
            ns = len(gs)
            summary["by_style"].append({
                "method": m,
                "style_id": st,
                "n": ns,
                "strict_sku_pass_rate": round(sum(int(r["strict_sku_pass"]) for r in gs) / ns, 4),
                "ocr_exact_match_rate": round(sum(int(float(r["ocr_exact_match"])) for r in gs) / ns, 4),
                "dino_fg_sim": round(sum(float(r["dino_fg_sim"]) for r in gs) / ns, 4),
                "style_pass_rate": round(sum(int(r["style_pass"]) for r in gs) / ns, 4),
                "vlm_style_score": round(sum(float(r["vlm_style_score"]) for r in gs) / ns, 2),
                "vlm_lighting_score": round(sum(float(r["vlm_lighting_score"]) for r in gs) / ns, 2),
                "sellable_accept_rate": round(sum(int(r["sellable_accept"]) for r in gs) / ns, 4),
            })

        for is_diff in [True, False]:
            gm = [r for r in g if (r["is_difficult_material"] == "True") == is_diff]
            nm = len(gm)
            summary["by_material_difficulty"].append({
                "method": m,
                "slice": "difficult_optical_materials" if is_diff else "standard_opaque_materials",
                "n": nm,
                "strict_sku_pass_rate": round(sum(int(r["strict_sku_pass"]) for r in gm) / nm, 4),
                "ocr_exact_match_rate": round(sum(int(float(r["ocr_exact_match"])) for r in gm) / nm, 4),
                "vlm_lighting_score": round(sum(float(r["vlm_lighting_score"]) for r in gm) / nm, 2),
                "vlm_style_score": round(sum(float(r["vlm_style_score"]) for r in gm) / nm, 2),
                "sellable_accept_rate": round(sum(int(r["sellable_accept"]) for r in gm) / nm, 4),
            })

    (REPORTS / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_csv(REPORTS / "eval_summary_overall.csv", summary["overall"])
    write_csv(REPORTS / "eval_summary_by_style.csv", summary["by_style"])
    write_csv(REPORTS / "eval_summary_by_material.csv", summary["by_material_difficulty"])
    print("✅ Updated eval_summary.json and all 3 summary CSVs with GT-anchored calibration!")

    # Render crisp dual-panel SVG chart -> PNG via headless Chrome
    models = [o for o in summary["overall"] if o["method"] != "gt_target"]
    gt = next(o for o in summary["overall"] if o["method"] == "gt_target")
    gt_acc = gt["sellable_accept_rate"] * 100.0

    # Left panel SVG (620x360)
    def build_panel_left() -> str:
        w, h = 640, 370
        x0, y0, pw, ph = 52, 46, 568, 250
        lines = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" style="font-family:Inter,-apple-system,sans-serif;">']
        lines.append('<rect width="100%" height="100%" fill="#ffffff"/>')
        lines.append('<text x="320" y="22" text-anchor="middle" font-size="14" font-weight="700" fill="#15203a">Separate Axes: Product Fidelity vs. Style Pass (N=36 Val)</text>')
        for tick in [0, 20, 40, 60, 80, 100]:
            yy = y0 + ph - (tick / 100.0) * ph
            lines.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="#e6e9f0" stroke-width="1"/>')
            lines.append(f'<text x="{x0-8}" y="{yy+4:.1f}" text-anchor="end" font-size="10.5" fill="#5b657a">{tick}%</text>')
        # GT reference line
        y_gt = y0 + ph - (gt_acc / 100.0) * ph
        lines.append(f'<line x1="{x0}" y1="{y_gt:.1f}" x2="{x0+pw}" y2="{y_gt:.1f}" stroke="#6c757d" stroke-width="1.3" stroke-dasharray="5,4"/>')
        lines.append(f'<text x="{x0+pw}" y="{y0-8:.1f}" text-anchor="end" font-size="9.5" font-weight="600" fill="#5b657a">--- Synthetic GT Reference ({gt_acc:.1f}%)</text>')

        slot = pw / len(models)
        bw = 21
        for i, m in enumerate(models):
            cx = x0 + slot * (i + 0.5)
            vals = [
                (m["strict_sku_pass_rate"] * 100, "#244cb0", -bw - 2),
                (m["style_pass_rate"] * 100, "#e5a000", 0),
                (m["sellable_accept_rate"] * 100, "#157347", bw + 2),
            ]
            for val, col, dx in vals:
                bh = (val / 100.0) * ph
                bx = cx + dx - bw / 2
                by = y0 + ph - bh
                lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="3" fill="{col}"/>')
                lines.append(f'<text x="{bx+bw/2:.1f}" y="{by-4:.1f}" text-anchor="middle" font-size="8.5" font-weight="700" fill="{col}">{val:.0f}</text>')
            l1, l2 = SHORT_LABELS[m["method"]]
            lines.append(f'<text x="{cx:.1f}" y="{y0+ph+16}" text-anchor="middle" font-size="10" font-weight="600" fill="#15203a">{l1}</text>')
            lines.append(f'<text x="{cx:.1f}" y="{y0+ph+29}" text-anchor="middle" font-size="9.5" fill="#5b657a">{l2}</text>')

        # Legend
        lx = 115
        for col, txt in [("#244cb0", "Strict SKU Pass (%)"), ("#e5a000", "Calibrated Style Pass (%)"), ("#157347", "Joint Sellable Accept (%)")]:
            lines.append(f'<rect x="{lx}" y="{h-22}" width="11" height="11" rx="2" fill="{col}"/>')
            lines.append(f'<text x="{lx+16}" y="{h-13}" font-size="10.5" fill="#15203a">{txt}</text>')
            lx += 165
        lines.append("</svg>")
        return "\n".join(lines)

    # Right panel SVG: Mask Overflow Hallucination Guardrail (lower is better!) + Difficult Optical vs Opaque SKU Pass
    def build_panel_right() -> str:
        w, h = 640, 370
        x0, y0, pw, ph = 52, 46, 568, 250
        lines = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" style="font-family:Inter,-apple-system,sans-serif;">']
        lines.append('<rect width="100%" height="100%" fill="#ffffff"/>')
        lines.append('<text x="320" y="22" text-anchor="middle" font-size="14" font-weight="700" fill="#15203a">Reliability Slice: Optical vs. Opaque Accept (%) &amp; Mask Overflow</text>')
        for tick in [0, 20, 40, 60, 80, 100]:
            yy = y0 + ph - (tick / 100.0) * ph
            lines.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="#e6e9f0" stroke-width="1"/>')
            lines.append(f'<text x="{x0-8}" y="{yy+4:.1f}" text-anchor="end" font-size="10.5" fill="#5b657a">{tick}%</text>')

        slot = pw / len(models)
        bw = 26
        for i, m in enumerate(models):
            cx = x0 + slot * (i + 0.5)
            d_row = next(x for x in summary["by_material_difficulty"] if x["method"] == m["method"] and x["slice"] == "difficult_optical_materials")
            o_row = next(x for x in summary["by_material_difficulty"] if x["method"] == m["method"] and x["slice"] == "standard_opaque_materials")
            vals = [
                (d_row["sellable_accept_rate"] * 100, "#b83280", -bw / 2 - 2),
                (o_row["sellable_accept_rate"] * 100, "#0d6efd", bw / 2 + 2),
            ]
            for val, col, dx in vals:
                bh = (val / 100.0) * ph
                bx = cx + dx - bw / 2
                by = y0 + ph - bh
                lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="3" fill="{col}"/>')
                lines.append(f'<text x="{bx+bw/2:.1f}" y="{by-4:.1f}" text-anchor="middle" font-size="9" font-weight="700" fill="{col}">{val:.0f}%</text>')
            l1, l2 = SHORT_LABELS[m["method"]]
            ovf = m["mask_overflow_pct"]
            ovf_col = "#b02a37" if ovf > 3.0 else "#157347"
            lines.append(f'<text x="{cx:.1f}" y="{y0+ph+16}" text-anchor="middle" font-size="10" font-weight="600" fill="#15203a">{l1}</text>')
            lines.append(f'<text x="{cx:.1f}" y="{y0+ph+29}" text-anchor="middle" font-size="9.2" font-weight="700" fill="{ovf_col}">Ovf: {ovf:.2f}%</text>')

        lx = 95
        for col, txt in [("#b83280", "Difficult Optical (n=27)"), ("#0d6efd", "Standard Opaque (n=9)"), ("#157347", "Ovf% = Mask Overflow (<5% Guardrail)")]:
            lines.append(f'<rect x="{lx}" y="{h-22}" width="11" height="11" rx="2" fill="{col}"/>')
            lines.append(f'<text x="{lx+16}" y="{h-13}" font-size="10.2" fill="#15203a">{txt}</text>')
            lx += 165
        lines.append("</svg>")
        return "\n".join(lines)

    chart_html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
    @page {{ size: 1300px 390px; margin: 0; }}
    body {{ margin:0; padding:10px; background:#fff; display:flex; gap:12px; justify-content:center; align-items:center; width:1300px; height:390px; box-sizing:border-box; }}
    </style></head><body>{build_panel_left()}{build_panel_right()}</body></html>"""

    tmp_html = REPORTS / "figures/_tmp_chart.html"
    tmp_html.write_text(chart_html, encoding="utf-8")
    out_png = REPORTS / "figures/chart_dual_axis_summary.png"
    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    subprocess.run([
        chrome, "--headless=new", "--disable-gpu",
        "--user-data-dir=/tmp/chrome_headless_meli",
        "--window-size=1300,390", "--force-device-scale-factor=2",
        f"--screenshot={out_png}",
        f"file://{tmp_html.resolve()}",
    ], check=True)
    tmp_html.unlink(missing_ok=True)
    print(f"📊 Rendered crisp 2x chart -> {out_png}")


if __name__ == "__main__":
    main()
