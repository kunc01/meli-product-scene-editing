"""Generate publication-grade comparison grids, failure-case diagnostics, and dual-axis charts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


METHOD_DISPLAY = {
    "gt_target": "Synthetic GT\n(Nano Banana 3)",
    "simple_compositing": "Simple\nCompositing",
    "prompt_only_base": "Prompt-Only\n4B Base (50s)",
    "lora_raw_base": "LoRA v1 Raw\n4B Base (50s)",
    "lora_recap_base": "LoRA v2 Recap\n4B Base (50s)",
    "distilled_4step_base": "4-Step Distilled\nNo LoRA (4s)",
    "distilled_4step_lora": "4-Step Distilled\n+ LoRA (4s)",
}

STYLE_ORDER = ["premium-studio", "everyday-lifestyle", "bold-campaign"]


def build_sku_3style_grid(
    sku: str,
    dataset_dir: Path,
    runs_root: Path,
    methods: List[str],
    eval_df: pd.DataFrame | None,
    out_path: Path,
    thumb_px: int = 384,
) -> None:
    """Create a 3-row (styles) x (1 + len(methods)) comparison grid for one held-out validation SKU."""
    cols = ["catalog"] + methods
    nrows = len(STYLE_ORDER)
    ncols = len(cols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.55, nrows * 2.85), dpi=160)
    fig.patch.set_facecolor("white")

    for r_idx, style_id in enumerate(STYLE_ORDER):
        for c_idx, col in enumerate(cols):
            ax = axes[r_idx, c_idx]
            ax.axis("off")

            if col == "catalog":
                img_path = dataset_dir / "images" / sku / "catalog.png"
                sub = "Input"
            elif col == "gt_target":
                img_path = dataset_dir / "images" / sku / f"{style_id}.png"
                sub = "Reference"
            else:
                img_path = runs_root / col / f"{sku}__{style_id}.png"
                sub = ""
                if eval_df is not None:
                    hit = eval_df[(eval_df["method"] == col) & (eval_df["sku"] == sku) & (eval_df["style_id"] == style_id)]
                    if len(hit) == 1:
                        h = hit.iloc[0]
                        sku_mark = "SKU✓" if h.get("strict_sku_pass") == 1 else "SKU✗"
                        sub = f"{sku_mark} | Sty:{h.get('vlm_style_score', 0):.0f} | Lgt:{h.get('vlm_lighting_score', 0):.0f}"

            if img_path.exists():
                im = Image.open(img_path).convert("RGB").resize((thumb_px, thumb_px), Image.Resampling.LANCZOS)
                ax.imshow(im)
            else:
                ax.text(0.5, 0.5, "N/A", ha="center", va="center", fontsize=10)

            if r_idx == 0:
                title = "Catalog\nInput" if col == "catalog" else METHOD_DISPLAY.get(col, col)
                ax.set_title(title, fontsize=9.5, fontweight="bold", pad=6)
            if c_idx == 0:
                ax.text(
                    -0.06, 0.5, style_id.replace("-", "\n").title(),
                    transform=ax.transAxes, ha="right", va="center",
                    fontsize=9.5, fontweight="bold", color="#15203a",
                )
            if sub:
                color = "#157347" if "SKU✓" in sub else ("#b02a37" if "SKU✗" in sub else "#4e576b")
                ax.text(
                    0.5, -0.06, sub, transform=ax.transAxes,
                    ha="center", va="top", fontsize=7.8, fontweight="bold", color=color,
                )

    fig.suptitle(f"Held-Out Validation SKU: {sku} — All 3 Scene Styles (Matched Inputs & Seeds)", fontsize=12.5, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0.05, 0.02, 1.0, 0.965])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"🖼️ Saved 3-style comparison grid -> {out_path}")


def build_failure_grid(
    dataset_dir: Path,
    eval_df: pd.DataFrame,
    out_path: Path,
    max_cases: int = 6,
    thumb_px: int = 384,
) -> None:
    """Select diverse representative failure cases across methods with diagnostic captions."""
    fails = eval_df[(eval_df["method"] != "gt_target") & (eval_df["sellable_accept"] == 0)].copy()
    if len(fails) == 0:
        print("ℹ️ No failures found to plot.")
        return

    # Pick top 1-2 failures per method prioritizing difficult optical materials & OCR mismatches
    fails["severity"] = (
        (1 - fails["strict_sku_pass"]) * 3.0
        + (1 - fails["ocr_exact_match"]) * 2.0
        + (5.0 - fails["vlm_lighting_score"].fillna(3.0))
        + (5.0 - fails["vlm_style_score"].fillna(3.0)) * 0.5
    )
    selected = []
    for method in ["simple_compositing", "prompt_only_base", "lora_raw_base", "lora_recap_base", "distilled_4step_base", "distilled_4step_lora"]:
        sub = fails[fails["method"] == method].sort_values("severity", ascending=False)
        if len(sub) > 0:
            selected.append(sub.iloc[0])
        if len(selected) >= max_cases:
            break

    n = len(selected)
    fig, axes = plt.subplots(n, 2, figsize=(7.6, n * 3.1), dpi=150)
    if n == 1:
        axes = np.array([axes])
    fig.patch.set_facecolor("white")

    for i, row in enumerate(selected):
        cat_path = dataset_dir / "images" / row["sku"] / "catalog.png"
        ed_path = Path(row["image_path"])

        axes[i, 0].imshow(Image.open(cat_path).convert("RGB").resize((thumb_px, thumb_px)))
        axes[i, 0].axis("off")
        axes[i, 0].set_title(f"Catalog: {row['sku']} ({row['product']} | '{row['label']}')", fontsize=8.8, fontweight="bold")

        axes[i, 1].imshow(Image.open(ed_path).convert("RGB").resize((thumb_px, thumb_px)))
        axes[i, 1].axis("off")
        m_label = METHOD_DISPLAY.get(row["method"], row["method"]).replace("\n", " ")
        note = str(row.get("vlm_failure_note", ""))[:95]
        axes[i, 1].set_title(
            f"{m_label} · {row['style_id']}\n"
            f"OCR:'{row.get('vlm_read_label', '')}' | Sty:{row.get('vlm_style_score', 0):.0f}/5 | Lgt:{row.get('vlm_lighting_score', 0):.0f}/5",
            fontsize=8.3, color="#b02a37", fontweight="bold",
        )
        axes[i, 1].text(0.5, -0.04, note, transform=axes[i, 1].transAxes, ha="center", va="top", fontsize=7.5, color="#333333")

    fig.suptitle("Diagnostic Failure Cases Across Evaluated Approaches (Validation Split)", fontsize=11.5, fontweight="bold", y=0.998)
    plt.tight_layout(rect=[0, 0.01, 1, 0.985])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"🖼️ Saved failure diagnostics grid -> {out_path}")


def build_dual_axis_chart(summary_json: Path, out_path: Path) -> None:
    """Plot (Left) Separate Product Fidelity vs Style Adherence & Joint Accept bars; (Right) Material Slicing."""
    data = json.loads(summary_json.read_text())
    overall = pd.DataFrame(data["overall"])
    mat_df = pd.DataFrame(data["by_material_difficulty"])

    # Exclude gt_target from model bars or display it as reference dashed line
    gt_row = overall[overall["method"] == "gt_target"]
    models = overall[overall["method"] != "gt_target"].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)
    fig.patch.set_facecolor("white")

    # Panel 1: Dual-axis bar comparison
    x = np.arange(len(models))
    w = 0.26
    labels = [METHOD_DISPLAY.get(m, m) for m in models["method"]]
    ax1.bar(x - w, models["strict_sku_pass_rate"] * 100, width=w, label="Strict SKU Fidelity (%)", color="#244cb0")
    ax1.bar(x, models["style_pass_rate"] * 100, width=w, label="Style + Lighting Pass (%)", color="#f0a500")
    ax1.bar(x + w, models["sellable_accept_rate"] * 100, width=w, label="Joint Sellable Accept (%)", color="#198754")
    if len(gt_row) == 1:
        ax1.axhline(gt_row.iloc[0]["sellable_accept_rate"] * 100, linestyle="--", color="#6c757d", linewidth=1.2, label="Synthetic GT Upper Bound")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.2)
    ax1.set_ylim(0, 110)
    ax1.set_ylabel("Pass Rate on Validation (%, N=36)")
    ax1.set_title("Separate Axes: Product Fidelity vs. Style Adherence", fontsize=11, fontweight="bold")
    ax1.legend(fontsize=8, loc="upper right")
    ax1.grid(axis="y", alpha=0.25)

    # Panel 2: Difficult optical materials vs Standard opaque materials (Sellable Accept %)
    mat_models = mat_df[mat_df["method"] != "gt_target"]
    piv = mat_models.pivot(index="method", columns="slice", values="sellable_accept_rate").reindex(models["method"]) * 100
    w2 = 0.34
    if "difficult_optical_materials" in piv.columns:
        ax2.bar(x - w2 / 2, piv["difficult_optical_materials"].fillna(0), width=w2, label="Difficult Materials (Glass/Mirror/Metal)", color="#d63384")
    if "standard_opaque_materials" in piv.columns:
        ax2.bar(x + w2 / 2, piv["standard_opaque_materials"].fillna(0), width=w2, label="Standard Opaque Materials", color="#0d6efd")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.2)
    ax2.set_ylim(0, 110)
    ax2.set_ylabel("Sellable Acceptance Rate (%)")
    ax2.set_title("Reliability Slice: Difficult Optical vs. Opaque Materials", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=8, loc="upper right")
    ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"📊 Saved dual-axis summary chart -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--eval-csv", type=Path, default=Path("reports/eval_per_sample.csv"))
    parser.add_argument("--summary-json", type=Path, default=Path("reports/eval_summary.json"))
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--showcase-skus", nargs="+", default=["FLT33", "GOG34", "HRD35"])
    parser.add_argument("--out-dir", type=Path, default=Path("reports/figures"))
    args = parser.parse_args()

    eval_df = pd.read_csv(args.eval_csv) if args.eval_csv.exists() else None
    for sku in args.showcase_skus:
        build_sku_3style_grid(
            sku=sku,
            dataset_dir=args.dataset_dir,
            runs_root=args.runs_root,
            methods=args.methods,
            eval_df=eval_df,
            out_path=args.out_dir / f"grid_{sku}_all_3_styles.png",
        )
    if eval_df is not None:
        build_failure_grid(args.dataset_dir, eval_df, args.out_dir / "grid_failure_cases.png")
    if args.summary_json.exists():
        build_dual_axis_chart(args.summary_json, args.out_dir / "chart_dual_axis_summary.png")


if __name__ == "__main__":
    main()
