"""Prompt templates and style conditioning strategies for FLUX.2 [klein] 4B."""

from __future__ import annotations
import random
from typing import Dict

# Style definitions aligned directly with the challenge brief
STYLE_SPECS: Dict[str, Dict[str, str]] = {
    "premium-studio": {
        "tag": "[STYLE_PREMIUM_STUDIO]",
        "brief": "Restrained palette, sculptural surfaces, and controlled directional light.",
        "strong_edit": (
            "Place this exact product in a premium studio product photography scene "
            "with a restrained neutral palette, sculptural stone or matte plinth surfaces, "
            "and controlled directional studio lighting with soft realistic contact shadows "
            "and natural reflections. Strictly preserve the exact product shape, all defining "
            "parts, original color variant, surface material, optical transparency/reflections, "
            "and every character of the printed brand label wordmark unchanged."
        ),
        "bg_only": (
            "Empty minimalist luxury studio tabletop scene, restrained warm beige and travertine "
            "stone sculptural plinth surfaces, clean neutral background, soft controlled directional "
            "studio light, commercial product photography backdrop, no foreground objects, 8k sharp."
        ),
        "judge_criteria": (
            "Restrained neutral/muted color palette, sculptural studio surfaces or plinths, "
            "controlled directional studio lighting, refined commercial studio mood."
        ),
    },
    "everyday-lifestyle": {
        "tag": "[STYLE_EVERYDAY_LIFESTYLE]",
        "brief": "A recognizable setting, natural light, and plausible product scale.",
        "strong_edit": (
            "Place this exact product in a realistic everyday lifestyle setting appropriate "
            "for its category with warm natural window light, plausible real-world product scale, "
            "authentic home or daily-use surfaces, subtle depth of field, and realistic contact shadows. "
            "Strictly preserve the exact product shape, all defining parts, original color variant, "
            "surface material, optical transparency/reflections, and every character of the printed "
            "brand label wordmark unchanged."
        ),
        "bg_only": (
            "Empty realistic everyday sunlit wooden countertop or home table scene near a bright "
            "window, natural daylight, authentic cozy home background with gentle depth of field, "
            "clean central surface space, no foreground product, realistic lifestyle photography."
        ),
        "judge_criteria": (
            "Recognizable real-world everyday setting (kitchen, desk, home, outdoor, etc.), "
            "natural daylight, believable product scale and environmental integration."
        ),
    },
    "bold-campaign": {
        "tag": "[STYLE_BOLD_CAMPAIGN]",
        "brief": "Saturated colors, geometric forms, and graphic shadows.",
        "strong_edit": (
            "Place this exact product in a bold advertising campaign scene featuring saturated "
            "color-blocked backdrops, architectural geometric props and pedestals, and crisp "
            "graphic directional shadows. Keep the product's original coloring, exact shape, "
            "all defining parts, surface material, optical transparency/reflections, and every "
            "character of the printed brand label wordmark strictly unchanged."
        ),
        "bg_only": (
            "Empty bold commercial advertising campaign set, saturated color-blocked matte backdrop "
            "in terracotta, cobalt blue, and warm yellow, crisp geometric blocks and pedestals, "
            "dramatic graphic hard shadows, studio ad photography set, no foreground product."
        ),
        "judge_criteria": (
            "Saturated vibrant color palette, bold geometric props/blocks/pedestals, crisp graphic "
            "shadows, high-impact advertising campaign aesthetic while keeping product colors intact."
        ),
    },
}


def build_raw_prompt(row: dict) -> str:
    """Original boilerplate instruction from pairs.jsonl (3 identical templates across dataset)."""
    return row["instruction"]


def build_strong_prompt_only(row: dict) -> str:
    """Zero-metadata strong prompt-only instruction (uses ONLY style_id, 100% fair on unseen SKUs)."""
    return STYLE_SPECS[row["style_id"]]["strong_edit"]


def build_recaptioned_train_prompt(
    row: dict,
    rng: random.Random | None = None,
    metadata_dropout: float = 0.5,
) -> str:
    """Style-conditioned recaptioned prompt for LoRA-v2 ablation.

    Uses explicit style trigger tag + rich style directive, and with probability
    (1 - metadata_dropout) anchors the SKU's material, physical details, and exact label.
    50% metadata dropout ensures zero train/inference prompt mismatch when unseen test
    requests only supply (catalog_image, style_id) without fine-grained SKU metadata.
    """
    spec = STYLE_SPECS[row["style_id"]]
    base = f"{spec['tag']} {spec['strong_edit']}"
    include_meta = True if rng is None else (rng.random() >= metadata_dropout)
    if include_meta and row.get("product"):
        anchor = (
            f" Subject: {row['product']} made of {row['material']}; "
            f"preserve {row['physical_details']} and exact readable wordmark '{row['label']}'."
        )
        return base + anchor
    return base


def build_recaptioned_infer_prompt(row: dict) -> str:
    """Inference prompt for LoRA-v2 — strictly zero-metadata (depends ONLY on style_id)."""
    spec = STYLE_SPECS[row["style_id"]]
    return f"{spec['tag']} {spec['strong_edit']}"


def build_bg_generation_prompt(row: dict) -> str:
    """Empty background prompt for the Simple Foreground Compositing baseline."""
    return STYLE_SPECS[row["style_id"]]["bg_only"]
