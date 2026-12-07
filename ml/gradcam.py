"""Grad-CAM explainability generator producing visual overlays and structured region summaries."""

from __future__ import annotations

import base64
import io
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from ml.model import NeuroScanClassifier


def summarize_cam_localization(grayscale_cam: np.ndarray) -> Dict[str, object]:
    """Convert a 2D Grad-CAM saliency map into a structured anatomical region summary.

    Maps peak activation coordinates (x, y) in normalized [0, 1] image space to
    radiological laterality and regional descriptors suitable for LLM grounding.
    """
    if grayscale_cam.ndim != 2:
        raise ValueError("Expected 2D normalized Grad-CAM map in [0, 1].")

    height, width = grayscale_cam.shape
    peak_idx = int(np.argmax(grayscale_cam))
    peak_y, peak_x = divmod(peak_idx, width)

    norm_x = round(peak_x / max(width - 1, 1), 3)
    norm_y = round(peak_y / max(height - 1, 1), 3)
    peak_intensity = round(float(grayscale_cam[peak_y, peak_x]), 4)

    active_mask = grayscale_cam >= 0.55
    coverage_pct = round(float(np.mean(active_mask) * 100.0), 2)

    # Radiological convention: image-left corresponds to patient-right hemisphere.
    if norm_x < 0.42:
        laterality = "right hemisphere (radiological left)"
    elif norm_x > 0.58:
        laterality = "left hemisphere (radiological right)"
    else:
        laterality = "midline / central sellar axis"

    if norm_y < 0.36:
        region_axis = "anterior / frontal convexity"
    elif norm_y < 0.66:
        region_axis = "parietal-temporal / central skull base"
    else:
        region_axis = "posterior / occipital-cerebellar fossa"

    return {
        "dominant_region": f"{laterality} — {region_axis}",
        "laterality": laterality,
        "anatomical_zone": region_axis,
        "peak_coordinates_norm": {"x": norm_x, "y": norm_y},
        "peak_activation": peak_intensity,
        "high_salience_coverage_pct": coverage_pct,
        "summary_text": (
            f"Grad-CAM peak activation ({peak_intensity:.2f}) localized to "
            f"{laterality}, {region_axis} (normalized coordinates x={norm_x:.2f}, y={norm_y:.2f}; "
            f"high-salience area {coverage_pct:.1f}%)."
        ),
    }


def generate_gradcam_explanation(
    model: NeuroScanClassifier,
    input_tensor: torch.Tensor,
    base_rgb: np.ndarray,
    target_class_index: Optional[int] = None,
    target_layers: Optional[List[torch.nn.Module]] = None,
) -> Tuple[np.ndarray, str, Dict[str, object]]:
    """Generate Grad-CAM RGB overlay, base64 PNG string, and structured localization summary."""
    layers = target_layers or model.get_gradcam_target_layers()
    targets = (
        [ClassifierOutputTarget(target_class_index)]
        if target_class_index is not None
        else None
    )

    with GradCAM(model=model, target_layers=layers) as cam:
        grayscale_cams = cam(input_tensor=input_tensor, targets=targets)
        grayscale_cam = grayscale_cams[0]

    rgb_float = np.clip(base_rgb.astype(np.float32) / 255.0, 0.0, 1.0)
    overlay_rgb = show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True)

    buffer = io.BytesIO()
    Image.fromarray(overlay_rgb).save(buffer, format="PNG")
    overlay_b64 = base64.b64encode(buffer.getvalue()).decode("ascii")
    summary = summarize_cam_localization(grayscale_cam)
    return overlay_rgb, overlay_b64, summary
