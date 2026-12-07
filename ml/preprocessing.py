"""Anatomically aware brain MRI preprocessing, percentile windowing, CLAHE, and safe augmentations."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np
from PIL import Image
from torchvision import transforms


def crop_brain_contour(
    image_rgb: np.ndarray, margin_ratio: float = 0.05
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Crop the outer cranial bounding box by locating the largest anatomical contour."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("Expected HxWx3 RGB numpy array for contour cropping.")

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    height, width = gray.shape
    if not contours:
        return image_rgb, (0, 0, width, height)

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < (width * height * 0.04):
        return image_rgb, (0, 0, width, height)

    x, y, w, h = cv2.boundingRect(largest)
    pad_x = int(w * margin_ratio)
    pad_y = int(h * margin_ratio)

    x_min = max(0, x - pad_x)
    y_min = max(0, y - pad_y)
    x_max = min(width, x + w + pad_x)
    y_max = min(height, y + h + pad_y)

    return image_rgb[y_min:y_max, x_min:x_max], (x_min, y_min, x_max, y_max)


def apply_percentile_window(
    image_rgb: np.ndarray,
    lower_pct: float = 1.0,
    upper_pct: float = 99.0,
) -> np.ndarray:
    """Clip extreme scanner intensity outliers across non-background pixels (1.5T vs 3T normalization)."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    foreground = gray[gray > 10]
    if foreground.size < 32:
        return image_rgb

    low_val = float(np.percentile(foreground, lower_pct))
    high_val = float(np.percentile(foreground, upper_pct))
    if high_val <= low_val:
        return image_rgb

    scaled = np.clip((image_rgb.astype(np.float32) - low_val) / (high_val - low_val), 0.0, 1.0)
    return (scaled * 255.0).astype(np.uint8)


def apply_clahe_normalization(
    image_rgb: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply percentile intensity windowing followed by LAB-luminance CLAHE equalization."""
    windowed = apply_percentile_window(image_rgb)
    lab = cv2.cvtColor(windowed, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_eq = clahe.apply(l_channel)
    merged = cv2.merge((l_eq, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def preprocess_scan_array(
    image_rgb: np.ndarray,
    target_size: int = 256,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Run contour cropping, percentile windowing + CLAHE normalization, and resize."""
    cropped, bbox = crop_brain_contour(image_rgb)
    normalized = apply_clahe_normalization(
        cropped, clip_limit=clip_limit, tile_grid_size=tile_grid_size
    )
    resized = cv2.resize(normalized, (target_size, target_size), interpolation=cv2.INTER_AREA)
    return resized, bbox


class BrainMRIPreprocessTransform:
    """Callable torchvision-compatible transform executing contour crop + percentile CLAHE."""

    def __init__(
        self,
        target_size: int = 256,
        clip_limit: float = 2.0,
        tile_grid_size: Tuple[int, int] = (8, 8),
    ) -> None:
        self.target_size = target_size
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size

    def __call__(self, image: Image.Image) -> Image.Image:
        rgb_array = np.asarray(image.convert("RGB"), dtype=np.uint8)
        processed, _ = preprocess_scan_array(
            rgb_array,
            target_size=self.target_size,
            clip_limit=self.clip_limit,
            tile_grid_size=self.tile_grid_size,
        )
        return Image.fromarray(processed)


def build_train_transforms(
    image_size: int = 256,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> transforms.Compose:
    """Anatomically safe training augmentations (rotations & horizontal flips; no vertical flips)."""
    return transforms.Compose(
        [
            BrainMRIPreprocessTransform(target_size=image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.RandomAffine(degrees=0, translate=(0.04, 0.04), scale=(0.95, 1.05)),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def build_eval_transforms(
    image_size: int = 256,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> transforms.Compose:
    """Deterministic validation/inference transform matching training normalization."""
    return transforms.Compose(
        [
            BrainMRIPreprocessTransform(target_size=image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
