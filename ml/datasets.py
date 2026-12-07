"""Multi-dataset unification for Kaggle 7k MRI, Figshare/Cheng, BraTS 2D slices, Br35H, and custom scans."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from PIL import Image
from torch.utils.data import Dataset

from ml.config import TUMOR_CLASSES, DatasetConfig

CLASS_ALIASES: Dict[str, str] = {
    "glioma": "glioma",
    "glioma_tumor": "glioma",
    "hgg": "glioma",
    "lgg": "glioma",
    "meningioma": "meningioma",
    "meningioma_tumor": "meningioma",
    "pituitary": "pituitary",
    "pituitary_tumor": "pituitary",
    "no_tumor": "notumor",
    "notumor": "notumor",
    "no": "notumor",
    "normal": "notumor",
    "healthy": "notumor",
}

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def canonicalize_class_label(raw_folder_name: str) -> Optional[str]:
    """Map heterogeneous dataset folder names (e.g., glioma_tumor, no_tumor) to canonical classes."""
    key = raw_folder_name.strip().lower().replace("-", "_").replace(" ", "_")
    return CLASS_ALIASES.get(key)


def collect_unified_samples(
    roots: Tuple[Path, ...],
    class_names: Tuple[str, ...] = TUMOR_CLASSES,
) -> List[Tuple[Path, int, str]]:
    """Scan one or more dataset directories and deduplicate identical slices by SHA-256 hash.

    Deduplication prevents cross-dataset leakage when combining overlapping public
    benchmarks (e.g., Sartaj, Br35H, and Kaggle Brain Tumor MRI 7k).
    """
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    seen_hashes: set[str] = set()
    samples: List[Tuple[Path, int, str]] = []

    for root in roots:
        if not root.exists():
            continue
        for class_dir in sorted(root.iterdir()):
            if not class_dir.is_dir():
                continue
            canonical = canonicalize_class_label(class_dir.name)
            if canonical is None or canonical not in class_to_idx:
                continue
            label_idx = class_to_idx[canonical]
            for img_path in sorted(class_dir.rglob("*")):
                if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                digest = hashlib.sha256(img_path.read_bytes()).hexdigest()[:16]
                if digest in seen_hashes:
                    continue
                seen_hashes.add(digest)
                samples.append((img_path, label_idx, root.name))

    return samples


class UnifiedNeuroDataset(Dataset[Tuple[object, int]]):
    """PyTorch Dataset unifying multiple heterogeneous brain MRI or custom X-ray cohorts."""

    def __init__(
        self,
        samples: List[Tuple[Path, int, str]],
        class_names: Tuple[str, ...] = TUMOR_CLASSES,
        transform: Optional[Callable[[Image.Image], object]] = None,
    ) -> None:
        self.samples = samples
        self.classes = list(class_names)
        self.targets = [label for _, label, _ in samples]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[object, int]:
        path, label, _source = self.samples[index]
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            tensor = self.transform(rgb) if self.transform else rgb
        return tensor, label


def build_multi_dataset_splits(
    cfg: DatasetConfig,
) -> Tuple[List[Tuple[Path, int, str]], List[Tuple[Path, int, str]]]:
    """Assemble deduplicated train and validation/test sample lists across all configured roots."""
    train_roots = [cfg.root_dir / cfg.train_subdir]
    test_roots = [cfg.root_dir / cfg.test_subdir]

    for extra in cfg.additional_roots:
        if (extra / cfg.train_subdir).exists():
            train_roots.append(extra / cfg.train_subdir)
        else:
            train_roots.append(extra)
        if (extra / cfg.test_subdir).exists():
            test_roots.append(extra / cfg.test_subdir)

    train_samples = collect_unified_samples(tuple(train_roots), cfg.class_names)
    val_samples = collect_unified_samples(tuple(test_roots), cfg.class_names)
    return train_samples, val_samples


def build_notumor_balanced_sample_weights(
    samples: List[Tuple[Path, int, str]],
    class_names: Tuple[str, ...] = TUMOR_CLASSES,
    notumor_oversample_factor: float = 1.25,
) -> List[float]:
    """Compute per-sample weights for WeightedRandomSampler with extra Br35H/normal negative exposure."""
    if not samples:
        return []
    notumor_idx = class_names.index("notumor") if "notumor" in class_names else -1
    counts: Dict[int, int] = {}
    for _, label, _ in samples:
        counts[label] = counts.get(label, 0) + 1

    weights: List[float] = []
    for _, label, source_name in samples:
        base_w = 1.0 / max(counts.get(label, 1), 1)
        if label == notumor_idx:
            base_w *= notumor_oversample_factor
            if "br35h" in source_name.lower() or "normal" in source_name.lower():
                base_w *= 1.15
        weights.append(base_w)
    return weights

