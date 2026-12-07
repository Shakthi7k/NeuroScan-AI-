"""Configuration schemas for NeuroScan AI multi-dataset ML training and calibrated inference."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Tuple

TUMOR_CLASSES: tuple[str, ...] = ("glioma", "meningioma", "pituitary", "notumor")
SUPPORTED_ARCHITECTURES = Literal["densenet121", "efficientnet_b3", "convnext_small"]
SUPPORTED_MODALITIES = Literal["brain_mri", "chest_xray", "custom_scan"]
SUPPORTED_DATASET_FORMATS = Literal[
    "kaggle_brain_mri_7k",
    "figshare_cheng",
    "brats_2d_slices",
    "br35h_binary",
    "custom_imagefolder",
]


@dataclass(slots=True)
class DatasetConfig:
    """Configurable multi-dataset paths enabling MRI (Kaggle/Figshare/BraTS/Br35H) or X-ray training."""

    root_dir: Path = Path("./data/brain_mri")
    additional_roots: Tuple[Path, ...] = field(default_factory=tuple)
    dataset_format: SUPPORTED_DATASET_FORMATS = "kaggle_brain_mri_7k"
    train_subdir: str = "Training"
    test_subdir: str = "Testing"
    modality: SUPPORTED_MODALITIES = "brain_mri"
    class_names: tuple[str, ...] = TUMOR_CLASSES
    image_size: int = 256
    batch_size: int = 32
    num_workers: int = 4
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: tuple[int, int] = (8, 8)
    percentile_clip: tuple[float, float] = (1.0, 99.0)
    val_split_ratio: float = 0.15
    random_seed: int = 42


@dataclass(slots=True)
class ModelConfig:
    """Backbone, calibration, TTA, and checkpointing configuration."""

    architecture: SUPPORTED_ARCHITECTURES = "densenet121"
    ensemble_architectures: Tuple[str, ...] = ("densenet121", "efficientnet_b3")
    num_classes: int = len(TUMOR_CLASSES)
    pretrained: bool = True
    dropout_rate: float = 0.35
    label_smoothing: float = 0.05
    focal_loss_gamma: float = 1.5
    notumor_loss_weight_boost: float = 1.35
    hard_negative_oversample_factor: float = 1.25
    tumor_abstention_threshold: float = 0.55
    temperature_scale: float = 1.0
    use_tta_horizontal_flip: bool = True
    checkpoint_dir: Path = Path("./checkpoints")
    best_checkpoint_name: str = "neuroscan_best.pt"
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    epochs: int = 30
    warmup_epochs: int = 3
    use_amp: bool = True
    imagenet_mean: tuple[float, float, float] = field(default=(0.485, 0.456, 0.406))
    imagenet_std: tuple[float, float, float] = field(default=(0.229, 0.224, 0.225))
