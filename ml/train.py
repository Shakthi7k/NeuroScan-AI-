"""Multi-dataset training loop with focal hard-negative mining, notumor specificity weighting, TTA, and calibration."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, WeightedRandomSampler

from ml.config import DatasetConfig, ModelConfig
from ml.datasets import (
    UnifiedNeuroDataset,
    build_multi_dataset_splits,
    build_notumor_balanced_sample_weights,
)
from ml.model import NeuroScanClassifier
from ml.preprocessing import build_eval_transforms, build_train_transforms


def compute_class_weights(
    targets: List[int],
    num_classes: int,
    device: torch.device,
    notumor_idx: Optional[int] = None,
    notumor_boost: float = 1.35,
) -> torch.Tensor:
    """Compute inverse-frequency class weights with extra specificity boost for notumor."""
    counts = np.bincount(np.array(targets), minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (num_classes * counts)
    if notumor_idx is not None and 0 <= notumor_idx < num_classes:
        weights[notumor_idx] *= notumor_boost
    return torch.tensor(weights, dtype=torch.float32, device=device)


class FocalCrossEntropyLoss(nn.Module):
    """Class-weighted label-smoothed Focal Loss to suppress false-positive tumor calls on normal variants."""

    def __init__(
        self,
        weight: Optional[torch.Tensor] = None,
        gamma: float = 1.5,
        label_smoothing: float = 0.05,
    ) -> None:
        super().__init__()
        self.weight = weight
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(
            logits,
            targets,
            weight=self.weight,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        probs = torch.softmax(logits, dim=1)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1).clamp(min=1e-6, max=1.0)
        focal_factor = (1.0 - pt) ** self.gamma
        return (focal_factor * ce_loss).mean()


def fit_temperature_scale(
    logits_list: List[torch.Tensor],
    labels_list: List[torch.Tensor],
    initial_temp: float = 1.0,
) -> float:
    """Optimize scalar temperature T > 0 on validation logits to calibrate confidence probabilities."""
    if not logits_list or not labels_list:
        return initial_temp
    logits = torch.cat(logits_list, dim=0)
    labels = torch.cat(labels_list, dim=0)
    temperature = nn.Parameter(torch.tensor([max(0.25, initial_temp)], device=logits.device))
    optimizer = torch.optim.LBFGS([temperature], lr=0.05, max_iter=40)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = F.cross_entropy(logits / temperature.clamp(min=0.25, max=5.0), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return round(float(temperature.clamp(min=0.25, max=5.0).item()), 4)


def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_names: Tuple[str, ...],
    use_tta: bool = True,
    tumor_abstention_threshold: float = 0.55,
) -> Tuple[Dict[str, object], float]:
    """Evaluate validation/test split with TTA, notumor specificity tracking, and calibrated temperature."""
    model.eval()
    total_loss = 0.0
    all_preds: List[int] = []
    all_targets: List[int] = []
    val_logits: List[torch.Tensor] = []
    val_labels: List[torch.Tensor] = []
    notumor_idx = class_names.index("notumor") if "notumor" in class_names else None

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(images)
            if use_tta:
                logits = 0.5 * (logits + model(torch.flip(images, dims=[3])))
            loss = criterion(logits, labels)
            total_loss += float(loss.item()) * images.size(0)
            val_logits.append(logits.detach())
            val_labels.append(labels.detach())

            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)
            if notumor_idx is not None:
                top_probs = probs.gather(1, preds.unsqueeze(1)).squeeze(1)
                uncertain_tumor = (preds != notumor_idx) & (top_probs < tumor_abstention_threshold)
                preds = torch.where(uncertain_tumor, torch.full_like(preds, notumor_idx), preds)

            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(labels.cpu().tolist())

    fitted_temp = fit_temperature_scale(val_logits, val_labels)
    avg_loss = total_loss / max(len(all_targets), 1)
    report = classification_report(
        all_targets,
        all_preds,
        target_names=list(class_names),
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(all_targets, all_preds, labels=list(range(len(class_names))))

    notumor_recall = (
        float(report["notumor"]["recall"]) if "notumor" in report else 0.0
    )
    false_positive_tumor_rate = round(1.0 - notumor_recall, 4) if "notumor" in report else 0.0

    metrics: Dict[str, object] = {
        "loss": round(avg_loss, 5),
        "macro_f1": round(float(report["macro avg"]["f1-score"]), 5),
        "weighted_f1": round(float(report["weighted avg"]["f1-score"]), 5),
        "notumor_specificity": round(notumor_recall, 4),
        "false_positive_tumor_rate": false_positive_tumor_rate,
        "calibrated_temperature": fitted_temp,
        "per_class_metrics": {
            cls_name: {
                "precision": round(float(report[cls_name]["precision"]), 4),
                "recall_sensitivity": round(float(report[cls_name]["recall"]), 4),
                "f1_score": round(float(report[cls_name]["f1-score"]), 4),
            }
            for cls_name in class_names
            if cls_name in report
        },
        "confusion_matrix": cm.tolist(),
    }
    return metrics, fitted_temp


def train_model(dataset_cfg: DatasetConfig, model_cfg: ModelConfig) -> Path:
    """Train on unified multi-dataset MRI/X-ray splits and save best macro-F1 + notumor checkpoint."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_samples, val_samples = build_multi_dataset_splits(dataset_cfg)

    train_dataset = UnifiedNeuroDataset(
        samples=train_samples,
        class_names=dataset_cfg.class_names,
        transform=build_train_transforms(
            image_size=dataset_cfg.image_size,
            mean=model_cfg.imagenet_mean,
            std=model_cfg.imagenet_std,
        ),
    )
    val_dataset = UnifiedNeuroDataset(
        samples=val_samples,
        class_names=dataset_cfg.class_names,
        transform=build_eval_transforms(
            image_size=dataset_cfg.image_size,
            mean=model_cfg.imagenet_mean,
            std=model_cfg.imagenet_std,
        ),
    )

    sample_weights = build_notumor_balanced_sample_weights(
        train_samples,
        class_names=dataset_cfg.class_names,
        notumor_oversample_factor=model_cfg.hard_negative_oversample_factor,
    )
    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=dataset_cfg.batch_size,
        sampler=sampler if sample_weights else None,
        shuffle=(not sample_weights),
        num_workers=dataset_cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=dataset_cfg.batch_size,
        shuffle=False,
        num_workers=dataset_cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = NeuroScanClassifier(
        architecture=model_cfg.architecture,
        num_classes=len(dataset_cfg.class_names),
        pretrained=model_cfg.pretrained,
        dropout_rate=model_cfg.dropout_rate,
    ).to(device)

    notumor_idx = (
        dataset_cfg.class_names.index("notumor")
        if "notumor" in dataset_cfg.class_names
        else None
    )
    class_weights = compute_class_weights(
        train_dataset.targets,
        len(dataset_cfg.class_names),
        device,
        notumor_idx=notumor_idx,
        notumor_boost=model_cfg.notumor_loss_weight_boost,
    )
    criterion = FocalCrossEntropyLoss(
        weight=class_weights,
        gamma=model_cfg.focal_loss_gamma,
        label_smoothing=model_cfg.label_smoothing,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=model_cfg.learning_rate,
        weight_decay=model_cfg.weight_decay,
    )

    def lr_lambda(epoch_idx: int) -> float:
        if epoch_idx < model_cfg.warmup_epochs:
            return float(epoch_idx + 1) / max(1, model_cfg.warmup_epochs)
        progress = (epoch_idx - model_cfg.warmup_epochs) / max(
            1, model_cfg.epochs - model_cfg.warmup_epochs
        )
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler(enabled=(model_cfg.use_amp and device.type == "cuda"))

    model_cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_path = model_cfg.checkpoint_dir / model_cfg.best_checkpoint_name
    best_score = -1.0

    for epoch in range(1, model_cfg.epochs + 1):
        model.train()
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type=device.type, enabled=(model_cfg.use_amp and device.type == "cuda")
            ):
                logits = model(images)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()

        scheduler.step()
        metrics, fitted_temp = evaluate_epoch(
            model,
            val_loader,
            criterion,
            device,
            dataset_cfg.class_names,
            use_tta=model_cfg.use_tta_horizontal_flip,
            tumor_abstention_threshold=model_cfg.tumor_abstention_threshold,
        )
        # Composite selection score prioritizes macro F1 and high notumor specificity
        composite_score = 0.7 * float(metrics["macro_f1"]) + 0.3 * float(
            metrics["notumor_specificity"]
        )
        if composite_score > best_score:
            best_score = composite_score
            torch.save(
                {
                    "epoch": epoch,
                    "architecture": model_cfg.architecture,
                    "classes": list(dataset_cfg.class_names),
                    "temperature_scale": fitted_temp,
                    "tumor_abstention_threshold": model_cfg.tumor_abstention_threshold,
                    "model_state_dict": model.state_dict(),
                    "metrics": metrics,
                },
                best_path,
            )
            (model_cfg.checkpoint_dir / "latest_metrics.json").write_text(
                json.dumps(metrics, indent=2)
            )

    return best_path

