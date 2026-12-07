"""PyTorch timm vision model wrapper with Test-Time Augmentation (TTA) and temperature scaling."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image

from ml.config import TUMOR_CLASSES, ModelConfig
from ml.preprocessing import build_eval_transforms, preprocess_scan_array


class NeuroScanClassifier(nn.Module):
    """Configurable DenseNet-121, EfficientNet-B3, or ConvNeXt-Small classifier via timm."""

    def __init__(
        self,
        architecture: str = "densenet121",
        num_classes: int = len(TUMOR_CLASSES),
        pretrained: bool = True,
        dropout_rate: float = 0.35,
    ) -> None:
        super().__init__()
        self.architecture = architecture
        self.backbone = timm.create_model(
            architecture,
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=dropout_rate,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def get_gradcam_target_layers(self) -> List[nn.Module]:
        """Return the final spatial convolutional layer for Grad-CAM."""
        if self.architecture.startswith("densenet"):
            return [self.backbone.features[-1]]  # type: ignore[index]
        if self.architecture.startswith("efficientnet"):
            return [self.backbone.conv_head]  # type: ignore[list-item]
        if self.architecture.startswith("convnext"):
            return [self.backbone.stages[-1].blocks[-1]]  # type: ignore[index]
        raise ValueError(f"Unsupported Grad-CAM target architecture: {self.architecture}")


class CachedInferenceEngine:
    """Singleton model cache executing torch.no_grad() + AMP + optional horizontal-flip TTA."""

    def __init__(
        self,
        config: ModelConfig,
        checkpoint_path: Optional[Path] = None,
        class_names: Tuple[str, ...] = TUMOR_CLASSES,
    ) -> None:
        self.config = config
        self.class_names = class_names
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.temperature = max(0.1, float(config.temperature_scale))
        self.model = NeuroScanClassifier(
            architecture=config.architecture,
            num_classes=len(class_names),
            pretrained=False if checkpoint_path and checkpoint_path.exists() else config.pretrained,
            dropout_rate=config.dropout_rate,
        ).to(self.device)

        self.tumor_abstention_threshold = float(config.tumor_abstention_threshold)

        if checkpoint_path and checkpoint_path.exists():
            state = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
            if isinstance(state, dict):
                self.model.load_state_dict(state.get("model_state_dict", state))
                self.temperature = float(state.get("temperature_scale", self.temperature))
                self.tumor_abstention_threshold = float(
                    state.get("tumor_abstention_threshold", self.tumor_abstention_threshold)
                )
            else:
                self.model.load_state_dict(state)

        self.model.eval()
        self.eval_transform = build_eval_transforms(
            mean=config.imagenet_mean,
            std=config.imagenet_std,
        )

    def predict_pil(self, image: Image.Image) -> Dict[str, object]:
        """Run TTA-averaged, temperature-calibrated inference with notumor specificity gating."""
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        preprocessed_rgb, crop_bbox = preprocess_scan_array(rgb)
        tensor = self.eval_transform(Image.fromarray(preprocessed_rgb)).unsqueeze(0).to(self.device)

        use_cuda_amp = self.config.use_amp and self.device.type == "cuda"
        with torch.no_grad():
            with torch.amp.autocast(device_type=self.device.type, enabled=use_cuda_amp):
                logits = self.model(tensor)
                if self.config.use_tta_horizontal_flip:
                    flipped = torch.flip(tensor, dims=[3])
                    logits = 0.5 * (logits + self.model(flipped))

                calibrated_logits = logits / self.temperature
                probabilities = torch.softmax(calibrated_logits, dim=1).squeeze(0).cpu().tolist()

        scores = {
            cls_name: round(float(prob), 6)
            for cls_name, prob in zip(self.class_names, probabilities)
        }
        predicted_class = max(scores, key=lambda key: scores[key])
        if (
            predicted_class != "notumor"
            and "notumor" in scores
            and scores[predicted_class] < self.tumor_abstention_threshold
        ):
            predicted_class = "notumor"

        return {
            "predicted_class": predicted_class,
            "confidence": scores[predicted_class],
            "probabilities": scores,
            "crop_bbox": crop_bbox,
            "preprocessed_rgb": preprocessed_rgb,
            "input_tensor": tensor,
        }
