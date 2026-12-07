"""Generate deterministic synthetic brain MRI PNG fixtures for offline test runs."""

from __future__ import annotations

import math
from pathlib import Path
from PIL import Image, ImageDraw


def generate_synthetic_mri(path: Path, tumor_type: str = "glioma", size: int = 256) -> Path:
    """Create a synthetic T1-like axial brain MRI image without external datasets."""
    img = Image.new("RGB", (size, size), color=(0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Cranial skull ring & parenchyma ellipse
    draw.ellipse([24, 18, size - 24, size - 18], fill=(185, 185, 185))
    draw.ellipse([34, 28, size - 34, size - 28], fill=(95, 95, 95))

    # Lateral ventricles
    draw.ellipse([104, 86, 122, 126], fill=(28, 28, 28))
    draw.ellipse([134, 86, 152, 126], fill=(28, 28, 28))

    if tumor_type == "glioma":
        draw.ellipse([66, 62, 108, 102], fill=(235, 235, 235))
        draw.ellipse([76, 72, 98, 92], fill=(60, 60, 60))
    elif tumor_type == "meningioma":
        draw.ellipse([172, 134, 214, 178], fill=(242, 242, 242))
    elif tumor_type == "pituitary":
        draw.ellipse([114, 134, 142, 162], fill=(240, 240, 240))

    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    return path


if __name__ == "__main__":
    out_dir = Path("tests/fixtures")
    for cls in ("glioma", "meningioma", "pituitary", "notumor"):
        out = generate_synthetic_mri(out_dir / f"synthetic_{cls}.png", tumor_type=cls)
        print(f"Generated {out} ({math.ceil(out.stat().st_size / 1024)} KB)")
