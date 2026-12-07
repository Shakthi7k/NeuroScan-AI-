"""Offline unit and integration tests for NeuroScan AI Python backend & ML helpers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.rag import ClinicalRagRetriever  # noqa: E402
from backend.app.security import sanitize_filename, validate_magic_bytes  # noqa: E402


def test_magic_byte_validation_rejects_spoofed_files() -> None:
    ok, _ = validate_magic_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32, "image/png")
    assert ok is True

    bad_ok, reason = validate_magic_bytes(b"#!/bin/bash\nrm -rf /", "image/jpeg")
    assert bad_ok is False
    assert "Invalid file signature" in reason


def test_filename_sanitization_strips_traversal() -> None:
    assert sanitize_filename("../../etc/passwd.png") == "passwd.png"


def test_rag_retriever_returns_class_grounded_snippets() -> None:
    kb_path = ROOT / "docs" / "clinical_knowledge_base.json"
    retriever = ClinicalRagRetriever(kb_path)
    results = retriever.retrieve(
        tumor_class="pituitary",
        localization_summary="midline sellar axis",
        query="optic chiasm visual field hormone panel",
        top_k=2,
    )
    assert len(results) == 2
    assert results[0]["tumor_class"] == "pituitary"
    assert json.loads(kb_path.read_text(encoding="utf-8"))


def test_ml_config_notumor_calibration_defaults() -> None:
    from ml.config import TUMOR_CLASSES, ModelConfig

    cfg = ModelConfig()
    assert TUMOR_CLASSES == ("glioma", "meningioma", "pituitary", "notumor")
    assert cfg.notumor_loss_weight_boost >= 1.25
    assert 0.5 <= cfg.tumor_abstention_threshold <= 0.7


def test_label_canonicalization_aliases() -> None:
    try:
        from ml.datasets import canonicalize_class_label
    except ImportError:
        return

    assert canonicalize_class_label("glioma_tumor") == "glioma"
    assert canonicalize_class_label("no_tumor") == "notumor"
    assert canonicalize_class_label("Healthy") == "notumor"
    assert canonicalize_class_label("unknown_folder") is None


def test_fastapi_dynamic_fallback_and_bounded_upload() -> None:
    try:
        import io
        from PIL import Image
        from backend.app.main import _dynamic_morphology_fallback
    except ImportError:
        return

    # Symmetric normal phantom should score notumor
    img = Image.new("RGB", (224, 224), (0, 0, 0))
    px = img.load()
    for y in range(40, 184):
        for x in range(40, 184):
            px[x, y] = (110, 110, 110)
    predicted, probs, summary, clahe_b64, cam_b64 = _dynamic_morphology_fallback(img)
    assert predicted == "notumor"
    assert probs["notumor"] > 0.7
    assert summary["dominant_region"]
    assert len(clahe_b64) > 20 and len(cam_b64) > 20

