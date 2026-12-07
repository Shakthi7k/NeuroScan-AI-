"""Upload security validation: MIME, magic bytes, file size limits, and filename sanitization."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Tuple

MAX_SCAN_BYTES = 10 * 1024 * 1024
ALLOWED_MIME_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}


def sanitize_filename(filename: str) -> str:
    """Strip path traversal components and restrict characters to safe filename symbols."""
    base = os.path.basename(filename or "scan.png")
    cleaned = re.sub(r"[^a-zA-Z0-9._-]", "_", base)
    return cleaned[:96] or "scan.png"


def validate_magic_bytes(data: bytes, content_type: str | None = None) -> Tuple[bool, str]:
    """Verify exact image magic bytes for JPEG, PNG, or WebP and enforce size limit."""
    if not data or len(data) < 12:
        return False, "Empty or truncated scan file."
    if len(data) > MAX_SCAN_BYTES:
        return False, "Uploaded scan exceeds 10 MB limit."

    is_jpeg = data[:3] == b"\xff\xd8\xff"
    is_png = data[:8] == b"\x89PNG\r\n\x1a\n"
    is_webp = data[:4] == b"RIFF" and data[8:12] == b"WEBP"

    if not (is_jpeg or is_png or is_webp):
        return False, "Invalid file signature. Only valid JPEG, PNG, or WebP scans are permitted."

    if content_type and content_type.lower() not in ALLOWED_MIME_TYPES:
        return False, f"Unsupported MIME type: {content_type}"

    return True, "ok"


def safe_resolve_within(base_dir: Path, target_rel: str) -> Path:
    """Resolve user-relative path strictly inside base_dir to prevent path traversal."""
    resolved_base = base_dir.resolve()
    candidate = (resolved_base / target_rel).resolve()
    if not str(candidate).startswith(str(resolved_base) + os.sep):
        raise ValueError("Path traversal attempt detected.")
    return candidate
