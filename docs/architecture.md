# NeuroScan AI Architecture

## Overview
NeuroScan AI combines explainable medical image classification with strict clinician-gated Clinical Decision Support (CDS):

1. **Vision & Explainability (`ml/` & `server/vision.ts`)**
   - **Modality Priority**: 4-class Brain MRI (`glioma`, `meningioma`, `pituitary`, `notumor`) with configurable dataset paths (`ml/config.py`) for swapping in custom MRI or X-ray datasets.
   - **Preprocessing**: Cranial contour bounding-box cropping + LAB/luminance 8×8 CLAHE contrast normalization + anatomically safe augmentations (rotations & horizontal flips; no vertical flips).
   - **Explainability**: Grad-CAM saliency heatmap overlay (`pytorch-grad-cam` in Python; Jet colormap pixel saliency in live Node runtime) paired with structured anatomical localization coordinates (`laterality`, `anatomical_zone`, `peak_coordinates_norm`, `high_salience_coverage_pct`).

2. **Authentication, RBAC & Upload Security (`server/` & `backend/`)**
   - Passwords hashed with `bcrypt` (`bcryptjs`).
   - Short-lived JWT access tokens (held strictly in JS memory on the frontend) and revocable refresh tokens.
   - **Doctor-Only Enforcement**: `POST /api/chat/diagnose`, `GET /api/scans`, and `GET /api/audit/logs` enforce `role == "doctor"`, returning `401 Unauthorized` for missing/invalid tokens and `403 Forbidden` for `standard` or `unverified` accounts.
   - **Upload Hardening**: Validates MIME type and JPEG/PNG/WebP magic bytes, enforces a 10 MB ceiling, sanitizes filenames, and strips EXIF metadata.

3. **RAG-Grounded Diagnostic Chat (`server/rag.ts` & `server/gemini.ts`)**
   - Startup-cached TF-IDF index over `docs/clinical_knowledge_base.json` retrieves relevant WHO CNS5, ACR, EANO, and Pituitary Society clinical snippets.
   - Injects scan probabilities, Grad-CAM coordinates, clinician notes, and RAG citations into the `gemini-4-hydrogen` system instruction on the server.
