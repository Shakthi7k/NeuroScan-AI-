# NeuroScan AI

**Brain MRI Tumor Classification with Grad-CAM Explainability & Doctor-Only Clinical Decision Support**

> **Clinical Disclaimer:** NeuroScan AI is a clinical decision-support prototype for research and clinician workflow demonstration. Automated classifications, Grad-CAM overlays, and diagnostic chat responses require board-certified radiologist verification and do not constitute a standalone medical diagnosis.

---

## Project Structure

```text
├── ml/                         # PyTorch training, preprocessing & Grad-CAM pipeline
│   ├── config.py               # Configurable DatasetConfig (MRI/X-ray) & ModelConfig
│   ├── preprocessing.py        # Cranial contour crop, CLAHE, safe augmentations (no v-flip)
│   ├── model.py                # timm DenseNet-121 / EfficientNet-B3 & cached AMP inference
│   ├── train.py                # Class-weighted training, precision/recall/F1, confusion matrix
│   └── gradcam.py              # pytorch-grad-cam overlay & structured anatomical summary
├── backend/                    # FastAPI reference backend (JWT, RBAC, RAG, security)
│   └── app/
├── server/                     # Live Express + TypeScript runtime (SQLite, Sharp CLAHE/Grad-CAM, Gemini RAG)
├── src/                        # React + TypeScript + Tailwind CSS accessible workbench
├── docs/                       # Clinical RAG knowledge base & architecture docs
├── tests/                      # Automated Vitest (API + UI) and pytest test suites
├── server.ts                   # Full-stack entrypoint serving API + Vite SPA on port 3000
└── .env.example                # Environment variable template
```

---

## Local Quickstart (Live Full-Stack App)

1. **Install dependencies**
   ```bash
   npm install
   ```

2. **Configure environment variables**
   Copy `.env.example` to `.env` and provide `GEMINI_API_KEY` for Doctor-Only Diagnostic Chat:
   ```bash
   cp .env.example .env
   ```

3. **Run the development server (Port 3000)**
   ```bash
   npm run dev
   ```
   Open `http://localhost:3000`.

4. **Run automated tests, linting & formatting**
   ```bash
   npm test
   npm run lint
   npm run format:check
   npm run build
   ```

---

## Python ML & FastAPI Reference Pipeline

1. **Install Python ML & FastAPI dependencies**
   ```bash
   pip install -r ml/requirements.txt -r backend/requirements.txt
   ```

2. **Generate offline synthetic test fixtures & run pytest**
   ```bash
   python3 tests/python/generate_fixtures.py
   pytest tests/python
   ```

3. **Run FastAPI backend**
   ```bash
   uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
   ```
