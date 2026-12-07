import React from "react";

export const ArchitectureView: React.FC = () => {
  return (
    <div className="max-w-[1440px] mx-auto px-6 py-10 space-y-10">
      <div className="max-w-3xl space-y-2">
        <h1 className="text-2xl sm:text-3xl font-bold text-[#0B1526] dark:text-[#F1F5FA]">
          System Architecture &amp; Multi-Dataset Clinical Calibration
        </h1>
        <p className="text-sm text-[#42546B] dark:text-[#9EB0C7] leading-relaxed">
          NeuroScan AI pairs a live Express + TypeScript runtime (serving the interactive React diagnostic workbench and dual-view Gemini RAG engine) with modular PyTorch vision (ml/) and FastAPI (backend/) pipelines calibrated across multiple neuroimaging cohorts.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <section className="bg-white dark:bg-[#0D1420] border border-[#DCE4EE] dark:border-[#1C2738] rounded-xl p-6 space-y-3">
          <p className="text-xs font-mono text-[#0369A1] dark:text-[#38BDF8]">01 · ml/ Multi-Dataset Vision</p>
          <h2 className="text-lg font-semibold text-[#0B1526] dark:text-[#F1F5FA]">
            Unified Cohorts, TTA &amp; Grad-CAM
          </h2>
          <ul className="text-sm text-[#42546B] dark:text-[#9EB0C7] space-y-2 leading-relaxed">
            <li>Multi-Dataset Loader (ml/datasets.py): Unifies Kaggle Brain Tumor MRI 7k, Figshare/Cheng T1-CE, BraTS 2D slices, Br35H, and custom X-ray folders with SHA-256 slice deduplication to prevent cross-cohort leakage.</li>
            <li>Preprocessing: Otsu/largest-contour cranial cropping, 1st–99th percentile intensity windowing (1.5T/3T normalization), 8×8 CLAHE, and anatomically safe augmentations (no vertical flips).</li>
            <li>Precision Inference: Horizontal-flip Test-Time Augmentation (TTA), label smoothing, temperature scaling, and lesion-radius-adaptive Grad-CAM localization.</li>
          </ul>
        </section>

        <section className="bg-white dark:bg-[#0D1420] border border-[#DCE4EE] dark:border-[#1C2738] rounded-xl p-6 space-y-3">
          <p className="text-xs font-mono text-[#0369A1] dark:text-[#38BDF8]">02 · server/ &amp; backend/</p>
          <h2 className="text-lg font-semibold text-[#0B1526] dark:text-[#F1F5FA]">
            RBAC API &amp; Multi-Dataset RAG
          </h2>
          <ul className="text-sm text-[#42546B] dark:text-[#9EB0C7] space-y-2 leading-relaxed">
            <li>Authentication: bcrypt password hashing, short-lived JWT access tokens held strictly in JS memory, and revocable refresh tokens.</li>
            <li>Doctor Gating: requireDoctor middleware enforces role == &quot;doctor&quot;, returning HTTP 401 for missing tokens and HTTP 403 Forbidden for standard or unverified accounts.</li>
            <li>Upload Hardening: Validates MIME type and JPEG/PNG/WebP magic bytes, enforces a 10 MB ceiling, sanitizes filenames, and strips EXIF metadata.</li>
            <li>BM25 + Synonym RAG Index: Retrieves top-4 references across WHO CNS5, BraTS, TCGA-GBM/LGG, RANO 2.0, Figshare, EANO, and Pituitary Society guidelines.</li>
          </ul>
        </section>

        <section className="bg-white dark:bg-[#0D1420] border border-[#DCE4EE] dark:border-[#1C2738] rounded-xl p-6 space-y-3">
          <p className="text-xs font-mono text-[#0369A1] dark:text-[#38BDF8]">03 · tests/ &amp; Accessibility</p>
          <h2 className="text-lg font-semibold text-[#0B1526] dark:text-[#F1F5FA]">
            Verification &amp; WCAG 2.1 AA
          </h2>
          <ul className="text-sm text-[#42546B] dark:text-[#9EB0C7] space-y-2 leading-relaxed">
            <li>Automated API &amp; UI suite via Vitest, Supertest, and React Testing Library plus offline Python pipeline tests with synthetic MRI fixtures.</li>
            <li>Semantic HTML landmarks, keyboard-navigable modal dialogs and tabs, visible focus rings, and aria-live diagnostic status updates.</li>
            <li>Tabular numerals (font-mono tabular-nums) across all class probabilities, coordinates, and latency measurements.</li>
            <li>Explicit clinical decision-support prototype boundaries maintained in both the persistent UI banner and diagnostic system prompt.</li>
          </ul>
        </section>
      </div>
    </div>
  );
};
