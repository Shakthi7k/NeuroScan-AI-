import React, { useMemo, useRef, useState } from "react";
import {
  Upload,
  Lock,
  Send,
  Sun,
  Moon,
  AlertCircle,
  ShieldCheck,
  Eye,
  FileText,
} from "lucide-react";
import type {
  AuthUser,
  ChatMessage,
  ScanAnalysis,
  ScanModality,
  ScanSequenceHint,
  TumorClass,
} from "../types";

const CLASS_DISPLAY: Record<TumorClass, string> = {
  glioma: "Glioma",
  meningioma: "Meningioma",
  pituitary: "Pituitary Adenoma",
  notumor: "No Tumor",
};

interface ScanWorkbenchProps {
  user: AuthUser | null;
  activeScan: ScanAnalysis | null;
  chatMessages: ChatMessage[];
  darkMode: boolean;
  onToggleDarkMode: () => void;
  onOpenAuth: () => void;
  onAnalyzeFile: (
    file: File,
    modality: ScanModality,
    notes: string,
    sequenceHint: ScanSequenceHint
  ) => Promise<void>;
  onSendChat: (scanId: string, message: string, notes: string) => Promise<void>;
  onTestRbacProbe?: (scanId: string) => Promise<string>;
}

export const ScanWorkbench: React.FC<ScanWorkbenchProps> = ({
  user,
  activeScan,
  chatMessages,
  darkMode,
  onToggleDarkMode,
  onOpenAuth,
  onAnalyzeFile,
  onSendChat,
  onTestRbacProbe,
}) => {
  const [modality, setModality] = useState<ScanModality>("brain_mri");
  const [sequenceHint, setSequenceHint] = useState<ScanSequenceHint>("auto_detect");
  const [clinicalNotes, setClinicalNotes] = useState("");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [localPreviewUrl, setLocalPreviewUrl] = useState<string | null>(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [analysisError, setAnalysisError] = useState<string | null>(null);

  const [viewMode, setViewMode] = useState<"gradcam" | "clahe" | "original">("gradcam");
  const [heatmapOpacity, setHeatmapOpacity] = useState(85);
  const [coords, setCoords] = useState<{ x: string; y: string } | null>(null);
  const [imgError, setImgError] = useState(false);

  const [chatInput, setChatInput] = useState("");
  const [chatSending, setChatSending] = useState(false);
  const [chatError, setChatError] = useState<string | null>(null);
  const [rbacProbeResult, setRbacProbeResult] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const brainMriTabRef = useRef<HTMLButtonElement>(null);
  const customScanTabRef = useRef<HTMLButtonElement>(null);
  const layerTabRefs = useRef<Record<"original" | "clahe" | "gradcam", HTMLButtonElement | null>>({
    original: null,
    clahe: null,
    gradcam: null,
  });

  const handleModalityTabKeyDown = (e: React.KeyboardEvent<HTMLButtonElement>) => {
    if (e.key === "ArrowLeft" || e.key === "ArrowRight" || e.key === "Home" || e.key === "End") {
      e.preventDefault();
      const nextModality: ScanModality =
        e.key === "Home"
          ? "brain_mri"
          : e.key === "End"
            ? "custom_scan"
            : modality === "brain_mri"
              ? "custom_scan"
              : "brain_mri";
      setModality(nextModality);
      (nextModality === "brain_mri" ? brainMriTabRef.current : customScanTabRef.current)?.focus();
    }
  };

  const handleLayerTabKeyDown = (e: React.KeyboardEvent<HTMLButtonElement>) => {
    if (!activeScan) return;
    const order = ["original", "clahe", "gradcam"] as const;
    const idx = order.indexOf(viewMode);
    let nextLayer: (typeof order)[number] | null = null;
    if (e.key === "ArrowRight") {
      nextLayer = order[(idx + 1) % order.length];
    } else if (e.key === "ArrowLeft") {
      nextLayer = order[(idx - 1 + order.length) % order.length];
    } else if (e.key === "Home") {
      nextLayer = order[0];
    } else if (e.key === "End") {
      nextLayer = order[order.length - 1];
    }
    if (nextLayer) {
      e.preventDefault();
      setViewMode(nextLayer);
      layerTabRefs.current[nextLayer]?.focus();
    }
  };

  const isDoctor = user?.role === "doctor";

  const sortedProbabilities = useMemo(() => {
    if (!activeScan || !activeScan.probabilities || typeof activeScan.probabilities !== "object") {
      return [];
    }
    return (Object.entries(activeScan.probabilities) as Array<[TumorClass, number]>).sort(
      (a, b) => b[1] - a[1]
    );
  }, [activeScan]);

  const handleFilePicked = (file: File | undefined) => {
    if (!file) return;
    setAnalysisError(null);
    setSelectedFile(file);
    setImgError(false);
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string") setLocalPreviewUrl(reader.result);
    };
    reader.readAsDataURL(file);
  };

  const handleRunAnalysis = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedFile) {
      setAnalysisError("Upload a PNG, JPEG, or WebP scan slice to run analysis.");
      return;
    }
    setAnalysisError(null);
    setAnalyzing(true);
    setImgError(false);
    try {
      await onAnalyzeFile(selectedFile, modality, clinicalNotes, sequenceHint);
      setViewMode("gradcam");
    } catch (err) {
      setAnalysisError(err instanceof Error ? err.message : "Scan analysis failed.");
    } finally {
      setAnalyzing(false);
    }
  };

  const handleSendChatSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeScan || !chatInput.trim()) return;
    const prompt = chatInput.trim();
    setChatInput("");
    setChatError(null);
    setChatSending(true);
    try {
      await onSendChat(activeScan.id, prompt, clinicalNotes);
    } catch (err) {
      setChatError(err instanceof Error ? err.message : "Failed to query diagnostic chat.");
    } finally {
      setChatSending(false);
    }
  };

  const handleQuickPrompt = async (prompt: string) => {
    if (!activeScan || !isDoctor || chatSending) return;
    setChatError(null);
    setChatSending(true);
    try {
      await onSendChat(activeScan.id, prompt, clinicalNotes);
    } catch (err) {
      setChatError(err instanceof Error ? err.message : "Failed to query diagnostic chat.");
    } finally {
      setChatSending(false);
    }
  };

  const handleProbe403 = async () => {
    if (!activeScan || !onTestRbacProbe) return;
    const result = await onTestRbacProbe(activeScan.id);
    setRbacProbeResult(result);
  };

  const handleMouseMoveViewport = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const nx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const ny = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    setCoords({ x: nx.toFixed(2), y: ny.toFixed(2) });
  };

  return (
    <div className="max-w-[1440px] mx-auto px-6 py-6 space-y-6">
      {/* Workbench Utility Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-[#DCE4EE] dark:border-[#1C2738]">
        <div>
          <h1 className="text-xl font-semibold text-[#0B1526] dark:text-[#F1F5FA]">
            Scan Analysis &amp; Clinical Decision Support Workbench
          </h1>
          <p className="text-xs font-mono text-[#52647A] dark:text-[#899CB5] mt-0.5">
            {activeScan
              ? `Case ${activeScan.id.slice(0, 8)} · ${activeScan.filename} · ${activeScan.inferenceMs} ms`
              : "Upload a patient Brain MRI or radiological slice to run dual-view calibration & Grad-CAM"}
          </p>
        </div>

        <div className="flex items-center gap-3">
          <button
            type="button"
            onClick={onToggleDarkMode}
            aria-pressed={darkMode}
            className="min-h-[40px] px-3.5 py-2 rounded-lg border border-[#CBD5E1] dark:border-[#293548] bg-white dark:bg-[#0D1420] text-xs font-medium text-[#0B1526] dark:text-[#F1F5FA] hover:bg-[#EEF2F7] dark:hover:bg-[#131D2D] inline-flex items-center gap-2 whitespace-nowrap shrink-0 transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600"
          >
            {darkMode ? (
              <>
                <Sun className="w-3.5 h-3.5 text-[#38BDF8]" aria-hidden="true" />
                <span>Light Clinical Mode</span>
              </>
            ) : (
              <>
                <Moon className="w-3.5 h-3.5 text-[#0284C7]" aria-hidden="true" />
                <span>Dark Reading Room</span>
              </>
            )}
          </button>
        </div>
      </div>

      {/* Main 3-Column Asymmetric Diagnostic Console */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* Column 1: Scan Acquisition & Sequence Context */}
        <section
          aria-labelledby="acquisition-heading"
          className="xl:col-span-3 bg-white dark:bg-[#0D1420] border border-[#DCE4EE] dark:border-[#1C2738] rounded-xl p-5 space-y-5"
        >
          <h2 id="acquisition-heading" className="text-sm font-semibold text-[#0B1526] dark:text-[#F1F5FA]">
            01. Scan Acquisition
          </h2>

          <form onSubmit={handleRunAnalysis} className="space-y-4">
            {/* Modality Selector */}
            <div>
              <span className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1.5">
                Imaging Modality
              </span>
              <div
                role="tablist"
                aria-label="Scan modality"
                className="grid grid-cols-2 gap-1 p-1 bg-[#EEF2F7] dark:bg-[#131D2D] rounded-lg"
              >
                <button
                  ref={brainMriTabRef}
                  type="button"
                  role="tab"
                  tabIndex={modality === "brain_mri" ? 0 : -1}
                  aria-selected={modality === "brain_mri"}
                  onKeyDown={handleModalityTabKeyDown}
                  onClick={() => setModality("brain_mri")}
                  className={`min-h-[38px] text-xs font-medium rounded-md transition-colors whitespace-nowrap focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600 ${
                    modality === "brain_mri"
                      ? "bg-white dark:bg-[#0D1420] text-[#0B1526] dark:text-white shadow-xs"
                      : "text-[#42546B] dark:text-[#9EB0C7]"
                  }`}
                >
                  Brain MRI
                </button>
                <button
                  ref={customScanTabRef}
                  type="button"
                  role="tab"
                  tabIndex={modality === "custom_scan" ? 0 : -1}
                  aria-selected={modality === "custom_scan"}
                  onKeyDown={handleModalityTabKeyDown}
                  onClick={() => setModality("custom_scan")}
                  className={`min-h-[38px] text-xs font-medium rounded-md transition-colors whitespace-nowrap focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600 ${
                    modality === "custom_scan"
                      ? "bg-white dark:bg-[#0D1420] text-[#0B1526] dark:text-white shadow-xs"
                      : "text-[#42546B] dark:text-[#9EB0C7]"
                  }`}
                >
                  Custom / X-Ray
                </button>
              </div>
            </div>

            {/* Sequence / Plane Calibration Hint */}
            <div>
              <label
                htmlFor="sequence-hint-select"
                className="block text-xs font-medium text-[#42546B] dark:text-[#9EB0C7] mb-1.5"
              >
                MRI Sequence / Plane Context
              </label>
              <select
                id="sequence-hint-select"
                value={sequenceHint}
                onChange={(e) => setSequenceHint(e.target.value as ScanSequenceHint)}
                className="w-full min-h-[40px] px-3 py-2 text-xs rounded-lg border border-[#CBD5E1] dark:border-[#293548] bg-white dark:bg-[#070B12] text-[#0B1526] dark:text-[#F1F5FA] focus-visible:outline-2 focus-visible:outline-sky-600"
              >
                <option value="auto_detect">Auto-Detect Sequence &amp; Plane</option>
                <option value="t1_ce_axial">T1-Weighted Contrast (Axial)</option>
                <option value="t1_ce_sellar">T1-Weighted Sellar (Sagittal / Coronal)</option>
                <option value="t2_flair">T2 / FLAIR Parenchymal Series</option>
              </select>
            </div>

            {/* File Upload Zone */}
            <div>
              <label
                htmlFor="scan-upload-input"
                className="block text-xs font-medium text-[#42546B] dark:text-[#9EB0C7] mb-1.5"
              >
                Upload Scan Image (PNG, JPEG, WebP · max 10 MB)
              </label>
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => {
                  e.preventDefault();
                  handleFilePicked(e.dataTransfer.files?.[0]);
                }}
                aria-label="Drop scan slice or click to browse file"
                className="w-full flex flex-col items-center justify-center gap-2 p-5 rounded-lg border border-dashed border-[#CBD5E1] dark:border-[#293548] bg-[#F6F8FB] dark:bg-[#070B12] hover:border-[#0284C7] dark:hover:border-[#38BDF8] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#0284C7] cursor-pointer text-center transition-colors"
              >
                <Upload className="w-5 h-5 text-[#0284C7] dark:text-[#38BDF8]" aria-hidden="true" />
                <span className="text-xs font-medium text-[#0B1526] dark:text-[#F1F5FA] truncate max-w-full">
                  {selectedFile ? selectedFile.name : "Drop scan slice or click to browse"}
                </span>
                <span className="text-[11px] text-[#52647A] dark:text-[#899CB5]">
                  EXIF metadata stripped automatically on upload
                </span>
              </button>
              <input
                ref={fileInputRef}
                id="scan-upload-input"
                type="file"
                accept="image/png,image/jpeg,image/webp"
                onChange={(e) => handleFilePicked(e.target.files?.[0])}
                className="sr-only"
              />
            </div>

            {/* Clinical Notes */}
            <div>
              <label
                htmlFor="clinical-notes-input"
                className="block text-xs font-medium text-[#42546B] dark:text-[#9EB0C7] mb-1.5"
              >
                Optional Clinical Notes (De-identified)
              </label>
              <textarea
                id="clinical-notes-input"
                rows={3}
                value={clinicalNotes}
                onChange={(e) => setClinicalNotes(e.target.value)}
                placeholder="e.g. 54yo presenting with focal seizures, T1+C axial slice..."
                className="w-full px-3 py-2 text-xs rounded-lg border border-[#CBD5E1] dark:border-[#293548] bg-white dark:bg-[#070B12] text-[#0B1526] dark:text-[#F1F5FA] focus-visible:outline-2 focus-visible:outline-sky-600"
              />
            </div>

            {analysisError && (
              <div
                role="alert"
                className="p-2.5 rounded-lg bg-rose-50 dark:bg-rose-950/50 border border-rose-200 dark:border-rose-800 text-xs text-rose-800 dark:text-rose-200 flex items-start gap-2"
              >
                <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
                <span>{analysisError}</span>
              </div>
            )}

            <button
              type="submit"
              disabled={analyzing}
              className="w-full min-h-[44px] py-2.5 px-4 rounded-lg bg-[#0284C7] hover:bg-[#0369A1] text-white text-sm font-medium transition-colors disabled:opacity-60 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600"
            >
              {analyzing ? "Running Dual-View Inference..." : "Analyze Scan"}
            </button>
          </form>

          <div className="pt-4 border-t border-[#DCE4EE] dark:border-[#1C2738] space-y-1.5">
            <h3 className="text-xs font-medium text-[#0B1526] dark:text-[#F1F5FA]">
              Calibration &amp; Benchmark Grounding
            </h3>
            <p className="text-[11px] text-[#52647A] dark:text-[#899CB5] leading-relaxed">
              Preprocessing applies cranial contour cropping, 1st–99th percentile intensity windowing, and 8×8 CLAHE normalization aligned with BraTS, Figshare/Cheng, Kaggle 7k, TCGA, and Br35H neuroimaging criteria.
            </p>
          </div>
        </section>

        {/* Column 2: Primary Inspection Viewport + Confidence & Grad-CAM Metrics */}
        <section
          aria-labelledby="viewport-heading"
          className="xl:col-span-5 bg-white dark:bg-[#0D1420] border border-[#DCE4EE] dark:border-[#1C2738] rounded-xl p-5 space-y-5"
        >
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 id="viewport-heading" className="text-sm font-semibold text-[#0B1526] dark:text-[#F1F5FA]">
              02. Radiological Viewport &amp; Grad-CAM
            </h2>

            {/* Layer Toggle Switch */}
            <div
              role="tablist"
              aria-label="Scan visualization layer"
              className="flex items-center gap-1 p-1 bg-[#EEF2F7] dark:bg-[#131D2D] rounded-lg"
            >
              {(
                [
                  { id: "original", label: "Original" },
                  { id: "clahe", label: "CLAHE" },
                  { id: "gradcam", label: "Grad-CAM" },
                ] as const
              ).map((tab) => (
                <button
                  key={tab.id}
                  ref={(el) => {
                    layerTabRefs.current[tab.id] = el;
                  }}
                  type="button"
                  role="tab"
                  tabIndex={
                    (!activeScan && tab.id === "original") || (activeScan && viewMode === tab.id)
                      ? 0
                      : -1
                  }
                  aria-selected={viewMode === tab.id}
                  aria-controls="radiological-viewport-stage"
                  disabled={!activeScan && tab.id !== "original"}
                  onKeyDown={handleLayerTabKeyDown}
                  onClick={() => setViewMode(tab.id)}
                  className={`min-h-[36px] px-3 text-xs font-medium rounded-md transition-colors whitespace-nowrap disabled:opacity-40 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600 ${
                    viewMode === tab.id
                      ? "bg-white dark:bg-[#0D1420] text-[#0B1526] dark:text-white shadow-xs"
                      : "text-[#42546B] dark:text-[#9EB0C7] hover:text-[#0B1526] dark:hover:text-white"
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>
          </div>

          {/* Scan Image Stage */}
          {/* oxlint-disable-next-line jsx-a11y/no-noninteractive-element-interactions */}
          <section
            id="radiological-viewport-stage"
            aria-label="Radiological scan inspection viewport"
            onMouseMove={handleMouseMoveViewport}
            onMouseLeave={() => setCoords(null)}
            className="relative aspect-square w-full max-h-[420px] mx-auto rounded-lg overflow-hidden bg-[#04070D] border border-[#1C2738] cursor-crosshair flex items-center justify-center"
          >
            {/* Subtle PACS fiducial corner reticles */}
            <div aria-hidden="true" className="pointer-events-none absolute top-2.5 left-2.5 w-3 h-3 border-t border-l border-[#38BDF8]/40 z-10" />
            <div aria-hidden="true" className="pointer-events-none absolute top-2.5 right-2.5 w-3 h-3 border-t border-r border-[#38BDF8]/40 z-10" />
            <div aria-hidden="true" className="pointer-events-none absolute bottom-2.5 left-2.5 w-3 h-3 border-b border-l border-[#38BDF8]/40 z-10" />
            {activeScan && !imgError ? (
              <>
                {viewMode === "original" && (
                  <img
                    src={activeScan.originalImageDataUrl}
                    alt={`Original cranial cropped ${activeScan.modality} scan (${activeScan.filename})`}
                    referrerPolicy="no-referrer"
                    onError={() => setImgError(true)}
                    className="w-full h-full object-contain"
                  />
                )}
                {viewMode === "clahe" && (
                  <img
                    src={activeScan.claheImageDataUrl}
                    alt={`CLAHE contrast-normalized ${activeScan.modality} scan showing cranial parenchyma`}
                    referrerPolicy="no-referrer"
                    onError={() => setImgError(true)}
                    className="w-full h-full object-contain"
                  />
                )}
                {viewMode === "gradcam" && (
                  <div className="relative w-full h-full flex items-center justify-center">
                    <img
                      src={activeScan.claheImageDataUrl}
                      alt={`CLAHE base scan underneath Grad-CAM heatmap for ${activeScan.predictedClass}`}
                      referrerPolicy="no-referrer"
                      onError={() => setImgError(true)}
                      className="w-full h-full object-contain"
                    />
                    <img
                      src={activeScan.gradcamImageDataUrl}
                      alt={`Grad-CAM explainability heatmap highlighting ${activeScan.gradcamSummary.dominant_region}`}
                      referrerPolicy="no-referrer"
                      style={{ opacity: heatmapOpacity / 100 }}
                      className="absolute inset-0 w-full h-full object-contain transition-opacity duration-150"
                    />
                  </div>
                )}

                {coords && (
                  <div className="absolute top-3 left-3 px-2.5 py-1 rounded bg-slate-950/85 text-[11px] font-mono text-slate-100 pointer-events-none tabular-nums">
                    x: {coords.x} · y: {coords.y}
                  </div>
                )}

                <div className="absolute bottom-3 right-3 px-2.5 py-1 rounded bg-slate-950/85 text-[11px] font-mono text-slate-100 pointer-events-none">
                  {viewMode === "gradcam"
                    ? "Grad-CAM Jet Overlay"
                    : viewMode === "clahe"
                      ? "Percentile CLAHE 8×8"
                      : "Cropped Original"}
                </div>
              </>
            ) : localPreviewUrl && !imgError ? (
              <img
                src={localPreviewUrl}
                alt="Selected scan awaiting inference"
                referrerPolicy="no-referrer"
                onError={() => setImgError(true)}
                className="w-full h-full object-contain"
              />
            ) : (
              <div className="p-8 text-center space-y-2">
                <Eye className="w-8 h-8 text-slate-600 mx-auto" aria-hidden="true" />
                <p className="text-sm font-medium text-slate-300">
                  No scan loaded
                </p>
                <p className="text-xs text-slate-400 max-w-xs mx-auto">
                  Upload a Brain MRI or radiological slice in Scan Acquisition to inspect percentile-windowed CLAHE contrast normalization and Grad-CAM lesion localization.
                </p>
              </div>
            )}
          </section>

          {/* Opacity Slider & Colorbar when Grad-CAM is active */}
          {activeScan && viewMode === "gradcam" && (
            <div className="flex flex-wrap items-center justify-between gap-4 pt-1">
              <label htmlFor="heatmap-opacity" className="flex items-center gap-3 text-xs font-medium text-slate-700 dark:text-slate-300">
                <span>Heatmap Opacity</span>
                <input
                  id="heatmap-opacity"
                  type="range"
                  min={0}
                  max={100}
                  value={heatmapOpacity}
                  aria-valuetext={`${heatmapOpacity}%`}
                  onChange={(e) => setHeatmapOpacity(Number(e.target.value))}
                  className="w-28 accent-sky-600"
                />
                <span className="font-mono tabular-nums w-9 text-right">{heatmapOpacity}%</span>
              </label>

              <div className="flex items-center gap-2 text-[11px] font-mono text-slate-600 dark:text-slate-400">
                <span>0.0 Low</span>
                <div
                  aria-hidden="true"
                  className="w-24 h-2.5 rounded-sm bg-gradient-to-r from-blue-600 via-cyan-400 via-yellow-400 to-red-600"
                />
                <span>1.0 Peak</span>
              </div>
            </div>
          )}

          {/* Classification Results & Confidence Bars */}
          <div aria-live="polite" className="pt-4 border-t border-[#DCE4EE] dark:border-[#1C2738] space-y-4">
            {analyzing ? (
              <div className="py-4 text-xs font-mono text-[#0369A1] dark:text-[#38BDF8]">
                Executing cranial contour crop, percentile CLAHE normalization, dual-view classification, and Grad-CAM saliency mapping...
              </div>
            ) : activeScan ? (
              <>
                <div className="flex items-baseline justify-between gap-4">
                  <div>
                    <p className="text-xs font-mono text-[#52647A] dark:text-[#899CB5]">
                      Top Predicted Class
                    </p>
                    <p className="text-2xl font-bold text-[#0B1526] dark:text-[#F1F5FA] mt-0.5">
                      {CLASS_DISPLAY[activeScan.predictedClass]}
                    </p>
                  </div>
                  <div className="text-right">
                    <p className="text-xs font-mono text-[#52647A] dark:text-[#899CB5]">
                      Calibrated Confidence
                    </p>
                    <p className="text-2xl font-mono font-bold tabular-nums text-[#0284C7] dark:text-[#38BDF8] mt-0.5">
                      {((activeScan.confidence ?? 0) * 100).toFixed(1)}%
                    </p>
                  </div>
                </div>

                {/* All 4 Class Probability Bars */}
                <div className="space-y-2.5">
                  {sortedProbabilities.map(([cls, prob]) => {
                    const pct = Math.round(prob * 1000) / 10;
                    const isTop = cls === activeScan.predictedClass;
                    return (
                      <div key={cls} className="space-y-1">
                        <div className="flex items-center justify-between text-xs">
                          <span className={isTop ? "font-semibold text-[#0B1526] dark:text-white" : "text-[#42546B] dark:text-[#9EB0C7]"}>
                            {CLASS_DISPLAY[cls] ?? cls}
                          </span>
                          <span className="font-mono tabular-nums text-[#0B1526] dark:text-[#F1F5FA]">
                            {pct.toFixed(1)}%
                          </span>
                        </div>
                        <div className="h-2 w-full rounded-full bg-[#EEF2F7] dark:bg-[#131D2D] overflow-hidden">
                          <div
                            style={{ width: `${Math.max(2, pct)}%` }}
                            className={`h-full rounded-full transition-all duration-300 ${
                              isTop ? "bg-[#0284C7] dark:bg-[#38BDF8]" : "bg-[#94A3B8] dark:bg-[#475569]"
                            }`}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>

                {/* Structured Grad-CAM & Radiological Compartment Summary */}
                <div className="pt-3 border-t border-[#DCE4EE] dark:border-[#1C2738] space-y-2">
                  <p className="text-xs font-medium text-[#0B1526] dark:text-[#F1F5FA]">
                    Grad-CAM &amp; Morphological Findings
                  </p>
                  <p className="text-xs text-[#42546B] dark:text-[#CBD5E1] leading-relaxed">
                    {activeScan.gradcamSummary?.summary_text ?? "Localization summary unavailable."}
                  </p>
                  {activeScan.gradcamSummary?.anatomic_compartment && (
                    <p className="text-xs text-[#0B1526] dark:text-[#E2E8F0]">
                      Compartment: <span className="font-medium">{activeScan.gradcamSummary.anatomic_compartment}</span>
                      {activeScan.gradcamSummary.radiologic_features &&
                        activeScan.gradcamSummary.radiologic_features.length > 0 && (
                          <span> · Features: {activeScan.gradcamSummary.radiologic_features.join(", ")}</span>
                        )}
                    </p>
                  )}
                  {activeScan.gradcamSummary?.calibration_note && (
                    <p className="text-xs text-[#52647A] dark:text-[#899CB5] leading-relaxed">
                      {activeScan.gradcamSummary.calibration_note}
                    </p>
                  )}
                  <p className="text-[11px] font-mono text-[#52647A] dark:text-[#899CB5] tabular-nums">
                    Peak Activation: {(activeScan.gradcamSummary?.peak_activation ?? 0).toFixed(2)} · High-Salience Area: {(activeScan.gradcamSummary?.high_salience_coverage_pct ?? 0).toFixed(1)}%
                  </p>
                </div>
              </>
            ) : (
              <p className="text-xs text-[#52647A] dark:text-[#899CB5]">
                Classification probabilities, anatomical compartment findings, and Grad-CAM coordinates will appear here after scan analysis.
              </p>
            )}
          </div>
        </section>

        {/* Column 3: Doctor-Only Diagnostic Chat (Side-by-Side) */}
        <section
          aria-labelledby="cds-chat-heading"
          className="xl:col-span-4 bg-white dark:bg-[#0D1420] border border-[#DCE4EE] dark:border-[#1C2738] rounded-xl p-5 flex flex-col min-h-[540px] max-h-[760px]"
        >
          <div className="flex items-center justify-between gap-3 pb-3 border-b border-[#DCE4EE] dark:border-[#1C2738]">
            <h2 id="cds-chat-heading" className="text-sm font-semibold text-[#0B1526] dark:text-[#F1F5FA]">
              03. Doctor-Only Diagnostic Chat
            </h2>
            {isDoctor ? (
              <span className="text-[11px] font-mono text-emerald-700 dark:text-emerald-400 inline-flex items-center gap-1">
                <ShieldCheck className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Verified Doctor</span>
              </span>
            ) : (
              <span className="text-[11px] font-mono text-rose-700 dark:text-rose-400 inline-flex items-center gap-1">
                <Lock className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Restricted (403)</span>
              </span>
            )}
          </div>

          {!isDoctor ? (
            <div className="flex-1 flex flex-col justify-center items-center text-center p-6 space-y-4">
              <div className="w-12 h-12 rounded-lg bg-[#EEF2F7] dark:bg-[#131D2D] flex items-center justify-center">
                <Lock className="w-6 h-6 text-[#42546B] dark:text-[#9EB0C7]" aria-hidden="true" />
              </div>
              <div className="space-y-2 max-w-sm">
                <h3 className="text-base font-semibold text-[#0B1526] dark:text-[#F1F5FA]">
                  Clinician Verification Required
                </h3>
                <p className="text-xs text-[#42546B] dark:text-[#9EB0C7] leading-relaxed">
                  {user
                    ? `Signed in as ${user.fullName} (role: ${user.role}). Standard and unverified accounts are blocked by server-side RBAC from accessing the scan-grounded diagnostic chat.`
                    : "Generic AI chatbots are unsafe for clinical workflows. Sign in with a verified clinician (doctor) role to unlock scan-grounded RAG decision support."}
                </p>
              </div>

              <div className="flex flex-col w-full max-w-xs gap-2.5">
                <button
                  type="button"
                  onClick={onOpenAuth}
                  className="min-h-[44px] px-4 py-2.5 rounded-lg bg-[#0284C7] hover:bg-[#0369A1] text-white text-xs font-medium transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600"
                >
                  {user ? "Switch to Verified Doctor Account" : "Sign In / Register as Doctor"}
                </button>

                {user && activeScan && onTestRbacProbe && (
                  <button
                    type="button"
                    onClick={() => void handleProbe403()}
                    className="min-h-[40px] px-4 py-2 rounded-lg border border-[#CBD5E1] dark:border-[#293548] text-xs font-medium text-[#0B1526] dark:text-[#F1F5FA] hover:bg-[#EEF2F7] dark:hover:bg-[#131D2D] transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600"
                  >
                    Test Server 403 RBAC Enforcement
                  </button>
                )}
              </div>

              {rbacProbeResult && (
                <output className="block w-full p-3 rounded-lg bg-rose-50 dark:bg-rose-950/50 border border-rose-200 dark:border-rose-800 text-left text-[11px] font-mono text-rose-900 dark:text-rose-200">
                  {rbacProbeResult}
                </output>
              )}
            </div>
          ) : (
            <>
              <div className="py-2.5 border-b border-[#EEF2F7] dark:border-[#1C2738] text-[11px] font-mono text-[#52647A] dark:text-[#899CB5]">
                {activeScan
                  ? `Context: ${CLASS_DISPLAY[activeScan.predictedClass]} (${((activeScan.confidence ?? 0) * 100).toFixed(1)}%) · ${activeScan.gradcamSummary?.laterality ?? "central axis"}`
                  : "Analyze a scan first to bind prediction and Grad-CAM context to this thread."}
              </div>

              <div
                aria-live="polite"
                className="flex-1 overflow-y-auto py-4 space-y-4 pr-1"
              >
                {chatMessages.length === 0 ? (
                  <div className="space-y-3 text-xs text-[#52647A] dark:text-[#899CB5]">
                    <p className="leading-relaxed">
                      Ask a clinical question grounded in the scan&apos;s classification, Grad-CAM coordinates, and BraTS / Figshare / WHO CNS5 / ACR reference guidelines.
                    </p>
                    {activeScan && (
                      <div className="space-y-1.5 pt-2">
                        <p className="text-[11px] font-medium text-[#42546B] dark:text-[#9EB0C7]">
                          Suggested Clinician Queries
                        </p>
                        {[
                          "Summarize key differential diagnoses and Grad-CAM anatomical correlation.",
                          "Which confirmatory MRI sequences and lab workup are indicated next?",
                          "Assess potential mass effect or physiologic enhancement artifact risk.",
                        ].map((prompt) => (
                          <button
                            key={prompt}
                            type="button"
                            disabled={chatSending}
                            onClick={() => void handleQuickPrompt(prompt)}
                            className="w-full text-left px-3 py-2 rounded-lg border border-[#DCE4EE] dark:border-[#1C2738] bg-[#F6F8FB] dark:bg-[#070B12] hover:bg-[#EEF2F7] dark:hover:bg-[#131D2D] text-xs text-[#0B1526] dark:text-[#F1F5FA] transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600"
                          >
                            {prompt}
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                ) : (
                  chatMessages.map((msg) => (
                    <div
                      key={msg.id}
                      className={`p-3.5 rounded-lg text-xs leading-relaxed space-y-2 ${
                        msg.role === "user"
                          ? "bg-sky-50/90 dark:bg-sky-950/35 border border-sky-200/80 dark:border-sky-900/70 text-[#0B1526] dark:text-[#F1F5FA] ml-6"
                          : "bg-[#F6F8FB] dark:bg-[#070B12] border border-[#DCE4EE] dark:border-[#1C2738] text-[#0B1526] dark:text-[#E2E8F0] mr-2"
                      }`}
                    >
                      <div className="font-mono text-[11px] text-[#52647A] dark:text-[#899CB5]">
                        {msg.role === "user" ? user.fullName : "NeuroScan CDS"}
                      </div>
                      <div className="whitespace-pre-wrap">{msg.content}</div>
                      {msg.citations && msg.citations.length > 0 && (
                        <div className="pt-2 border-t border-[#DCE4EE]/80 dark:border-[#1C2738] space-y-1">
                          <div className="text-[10px] font-mono text-[#52647A] dark:text-[#899CB5] flex items-center gap-1">
                            <FileText className="w-3 h-3" aria-hidden="true" />
                            <span>RAG Clinical References</span>
                          </div>
                          {msg.citations.map((c) => (
                            <div key={c.id} className="text-[11px] text-[#42546B] dark:text-[#9EB0C7]">
                              <span className="font-mono text-[#0369A1] dark:text-[#38BDF8]">[{c.id}]</span>{" "}
                              {c.title} — {c.source}
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  ))
                )}
              </div>

              {chatError && (
                <div
                  role="alert"
                  className="mb-3 p-2.5 rounded-lg bg-rose-50 dark:bg-rose-950/50 border border-rose-200 dark:border-rose-800 text-xs text-rose-800 dark:text-rose-200"
                >
                  {chatError}
                </div>
              )}

              <form onSubmit={handleSendChatSubmit} className="pt-3 border-t border-[#DCE4EE] dark:border-[#1C2738] flex gap-2">
                <label htmlFor="doctor-chat-input" className="sr-only">
                  Ask diagnostic decision support question
                </label>
                <input
                  id="doctor-chat-input"
                  type="text"
                  disabled={!activeScan || chatSending}
                  value={chatInput}
                  onChange={(e) => setChatInput(e.target.value)}
                  placeholder={
                    activeScan
                      ? "Ask about differentials, sequences, or localization..."
                      : "Analyze a scan first..."
                  }
                  className="flex-1 min-h-[42px] px-3 py-2 text-xs rounded-lg border border-[#CBD5E1] dark:border-[#293548] bg-white dark:bg-[#070B12] text-[#0B1526] dark:text-[#F1F5FA] disabled:opacity-50 focus-visible:outline-2 focus-visible:outline-sky-600"
                />
                <button
                  type="submit"
                  disabled={!activeScan || chatSending || !chatInput.trim()}
                  aria-label="Send diagnostic question"
                  className="min-h-[42px] px-3.5 rounded-lg bg-[#0284C7] hover:bg-[#0369A1] text-white inline-flex items-center justify-center transition-colors disabled:opacity-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600"
                >
                  <Send className="w-4 h-4" aria-hidden="true" />
                </button>
              </form>
            </>
          )}
        </section>
      </div>
    </div>
  );
};
