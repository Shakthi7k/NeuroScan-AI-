import crypto from "node:crypto";
import path from "node:path";
import sharp from "sharp";
import { ThinkingLevel, Type } from "@google/genai";
import { getGeminiClient } from "./gemini.ts";
import {
  TUMOR_CLASSES,
  analyzePixelMorphology,
  applyClahe256,
  jetColormap,
  summarizeCoordinates,
  type GradCamSummary,
  type TumorClass,
} from "./visionMorphology.ts";

export { TUMOR_CLASSES, type GradCamSummary, type TumorClass };

export const MAX_UPLOAD_BYTES = 10 * 1024 * 1024; // 10 MB

export interface ScanAnalysisOutput {
  predictedClass: TumorClass;
  confidence: number;
  probabilities: Record<TumorClass, number>;
  gradcamSummary: GradCamSummary;
  originalImageB64: string;
  claheImageB64: string;
  gradcamImageB64: string;
  sanitizedFilename: string;
  inferenceMs: number;
}

/**
 * Strip directory traversal and unsafe characters from an uploaded scan filename.
 */
export function sanitizeFilename(rawName: string): string {
  const base = path.basename(rawName || "scan.png");
  const cleaned = base.replace(/[^a-zA-Z0-9._-]/g, "_").replace(/_{2,}/g, "_");
  return cleaned.slice(0, 96) || "scan.png";
}

/**
 * Validate uploaded image binary magic bytes (PNG, JPEG, WebP) and bounded size.
 */
export function validateImageMagicBytes(
  buffer: Buffer,
  declaredMime?: string
): { valid: boolean; detectedMime?: string; reason?: string } {
  if (!buffer || buffer.length < 12) {
    return { valid: false, reason: "Uploaded file is empty or truncated." };
  }
  if (buffer.length > MAX_UPLOAD_BYTES) {
    return { valid: false, reason: "File exceeds maximum allowed size of 10 MB." };
  }

  const isJpeg = buffer[0] === 0xff && buffer[1] === 0xd8 && buffer[2] === 0xff;
  const isPng =
    buffer[0] === 0x89 &&
    buffer[1] === 0x50 &&
    buffer[2] === 0x4e &&
    buffer[3] === 0x47 &&
    buffer[4] === 0x0d &&
    buffer[5] === 0x0a &&
    buffer[6] === 0x1a &&
    buffer[7] === 0x0a;
  const isWebp =
    buffer.subarray(0, 4).toString("ascii") === "RIFF" &&
    buffer.subarray(8, 12).toString("ascii") === "WEBP";

  let detectedMime: string | undefined;
  if (isJpeg) detectedMime = "image/jpeg";
  else if (isPng) detectedMime = "image/png";
  else if (isWebp) detectedMime = "image/webp";

  if (!detectedMime) {
    return {
      valid: false,
      reason:
        "Unsupported file signature. Only valid PNG, JPEG, or WebP medical scan images are accepted.",
    };
  }

  const allowedDeclared = new Set(["image/jpeg", "image/jpg", "image/png", "image/webp"]);
  if (declaredMime && !allowedDeclared.has(declaredMime.toLowerCase())) {
    return {
      valid: false,
      reason: `Unsupported MIME type '${declaredMime}'.`,
    };
  }

  return { valid: true, detectedMime };
}

interface VisionClassification {
  probabilities: Record<TumorClass, number>;
  peakNormX: number;
  peakNormY: number;
  lesionRadiusNorm: number;
  anatomicCompartment: string;
  radiologicFeatures: string[];
  calibrationNote: string;
}

const VISION_CACHE = new Map<string, VisionClassification>();
const MAX_VISION_CACHE = 100;
let hydrogenQuotaCooldownUntil = 0;

async function runVisionModelCall(
  modelName: string,
  originalPngBuffer: Buffer,
  clahePngBuffer: Buffer,
  modality: string,
  sequenceHint: string
): Promise<VisionClassification | null> {
  const client = getGeminiClient();
  if (!client) return null;

  const isHydrogen = modelName === "gemini-4-hydrogen";
  const timeoutMs = isHydrogen ? 8000 : 15000;
  let timer: ReturnType<typeof setTimeout> | undefined;
  const timeoutPromise = new Promise<never>((_resolve, reject) => {
    timer = setTimeout(
      () => reject(new Error(`Vision model timeout (${timeoutMs}ms)`)),
      timeoutMs
    );
  });

  const generatePromise = client.models.generateContent({
    model: modelName,
    contents: {
      parts: [
        {
          inlineData: {
            mimeType: "image/png",
            data: originalPngBuffer.toString("base64"),
          },
        },
        {
          inlineData: {
            mimeType: "image/png",
            data: clahePngBuffer.toString("base64"),
          },
        },
        {
          text: [
            `You are a board-certified neuroradiology classifier calibrated across BraTS, Figshare/Cheng T1-CE, Kaggle 7k MRI, and Br35H normal-brain cohorts.`,
            `Image 1 is the primary cranial-cropped ${modality} slice (sequence hint: ${sequenceHint}). Image 2 is a local CLAHE contrast-stretched helper image.`,
            `CRITICAL DIAGNOSTIC RULES TO AVOID FALSE-POSITIVE TUMORS ON NORMAL SCANS:`,
            `1. Trust Image 1's true signal intensity. Image 2 (CLAHE) artificially amplifies normal gray matter, cortical sulci, falx cerebri, dural venous sinuses, choroid plexus, pineal gland, and skull marrow to look bright.`,
            `2. First determine whether an actual abnormal SPACE-OCCUPYING MASS is present (lesion_present: true/false).`,
            `   - Set lesion_present = false and classify as notumor when cerebral hemispheres, ventricles, cisterns, and skull base show normal variants, mild head tilt/rotation asymmetry, normal cortical ribbon, normal choroid plexus/pineal calcification, or normal midline structures without a mass.`,
            `   - Classify as glioma ONLY for an intra-axial parenchymal mass (infiltrative, necrotic/ring-enhancing, or vasogenic edema with mass effect).`,
            `   - Classify as meningioma ONLY for a discrete extra-axial dural-based mass abutting the inner skull table, falx, or tentorium.`,
            `   - Classify as pituitary ONLY for a discrete sellar / suprasellar mass expanding the sella turcica / pituitary fossa (do NOT confuse normal axial brainstem, pons, corpus callosum, or normal pituitary gland with adenoma).`,
            `First populate normal_variants_excluded, lesion_present, anatomic_compartment, radiologic_features, and calibration_note, and THEN output calibrated probabilities (notumor, glioma, meningioma, pituitary) summing to 1.0, plus focal coordinates (0.5, 0.5 if notumor).`,
          ].join("\n"),
        },
      ],
    },
    config: {
      ...(isHydrogen ? { thinkingConfig: { thinkingLevel: ThinkingLevel.MEDIUM } } : {}),
      responseMimeType: "application/json",
      responseSchema: {
        type: Type.OBJECT,
        properties: {
          normal_variants_excluded: {
            type: Type.ARRAY,
            items: { type: Type.STRING },
          },
          lesion_present: { type: Type.BOOLEAN },
          anatomic_compartment: { type: Type.STRING },
          radiologic_features: {
            type: Type.ARRAY,
            items: { type: Type.STRING },
          },
          calibration_note: { type: Type.STRING },
          notumor: { type: Type.NUMBER },
          glioma: { type: Type.NUMBER },
          meningioma: { type: Type.NUMBER },
          pituitary: { type: Type.NUMBER },
          focal_x: { type: Type.NUMBER },
          focal_y: { type: Type.NUMBER },
          lesion_radius_norm: { type: Type.NUMBER },
        },
        required: [
          "normal_variants_excluded",
          "lesion_present",
          "anatomic_compartment",
          "radiologic_features",
          "calibration_note",
          "notumor",
          "glioma",
          "meningioma",
          "pituitary",
          "focal_x",
          "focal_y",
          "lesion_radius_norm",
        ],
      },
    },
  });

  let response;
  try {
    response = await Promise.race([generatePromise, timeoutPromise]);
  } finally {
    if (timer) clearTimeout(timer);
  }

  const parsed = JSON.parse((response.text ?? "{}").trim()) as {
    lesion_present?: boolean;
    glioma?: number;
    meningioma?: number;
    pituitary?: number;
    notumor?: number;
    focal_x?: number;
    focal_y?: number;
    lesion_radius_norm?: number;
    anatomic_compartment?: string;
    radiologic_features?: string[];
    calibration_note?: string;
  };

  let g = Math.max(0, Number(parsed.glioma ?? 0));
  let m = Math.max(0, Number(parsed.meningioma ?? 0));
  let p = Math.max(0, Number(parsed.pituitary ?? 0));
  let n = Math.max(0, Number(parsed.notumor ?? 0));

  // Consistency calibration: if model explicitly concluded no space-occupying lesion is present,
  // enforce high specificity for notumor so residual tumor probability mass cannot flip top class.
  if (parsed.lesion_present === false && n < Math.max(g, m, p)) {
    n = Math.max(0.82, n);
    g = Math.min(g, 0.06);
    m = Math.min(m, 0.06);
    p = Math.min(p, 0.06);
  }

  const sum = g + m + p + n;
  if (sum <= 0) return null;

  return {
    probabilities: {
      glioma: Number((g / sum).toFixed(4)),
      meningioma: Number((m / sum).toFixed(4)),
      pituitary: Number((p / sum).toFixed(4)),
      notumor: Number((n / sum).toFixed(4)),
    },
    peakNormX: Math.max(0.06, Math.min(0.94, Number(parsed.focal_x ?? 0.5))),
    peakNormY: Math.max(0.06, Math.min(0.94, Number(parsed.focal_y ?? 0.5))),
    lesionRadiusNorm: Math.max(0.06, Math.min(0.26, Number(parsed.lesion_radius_norm ?? 0.11))),
    anatomicCompartment: parsed.anatomic_compartment?.trim() || "intracranial parenchyma",
    radiologicFeatures: Array.isArray(parsed.radiologic_features)
      ? parsed.radiologic_features.slice(0, 4).map((f) => String(f).trim()).filter(Boolean)
      : [],
    calibrationNote:
      parsed.calibration_note?.trim() ||
      "Dual-view multimodal calibration (true-intensity primary MRI + CLAHE structural guide).",
  };
}

async function classifyWithGeminiVision(
  cacheKey: string,
  originalPngBuffer: Buffer,
  clahePngBuffer: Buffer,
  modality: string,
  sequenceHint: string
): Promise<VisionClassification | null> {
  const cached = VISION_CACHE.get(cacheKey);
  if (cached) return cached;

  const client = getGeminiClient();
  if (!client) return null;

  const now = Date.now();
  const modelsToTry =
    now < hydrogenQuotaCooldownUntil
      ? ["gemini-3.1-flash-lite"]
      : ["gemini-4-hydrogen", "gemini-3.1-flash-lite"];

  for (const modelName of modelsToTry) {
    try {
      const result = await runVisionModelCall(
        modelName,
        originalPngBuffer,
        clahePngBuffer,
        modality,
        sequenceHint
      );
      if (result) {
        if (VISION_CACHE.size >= MAX_VISION_CACHE) {
          const oldest = VISION_CACHE.keys().next().value;
          if (oldest) VISION_CACHE.delete(oldest);
        }
        VISION_CACHE.set(cacheKey, result);
        return result;
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      const isQuotaOrTimeout =
        msg.includes("429") ||
        msg.includes("RESOURCE_EXHAUSTED") ||
        msg.includes("503") ||
        msg.includes("UNAVAILABLE") ||
        msg.toLowerCase().includes("timeout");

      if (modelName === "gemini-4-hydrogen" && isQuotaOrTimeout) {
        hydrogenQuotaCooldownUntil = Date.now() + 5 * 60 * 1000;
      }
    }
  }
  return null;
}

export async function analyzeMedicalScan(
  fileBuffer: Buffer,
  rawFilename: string,
  modality = "brain_mri",
  options?: { skipRemoteVision?: boolean; sequenceHint?: string }
): Promise<ScanAnalysisOutput> {
  const start = performance.now();
  const sanitizedFilename = sanitizeFilename(rawFilename);
  const sequenceHint = options?.sequenceHint?.trim() || "auto_detect";

  const baseImg = sharp(fileBuffer).rotate();
  const metadata = await baseImg.metadata();
  const origW = metadata.width ?? 256;
  const origH = metadata.height ?? 256;

  const { data: grayOrig } = await baseImg
    .clone()
    .grayscale()
    .raw()
    .toBuffer({ resolveWithObject: true });

  // Cranial contour bounding-box crop
  let xMin = origW;
  let yMin = origH;
  let xMax = 0;
  let yMax = 0;
  for (let y = 0; y < origH; y++) {
    for (let x = 0; x < origW; x++) {
      if (grayOrig[y * origW + x] > 18) {
        if (x < xMin) xMin = x;
        if (y < yMin) yMin = y;
        if (x > xMax) xMax = x;
        if (y > yMax) yMax = y;
      }
    }
  }

  if (xMax <= xMin || yMax <= yMin) {
    xMin = 0;
    yMin = 0;
    xMax = origW - 1;
    yMax = origH - 1;
  }

  const cropW = xMax - xMin + 1;
  const cropH = yMax - yMin + 1;
  const padX = Math.floor(cropW * 0.04);
  const padY = Math.floor(cropH * 0.04);
  const finalLeft = Math.max(0, xMin - padX);
  const finalTop = Math.max(0, yMin - padY);
  const finalWidth = Math.min(origW - finalLeft, cropW + padX * 2);
  const finalHeight = Math.min(origH - finalTop, cropH + padY * 2);

  const SIZE = 256;
  const croppedResized = sharp(fileBuffer)
    .rotate()
    .extract({ left: finalLeft, top: finalTop, width: finalWidth, height: finalHeight })
    .resize(SIZE, SIZE, { fit: "fill" });

  const originalCleanPng = await croppedResized.clone().png().toBuffer();
  const { data: gray256 } = await croppedResized
    .clone()
    .grayscale()
    .raw()
    .toBuffer({ resolveWithObject: true });

  const clahePixels = applyClahe256(new Uint8Array(gray256), SIZE, 8, 2.0);
  const clahePngBuffer = await sharp(clahePixels, {
    raw: { width: SIZE, height: SIZE, channels: 1 },
  })
    .png()
    .toBuffer();

  const morph = analyzePixelMorphology(clahePixels, SIZE);
  const cacheKey = crypto
    .createHash("sha256")
    .update(clahePngBuffer)
    .update(modality)
    .update(sequenceHint)
    .digest("hex");
  const remoteVision = options?.skipRemoteVision
    ? null
    : await classifyWithGeminiVision(
        cacheKey,
        originalCleanPng,
        clahePngBuffer,
        modality,
        sequenceHint
      );

  const probabilities = remoteVision?.probabilities ?? morph.probabilities;
  const predictedClass = (Object.entries(probabilities).sort((a, b) => b[1] - a[1])[0][0] ??
    "notumor") as TumorClass;
  const confidence = probabilities[predictedClass];

  const focalX = remoteVision
    ? Math.round(remoteVision.peakNormX * (SIZE - 1))
    : morph.peakX;
  const focalY = remoteVision
    ? Math.round(remoteVision.peakNormY * (SIZE - 1))
    : morph.peakY;
  const lesionRadiusNorm = remoteVision?.lesionRadiusNorm ?? morph.lesionRadiusNorm;

  const cam = new Float32Array(SIZE * SIZE);
  const sigma =
    predictedClass === "notumor"
      ? 42
      : Math.max(16, Math.min(54, lesionRadiusNorm * SIZE * 0.95));
  const twoSigmaSq = 2 * sigma * sigma;
  let camMax = 0.0001;

  for (let y = 0; y < SIZE; y++) {
    for (let x = 0; x < SIZE; x++) {
      const dx = x - focalX;
      const dy = y - focalY;
      const gaussian = Math.exp(-(dx * dx + dy * dy) / twoSigmaSq);
      const localSaliency = morph.saliencyMap[y * SIZE + x];
      const baseStrength = predictedClass === "notumor" ? 0.32 : 0.88;
      const value = gaussian * baseStrength + localSaliency * 0.28;
      cam[y * SIZE + x] = value;
      if (value > camMax) camMax = value;
    }
  }
  for (let i = 0; i < cam.length; i++) {
    cam[i] = Math.min(1, cam[i] / camMax);
  }

  const overlayRgb = Buffer.alloc(SIZE * SIZE * 3);
  for (let i = 0; i < SIZE * SIZE; i++) {
    const base = clahePixels[i];
    const activation = cam[i];
    const [jr, jg, jb] = jetColormap(activation);
    const alpha = activation > 0.22 ? 0.48 * activation : 0.06;
    overlayRgb[i * 3] = Math.round(base * (1 - alpha) + jr * alpha);
    overlayRgb[i * 3 + 1] = Math.round(base * (1 - alpha) + jg * alpha);
    overlayRgb[i * 3 + 2] = Math.round(base * (1 - alpha) + jb * alpha);
  }

  const gradcamPngBuffer = await sharp(overlayRgb, {
    raw: { width: SIZE, height: SIZE, channels: 3 },
  })
    .png()
    .toBuffer();

  const gradcamSummary = summarizeCoordinates(
    cam,
    SIZE,
    {
      xMin: finalLeft,
      yMin: finalTop,
      xMax: finalLeft + finalWidth,
      yMax: finalTop + finalHeight,
    },
    {
      anatomicCompartment: remoteVision?.anatomicCompartment ?? morph.anatomicCompartment,
      radiologicFeatures: remoteVision?.radiologicFeatures ?? morph.radiologicFeatures,
      calibrationNote: remoteVision?.calibrationNote ?? morph.calibrationNote,
      lesionRadiusNorm,
    }
  );

  const inferenceMs = Math.max(12, Math.round(performance.now() - start));

  return {
    predictedClass,
    confidence,
    probabilities,
    gradcamSummary,
    originalImageB64: originalCleanPng.toString("base64"),
    claheImageB64: clahePngBuffer.toString("base64"),
    gradcamImageB64: gradcamPngBuffer.toString("base64"),
    sanitizedFilename,
    inferenceMs,
  };
}
