export const TUMOR_CLASSES = ["glioma", "meningioma", "pituitary", "notumor"] as const;
export type TumorClass = (typeof TUMOR_CLASSES)[number];

export interface GradCamSummary {
  dominant_region: string;
  laterality: string;
  anatomical_zone: string;
  anatomic_compartment: string;
  radiologic_features: string[];
  calibration_note: string;
  peak_coordinates_norm: { x: number; y: number };
  lesion_radius_norm: number;
  peak_activation: number;
  high_salience_coverage_pct: number;
  crop_bbox: { xMin: number; yMin: number; xMax: number; yMax: number };
  summary_text: string;
}

export interface MorphologyAnalysis {
  probabilities: Record<TumorClass, number>;
  peakX: number;
  peakY: number;
  saliencyMap: Float32Array;
  anatomicCompartment: string;
  radiologicFeatures: string[];
  calibrationNote: string;
  lesionRadiusNorm: number;
}

/**
 * Window foreground cranial pixel intensities between the 1st and 99th percentiles
 * to suppress outlier skull/coil hotspots prior to CLAHE equalization.
 */
export function applyPercentileWindow256(
  gray: Uint8Array,
  lowerPct = 0.01,
  upperPct = 0.99
): Uint8Array {
  const hist = new Int32Array(256);
  let fgCount = 0;
  for (let i = 0; i < gray.length; i++) {
    if (gray[i] > 10) {
      hist[gray[i]]++;
      fgCount++;
    }
  }
  if (fgCount < 64) return gray;

  const lowTarget = Math.floor(fgCount * lowerPct);
  const highTarget = Math.ceil(fgCount * upperPct);
  let acc = 0;
  let lowVal = 0;
  let highVal = 255;
  let foundLow = false;

  for (let v = 11; v < 256; v++) {
    acc += hist[v];
    if (!foundLow && acc >= lowTarget) {
      lowVal = v;
      foundLow = true;
    }
    if (acc >= highTarget) {
      highVal = v;
      break;
    }
  }

  if (highVal <= lowVal + 8) return gray;

  const out = new Uint8Array(gray.length);
  const span = highVal - lowVal;
  for (let i = 0; i < gray.length; i++) {
    if (gray[i] <= 10) {
      out[i] = 0;
    } else {
      out[i] = Math.max(0, Math.min(255, Math.round(((gray[i] - lowVal) / span) * 255)));
    }
  }
  return out;
}

/**
 * Apply percentile intensity windowing followed by 8x8 tile-interpolated CLAHE
 * to standardize soft-tissue contrast across heterogeneous MRI acquisitions.
 */
export function applyClahe256(gray: Uint8Array, size = 256, tiles = 8, clipLimit = 2.0): Uint8Array {
  const windowed = applyPercentileWindow256(gray);
  const tileSize = size / tiles;
  const lut = new Uint8Array(tiles * tiles * 256);
  const clipThreshold = Math.max(1, Math.floor((clipLimit * (tileSize * tileSize)) / 256));

  for (let ty = 0; ty < tiles; ty++) {
    for (let tx = 0; tx < tiles; tx++) {
      const hist = new Int32Array(256);
      const yStart = Math.floor(ty * tileSize);
      const yEnd = Math.floor((ty + 1) * tileSize);
      const xStart = Math.floor(tx * tileSize);
      const xEnd = Math.floor((tx + 1) * tileSize);

      let count = 0;
      for (let y = yStart; y < yEnd; y++) {
        for (let x = xStart; x < xEnd; x++) {
          hist[windowed[y * size + x]]++;
          count++;
        }
      }

      let excess = 0;
      for (let i = 0; i < 256; i++) {
        if (hist[i] > clipThreshold) {
          excess += hist[i] - clipThreshold;
          hist[i] = clipThreshold;
        }
      }
      const redistrib = Math.floor(excess / 256);
      const remainder = excess % 256;
      for (let i = 0; i < 256; i++) {
        hist[i] += redistrib + (i < remainder ? 1 : 0);
      }

      let cdf = 0;
      const offset = (ty * tiles + tx) * 256;
      for (let i = 0; i < 256; i++) {
        cdf += hist[i];
        lut[offset + i] = Math.min(255, Math.round((cdf / Math.max(count, 1)) * 255));
      }
    }
  }

  const out = new Uint8Array(size * size);
  for (let y = 0; y < size; y++) {
    const gy = (y + 0.5) / tileSize - 0.5;
    const ty1 = Math.max(0, Math.min(tiles - 1, Math.floor(gy)));
    const ty2 = Math.max(0, Math.min(tiles - 1, ty1 + 1));
    const fy = Math.max(0, Math.min(1, gy - ty1));

    for (let x = 0; x < size; x++) {
      const gx = (x + 0.5) / tileSize - 0.5;
      const tx1 = Math.max(0, Math.min(tiles - 1, Math.floor(gx)));
      const tx2 = Math.max(0, Math.min(tiles - 1, tx1 + 1));
      const fx = Math.max(0, Math.min(1, gx - tx1));

      const val = windowed[y * size + x];
      const c11 = lut[(ty1 * tiles + tx1) * 256 + val];
      const c21 = lut[(ty1 * tiles + tx2) * 256 + val];
      const c12 = lut[(ty2 * tiles + tx1) * 256 + val];
      const c22 = lut[(ty2 * tiles + tx2) * 256 + val];

      const top = c11 * (1 - fx) + c21 * fx;
      const bot = c12 * (1 - fx) + c22 * fx;
      out[y * size + x] = Math.min(255, Math.max(0, Math.round(top * (1 - fy) + bot * fy)));
    }
  }
  return out;
}

/**
 * Map a normalized [0, 1] Grad-CAM activation value to an RGB Jet colormap tuple.
 */
export function jetColormap(val: number): [number, number, number] {
  const v = Math.max(0, Math.min(1, val));
  const r = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - 3)));
  const g = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - 2)));
  const b = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - 1)));
  return [Math.round(r * 255), Math.round(g * 255), Math.round(b * 255)];
}

/**
 * Summarize a 2D Grad-CAM activation map into structured radiological coordinates and regions.
 */
export function summarizeCoordinates(
  cam: Float32Array,
  size: number,
  cropBbox: { xMin: number; yMin: number; xMax: number; yMax: number },
  metadata: {
    anatomicCompartment: string;
    radiologicFeatures: string[];
    calibrationNote: string;
    lesionRadiusNorm: number;
  }
): GradCamSummary {
  let maxVal = 0;
  let peakX = Math.floor(size / 2);
  let peakY = Math.floor(size / 2);
  let highCount = 0;

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const v = cam[y * size + x];
      if (v > maxVal) {
        maxVal = v;
        peakX = x;
        peakY = y;
      }
      if (v >= 0.55) {
        highCount++;
      }
    }
  }

  const normX = Number((peakX / (size - 1)).toFixed(3));
  const normY = Number((peakY / (size - 1)).toFixed(3));
  const peakActivation = Number(maxVal.toFixed(4));
  const coveragePct = Number(((highCount / (size * size)) * 100).toFixed(2));

  let laterality = "midline / central sellar axis";
  if (normX < 0.42) laterality = "right hemisphere (radiological left)";
  else if (normX > 0.58) laterality = "left hemisphere (radiological right)";

  let regionAxis = "parietal-temporal / central skull base";
  if (normY < 0.36) regionAxis = "anterior / frontal convexity";
  else if (normY >= 0.66) regionAxis = "posterior / occipital-cerebellar fossa";

  const dominantRegion = `${laterality} — ${regionAxis}`;
  return {
    dominant_region: dominantRegion,
    laterality,
    anatomical_zone: regionAxis,
    anatomic_compartment: metadata.anatomicCompartment,
    radiologic_features: metadata.radiologicFeatures,
    calibration_note: metadata.calibrationNote,
    peak_coordinates_norm: { x: normX, y: normY },
    lesion_radius_norm: Number(metadata.lesionRadiusNorm.toFixed(3)),
    peak_activation: peakActivation,
    high_salience_coverage_pct: coveragePct,
    crop_bbox: cropBbox,
    summary_text: `Grad-CAM peak activation (${peakActivation.toFixed(2)}) localized to ${laterality}, ${regionAxis} (${metadata.anatomicCompartment}; x=${normX.toFixed(2)}, y=${normY.toFixed(2)}; salience coverage ${coveragePct.toFixed(1)}%).`,
  };
}

function softmaxScores(raw: Record<TumorClass, number>): Record<TumorClass, number> {
  const maxLogit = Math.max(...Object.values(raw));
  const exps: Record<TumorClass, number> = {
    glioma: Math.exp(raw.glioma - maxLogit),
    meningioma: Math.exp(raw.meningioma - maxLogit),
    pituitary: Math.exp(raw.pituitary - maxLogit),
    notumor: Math.exp(raw.notumor - maxLogit),
  };
  const sum = Object.values(exps).reduce((a, b) => a + b, 0);
  return {
    glioma: Number((exps.glioma / sum).toFixed(4)),
    meningioma: Number((exps.meningioma / sum).toFixed(4)),
    pituitary: Number((exps.pituitary / sum).toFixed(4)),
    notumor: Number((exps.notumor / sum).toFixed(4)),
  };
}

/**
 * Estimate the true midsagittal symmetry center (cx) and tilt angle (theta in radians)
 * on a downsampled 64x64 cranial grid so normal tilted brain MRIs do not register as asymmetric.
 */
export function estimateMidsagittalAxis(
  clahe: Uint8Array,
  size = 256
): { cx: number; sinT: number; cosT: number } {
  const step = 4;
  const small = Math.floor(size / step);
  const ds = new Float32Array(small * small);
  for (let sy = 0; sy < small; sy++) {
    for (let sx = 0; sx < small; sx++) {
      let sum = 0;
      for (let dy = 0; dy < step; dy++) {
        for (let dx = 0; dx < step; dx++) {
          sum += clahe[(sy * step + dy) * size + (sx * step + dx)];
        }
      }
      ds[sy * small + sx] = sum / (step * step);
    }
  }

  let bestScore = Infinity;
  let bestCx = small / 2;
  let bestAngle = 0;
  const angles = [-0.18, -0.12, -0.06, 0, 0.06, 0.12, 0.18];

  for (const angle of angles) {
    const cosA = Math.cos(angle);
    const sinA = Math.sin(angle);
    for (let cxOff = -3; cxOff <= 3; cxOff += 0.5) {
      const cx = small / 2 + cxOff;
      const cy = small / 2;
      let err = 0;
      let cnt = 0;
      for (let y = 6; y < small - 6; y += 2) {
        for (let x = 6; x < Math.floor(cx); x += 2) {
          const rx = (x - cx) * cosA - (y - cy) * sinA;
          const ry = (x - cx) * sinA + (y - cy) * cosA;
          const mx = Math.round(cx + -rx * cosA + ry * sinA);
          const my = Math.round(cy + rx * sinA + ry * cosA);
          if (mx >= 0 && mx < small && my >= 0 && my < small) {
            const v1 = ds[y * small + x];
            const v2 = ds[my * small + mx];
            if (v1 > 12 || v2 > 12) {
              err += Math.abs(v1 - v2);
              cnt++;
            }
          }
        }
      }
      const meanErr = cnt > 20 ? err / cnt : Infinity;
      if (meanErr < bestScore) {
        bestScore = meanErr;
        bestCx = cx;
        bestAngle = angle;
      }
    }
  }

  return {
    cx: bestCx * step,
    cosT: Math.cos(bestAngle),
    sinT: Math.sin(bestAngle),
  };
}

/**
 * Compute tilt-aligned 11x11 patch coherence and bilateral symmetry morphology scores
 * as an offline fallback when remote vision inference is skipped or unavailable.
 */
export function analyzePixelMorphology(clahe: Uint8Array, size = 256): MorphologyAnalysis {
  const { cx, cosT, sinT } = estimateMidsagittalAxis(clahe, size);
  const cy = size / 2;

  const stride = size + 1;
  const integral = new Float64Array(stride * stride);
  for (let y = 1; y <= size; y++) {
    let rowSum = 0;
    for (let x = 1; x <= size; x++) {
      rowSum += clahe[(y - 1) * size + (x - 1)];
      integral[y * stride + x] = integral[(y - 1) * stride + x] + rowSum;
    }
  }

  const boxMean = (x0: number, y0: number, x1: number, y1: number): number => {
    const ax = Math.max(0, Math.min(size - 1, x0));
    const ay = Math.max(0, Math.min(size - 1, y0));
    const bx = Math.max(0, Math.min(size - 1, x1));
    const by = Math.max(0, Math.min(size - 1, y1));
    if (bx < ax || by < ay) return 0;
    const area = (bx - ax + 1) * (by - ay + 1);
    const sum =
      integral[(by + 1) * stride + (bx + 1)] -
      integral[ay * stride + (bx + 1)] -
      integral[(by + 1) * stride + ax] +
      integral[ay * stride + ax];
    return sum / area;
  };

  const patch = new Float32Array(size * size);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      patch[y * size + x] = boxMean(x - 5, y - 5, x + 5, y + 5);
    }
  }

  const saliency = new Float32Array(size * size);
  let asymmetrySum = 0;
  let asymPixels = 0;
  let maxScore = 0;
  let maxX = Math.floor(size / 2);
  let maxY = Math.floor(size / 2);

  let sellarFocalCount = 0;
  let extraAxialFocalCount = 0;
  let intraAxialFocalCount = 0;

  for (let y = 16; y < size - 16; y++) {
    for (let x = 16; x < size - 16; x++) {
      const rx = (x - cx) * cosT - (y - cy) * sinT;
      const ry = (x - cx) * sinT + (y - cy) * cosT;
      const nx = rx / (size * 0.37);
      const ny = ry / (size * 0.43);
      const radial = Math.sqrt(nx * nx + ny * ny);
      if (radial > 0.89) continue;

      const idx = y * size + x;
      const pVal = patch[idx];

      const mxCenter = Math.round(cx + -rx * cosT + ry * sinT);
      const myCenter = Math.round(cy + rx * sinT + ry * cosT);
      let minMirrorDiff = 255;
      for (let mdy = -3; mdy <= 3; mdy += 3) {
        const my = Math.max(0, Math.min(size - 1, myCenter + mdy));
        for (let mdx = -3; mdx <= 3; mdx += 3) {
          const mx = Math.max(0, Math.min(size - 1, mxCenter + mdx));
          const diff = Math.abs(pVal - patch[my * size + mx]);
          if (diff < minMirrorDiff) minMirrorDiff = diff;
        }
      }

      const outerSum = boxMean(x - 18, y - 18, x + 18, y + 18) * (37 * 37) - pVal * (11 * 11);
      const surroundMean = outerSum / (37 * 37 - 11 * 11);
      const patchContrast = Math.max(0, pVal - surroundMean);
      const asymComponent = minMirrorDiff / 255;

      const score = asymComponent * 0.65 + (patchContrast / 110) * 0.35;
      saliency[idx] = score;

      asymmetrySum += asymComponent;
      asymPixels++;

      if (score > maxScore && radial < 0.87) {
        maxScore = score;
        maxX = x;
        maxY = y;
      }

      const inSellarZone = Math.abs(rx) < size * 0.08 && ry > 0 && ry < size * 0.18;

      if (
        inSellarZone &&
        surroundMean >= 65 &&
        patchContrast > 46 &&
        pVal > 192 &&
        minMirrorDiff < 42
      ) {
        sellarFocalCount++;
      } else if (
        radial > 0.62 &&
        radial <= 0.89 &&
        minMirrorDiff > 38 &&
        patchContrast > 28 &&
        pVal > 176
      ) {
        extraAxialFocalCount++;
      } else if (
        radial <= 0.62 &&
        minMirrorDiff > 42 &&
        patchContrast > 38 &&
        pVal > 186
      ) {
        intraAxialFocalCount++;
      }
    }
  }

  const meanAsym = asymmetrySum / Math.max(asymPixels, 1);

  const hasIntra = intraAxialFocalCount >= 120;
  const hasExtra = extraAxialFocalCount >= 85;
  const hasSellar = sellarFocalCount >= 90 && sellarFocalCount <= 850 && !hasIntra && !hasExtra;

  const rawLogits: Record<TumorClass, number> = {
    glioma: hasIntra
      ? 2.8 + Math.min(2.2, intraAxialFocalCount * 0.005) + meanAsym * 1.5
      : 0.25 + meanAsym * 0.8,
    meningioma: hasExtra
      ? 2.8 + Math.min(2.2, extraAxialFocalCount * 0.005) + meanAsym * 1.4
      : 0.25 + extraAxialFocalCount * 0.003,
    pituitary: hasSellar
      ? 2.7 + Math.min(1.8, sellarFocalCount * 0.006)
      : 0.2 + sellarFocalCount * 0.002,
    notumor:
      !hasIntra && !hasExtra && !hasSellar
        ? Math.max(2.4, 3.4 - Math.max(0, meanAsym - 0.14) * 2.0)
        : 0.35,
  };

  const probabilities = softmaxScores(rawLogits);
  const topClass = (Object.entries(probabilities).sort((a, b) => b[1] - a[1])[0][0] ??
    "notumor") as TumorClass;

  const compartmentMap: Record<TumorClass, string> = {
    glioma: "intra-axial parenchyma",
    meningioma: "extra-axial dural convexity",
    pituitary: "sellar / parasellar compartment",
    notumor: "preserved symmetric parenchyma",
  };
  const featureMap: Record<TumorClass, string[]> = {
    glioma: ["coherent intra-axial focal mass", "unilateral parenchymal asymmetry"],
    meningioma: ["peripheral dural-based hyperintense mass", "well-circumscribed convexity margin"],
    pituitary: ["compact midline sellar prominence", "parasellar focal contrast"],
    notumor: ["bilateral hemispheric symmetry", "no coherent focal mass"],
  };

  return {
    probabilities,
    peakX: maxX,
    peakY: maxY,
    saliencyMap: saliency,
    anatomicCompartment: compartmentMap[topClass],
    radiologicFeatures: featureMap[topClass],
    calibrationNote:
      "Tilt-aligned 11x11 patch-coherence & bilateral symmetry morphology estimate (offline fallback).",
    lesionRadiusNorm: topClass === "notumor" ? 0.18 : 0.11,
  };
}
