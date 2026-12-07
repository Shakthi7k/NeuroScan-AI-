import { GoogleGenAI, ThinkingLevel } from "@google/genai";
import type { RetrievedSnippet } from "./rag.ts";

export interface DiagnosticChatContext {
  predictedClass: string;
  confidence: number;
  probabilities: Record<string, number>;
  modality: string;
  gradcamSummary: {
    dominant_region: string;
    laterality: string;
    anatomical_zone: string;
    anatomic_compartment?: string;
    radiologic_features?: string[];
    calibration_note?: string;
    peak_activation: number;
    high_salience_coverage_pct: number;
    summary_text: string;
  };
  clinicalNotes: string | null;
  ragSnippets: RetrievedSnippet[];
  history: Array<{ role: "user" | "assistant"; content: string }>;
  doctorPrompt: string;
}

export interface DiagnosticChatResult {
  reply: string;
  citations: Array<{ id: string; title: string; source: string }>;
  model: string;
}

export type GeminiClientLike = {
  models: {
    generateContent: (params: {
      model: string;
      contents: string;
      config?: {
        systemInstruction?: string;
        thinkingConfig?: { thinkingLevel: ThinkingLevel };
      };
    }) => Promise<{ text?: string }>;
  };
};

let cachedClient: GoogleGenAI | null = null;

export function getGeminiClient(): GoogleGenAI | null {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey || apiKey === "MY_GEMINI_API_KEY") {
    return null;
  }
  if (!cachedClient) {
    cachedClient = new GoogleGenAI({
      apiKey,
      httpOptions: {
        headers: {
          "User-Agent": "aistudio-build",
        },
      },
    });
  }
  return cachedClient;
}

export function buildClinicalSystemInstruction(ctx: DiagnosticChatContext): string {
  const probSummary = Object.entries(ctx.probabilities)
    .map(([cls, score]) => `${cls}: ${(score * 100).toFixed(1)}%`)
    .join(", ");

  const ragContext = ctx.ragSnippets
    .map(
      (snippet) =>
        `[${snippet.id}] (${snippet.dataset_reference ?? snippet.source}) ${snippet.title}: ${snippet.content}`
    )
    .join("\n\n");

  const features = ctx.gradcamSummary.radiologic_features?.length
    ? ctx.gradcamSummary.radiologic_features.join(", ")
    : "Not extracted";

  return [
    "You are NeuroScan AI Clinical Decision Support (CDS), assisting a verified licensed physician.",
    "STRICT CLINICAL BOUNDARIES:",
    "- You are a decision-support assistant, NOT an autonomous diagnostic authority. Never state a definitive standalone diagnosis.",
    "- Ground every observation in the structured vision classification, Grad-CAM spatial localization, anatomic compartment, clinical notes, and multi-dataset reference guidelines below.",
    "- Correlate imaging morphology with specific confirmatory MRI sequences (T1 pre/post-gadolinium, T2/FLAIR, DWI/ADC, DSC perfusion, dynamic sellar views), key differential diagnoses, and artifact/false-positive checks.",
    "- Cite retrieved guideline IDs in brackets (e.g. [kb-glioma-01]) when referencing clinical literature or benchmark cohorts.",
    "",
    "SCAN TELEMETRY:",
    `- Modality: ${ctx.modality}`,
    `- Predicted Class: ${ctx.predictedClass} (${(ctx.confidence * 100).toFixed(1)}% confidence)`,
    `- Full Class Probabilities: ${probSummary}`,
    `- Anatomic Compartment: ${ctx.gradcamSummary.anatomic_compartment ?? "unspecified"}`,
    `- Extracted Imaging Features: ${features}`,
    `- Calibration Note: ${ctx.gradcamSummary.calibration_note ?? "standard"}`,
    `- Grad-CAM Localization: ${ctx.gradcamSummary.summary_text}`,
    `- Peak Activation: ${ctx.gradcamSummary.peak_activation}, High-Salience Coverage: ${ctx.gradcamSummary.high_salience_coverage_pct}%`,
    `- Clinician Notes: ${ctx.clinicalNotes?.trim() ? ctx.clinicalNotes.trim() : "None provided"}`,
    "",
    "RETRIEVED MULTI-DATASET CLINICAL GUIDELINES (RAG):",
    ragContext,
  ].join("\n");
}

export async function generateDoctorDiagnosticReply(
  ctx: DiagnosticChatContext,
  injectedClient?: GeminiClientLike
): Promise<DiagnosticChatResult> {
  const client = injectedClient ?? getGeminiClient();
  if (!client) {
    throw new Error(
      "GEMINI_API_KEY is not configured. Please attach a valid Gemini API key in Settings > Secrets to use Doctor-Only Diagnostic Chat."
    );
  }

  const systemInstruction = buildClinicalSystemInstruction(ctx);
  const transcript = ctx.history
    .slice(-8)
    .map((m) => `${m.role === "user" ? "Clinician" : "NeuroScan CDS"}: ${m.content}`)
    .join("\n\n");

  const fullPrompt = transcript
    ? `${transcript}\n\nClinician: ${ctx.doctorPrompt}`
    : `Clinician: ${ctx.doctorPrompt}`;

  const modelsToTry: Array<{ name: string; useThinking: boolean }> = [
    { name: "gemini-4-hydrogen", useThinking: true },
    { name: "gemini-3.1-flash-lite", useThinking: false },
  ];

  let lastError: unknown;
  for (const candidate of modelsToTry) {
    try {
      const response = await client.models.generateContent({
        model: candidate.name,
        contents: fullPrompt,
        config: {
          systemInstruction,
          ...(candidate.useThinking
            ? { thinkingConfig: { thinkingLevel: ThinkingLevel.HIGH } }
            : {}),
        },
      });

      const text = response.text?.trim();
      if (!text) {
        throw new Error("The diagnostic AI model returned an empty response.");
      }

      return {
        reply: text,
        citations: ctx.ragSnippets.map((s) => ({
          id: s.id,
          title: s.title,
          source: s.source,
        })),
        model: candidate.name,
      };
    } catch (err) {
      lastError = err;
      const msg = err instanceof Error ? err.message : String(err);
      const isTransientOrQuota =
        msg.includes("429") ||
        msg.includes("503") ||
        msg.includes("RESOURCE_EXHAUSTED") ||
        msg.includes("UNAVAILABLE");
      if (!isTransientOrQuota || injectedClient) {
        throw err;
      }
    }
  }

  throw lastError instanceof Error
    ? lastError
    : new Error("Diagnostic AI service unavailable.");
}
