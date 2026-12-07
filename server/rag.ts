import fs from "node:fs";
import path from "node:path";

export interface ClinicalSnippet {
  id: string;
  tumor_class: string;
  dataset_reference?: string;
  title: string;
  source: string;
  keywords: string[];
  content: string;
}

export interface RetrievedSnippet extends ClinicalSnippet {
  score: number;
}

const CLINICAL_SYNONYMS: Record<string, string[]> = {
  gbm: ["glioma", "glioblastoma", "brats", "necrosis"],
  glioblastoma: ["glioma", "brats", "idh", "mgmt"],
  sella: ["pituitary", "macroadenoma", "chiasm", "knosp"],
  dural: ["meningioma", "extra-axial", "cleft"],
  flair: ["edema", "glioma", "brats", "mismatch"],
  normal: ["notumor", "symmetric", "ventricles", "br35h"],
  xray: ["radiograph", "custom", "chest"],
};

function tokenize(text: string): string[] {
  const baseTokens = text
    .toLowerCase()
    .replace(/[^a-z0-9\s/-]/g, " ")
    .split(/\s+/)
    .filter((token) => token.length > 2);

  const expanded: string[] = [];
  for (const tok of baseTokens) {
    expanded.push(tok);
    const syns = CLINICAL_SYNONYMS[tok];
    if (syns) {
      expanded.push(...syns);
    }
  }
  return expanded;
}

export class ClinicalRagIndex {
  private readonly snippets: ClinicalSnippet[];
  private readonly idf: Map<string, number>;
  private readonly docVectors: Array<Map<string, number>>;

  constructor(kbPath?: string) {
    const resolvedPath =
      kbPath ??
      process.env.CLINICAL_KB_PATH ??
      path.resolve(process.cwd(), "docs", "clinical_knowledge_base.json");

    const raw = fs.readFileSync(resolvedPath, "utf-8");
    this.snippets = JSON.parse(raw) as ClinicalSnippet[];
    this.idf = new Map();
    this.docVectors = [];
    this.buildIndex();
  }

  private buildIndex(): void {
    const df = new Map<string, number>();
    const tokenizedDocs = this.snippets.map((snippet) => {
      const text = `${snippet.tumor_class} ${snippet.dataset_reference ?? ""} ${snippet.title} ${snippet.keywords.join(" ")} ${snippet.content}`;
      const tokens = tokenize(text);
      const unique = new Set(tokens);
      for (const token of unique) {
        df.set(token, (df.get(token) ?? 0) + 1);
      }
      return tokens;
    });

    const totalDocs = Math.max(this.snippets.length, 1);
    for (const [token, freq] of df.entries()) {
      this.idf.set(token, Math.log((totalDocs + 1) / (freq + 1)) + 1);
    }

    for (const tokens of tokenizedDocs) {
      const tf = new Map<string, number>();
      for (const token of tokens) {
        tf.set(token, (tf.get(token) ?? 0) + 1);
      }
      const vec = new Map<string, number>();
      let norm = 0;
      for (const [token, count] of tf.entries()) {
        const bm25Tf = (count * 2.2) / (count + 1.2);
        const weight = bm25Tf * (this.idf.get(token) ?? 1);
        vec.set(token, weight);
        norm += weight * weight;
      }
      const denom = Math.sqrt(norm) || 1;
      for (const [token, weight] of vec.entries()) {
        vec.set(token, weight / denom);
      }
      this.docVectors.push(vec);
    }
  }

  public retrieve(
    predictedClass: string,
    localizationSummary: string,
    query: string,
    topK = 4
  ): RetrievedSnippet[] {
    const queryTokens = tokenize(`${predictedClass} ${localizationSummary} ${query}`);
    const qTf = new Map<string, number>();
    for (const token of queryTokens) {
      qTf.set(token, (qTf.get(token) ?? 0) + 1);
    }

    const qVec = new Map<string, number>();
    let qNorm = 0;
    for (const [token, count] of qTf.entries()) {
      const weight = (count / Math.max(queryTokens.length, 1)) * (this.idf.get(token) ?? 1);
      qVec.set(token, weight);
      qNorm += weight * weight;
    }
    const qDenom = Math.sqrt(qNorm) || 1;
    for (const [token, weight] of qVec.entries()) {
      qVec.set(token, weight / qDenom);
    }

    const scored: RetrievedSnippet[] = this.snippets.map((snippet, idx) => {
      const docVec = this.docVectors[idx];
      let cosine = 0;
      for (const [token, qWeight] of qVec.entries()) {
        cosine += qWeight * (docVec.get(token) ?? 0);
      }
      const classBoost =
        snippet.tumor_class === predictedClass
          ? 0.48
          : snippet.tumor_class === "general"
            ? 0.14
            : 0;
      return {
        ...snippet,
        score: Number((cosine + classBoost).toFixed(4)),
      };
    });

    return scored.sort((a, b) => b.score - a.score).slice(0, topK);
  }
}
