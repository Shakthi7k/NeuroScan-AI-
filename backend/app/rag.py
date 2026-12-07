"""Startup-cached local RAG knowledge base retriever for clinical decision support."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List


def _tokenize(text: str) -> List[str]:
    cleaned = re.sub(r"[^a-z0-9\s/-]", " ", text.lower())
    return [tok for tok in cleaned.split() if len(tok) > 2]


class ClinicalRagRetriever:
    """In-memory TF-IDF retriever over curated neuro-oncology clinical guidelines."""

    def __init__(self, kb_path: Path) -> None:
        self.snippets: List[Dict[str, object]] = json.loads(kb_path.read_text(encoding="utf-8"))
        self.idf: Dict[str, float] = {}
        self.doc_vectors: List[Dict[str, float]] = []
        self._build_index()

    def _build_index(self) -> None:
        df: Counter[str] = Counter()
        tokenized_docs: List[List[str]] = []

        for item in self.snippets:
            raw_text = (
                f"{item['tumor_class']} {item['title']} "
                f"{' '.join(item['keywords'])} {item['content']}"  # type: ignore[arg-type]
            )
            tokens = _tokenize(raw_text)
            tokenized_docs.append(tokens)
            for tok in set(tokens):
                df[tok] += 1

        total = max(len(self.snippets), 1)
        self.idf = {tok: math.log((total + 1) / (freq + 1)) + 1.0 for tok, freq in df.items()}

        for tokens in tokenized_docs:
            tf = Counter(tokens)
            vec = {
                tok: (count / max(len(tokens), 1)) * self.idf.get(tok, 1.0)
                for tok, count in tf.items()
            }
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self.doc_vectors.append({tok: val / norm for tok, val in vec.items()})

    def retrieve(
        self,
        tumor_class: str,
        localization_summary: str,
        query: str,
        top_k: int = 3,
    ) -> List[Dict[str, object]]:
        q_tokens = _tokenize(f"{tumor_class} {localization_summary} {query}")
        q_tf = Counter(q_tokens)
        q_vec = {
            tok: (count / max(len(q_tokens), 1)) * self.idf.get(tok, 1.0)
            for tok, count in q_tf.items()
        }
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0
        q_vec = {tok: val / q_norm for tok, val in q_vec.items()}

        ranked = []
        for idx, snippet in enumerate(self.snippets):
            doc_vec = self.doc_vectors[idx]
            cosine = sum(w * doc_vec.get(tok, 0.0) for tok, w in q_vec.items())
            boost = 0.45 if snippet["tumor_class"] == tumor_class else (
                0.12 if snippet["tumor_class"] == "general" else 0.0
            )
            ranked.append({**snippet, "score": round(cosine + boost, 4)})

        ranked.sort(key=lambda item: float(item["score"]), reverse=True)
        return ranked[:top_k]
