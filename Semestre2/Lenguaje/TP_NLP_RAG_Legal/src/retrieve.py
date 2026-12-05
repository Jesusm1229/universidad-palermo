#!/usr/bin/env python3
"""Recuperación BM25, densa (ST o TF-IDF fallback) y fusión RRF."""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from ingest import ROOT, load_chunks, load_glossary_chunks  # noqa: E402

PROCESSED = ROOT / "data" / "processed"


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    return text


STOPWORDS_ES = {
    "a", "al", "como", "con", "de", "del", "el", "en", "es", "esta", "este",
    "la", "las", "lo", "los", "me", "mi", "o", "para", "por", "que", "se",
    "si", "su", "sus", "un", "una", "unos", "unas", "y", "ya", "segun",
    "sobre", "quien", "quienes", "cual", "cuales", "donde", "cuando",
}


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]+", normalize(text))
    return [t for t in toks if t not in STOPWORDS_ES and len(t) > 1]


def search_field(chunk: dict) -> str:
    return chunk.get("search_text") or chunk.get("body") or chunk["text"]


class BM25Index:
    def __init__(self, chunks: list[dict]):
        from rank_bm25 import BM25Okapi

        self.chunks = chunks
        self.corpus_tokens = [tokenize(search_field(c)) for c in chunks]
        self.bm25 = BM25Okapi(self.corpus_tokens)

    def search(self, query: str, k: int = 5) -> list[dict]:
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(scores)[::-1][:k]
        out = []
        for rank, idx in enumerate(order, start=1):
            hit = dict(self.chunks[int(idx)])
            hit["score"] = float(scores[int(idx)])
            hit["rank"] = rank
            hit["method"] = "bm25"
            out.append(hit)
        return out


class DenseIndex:
    """Prefer sentence-transformers; fallback TF-IDF cosine (declared)."""

    def __init__(self, chunks: list[dict], model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        self.chunks = chunks
        self.backend = "tfidf"
        self.model_name = model_name
        self.fallback_reason: str | None = None
        texts = [search_field(c) for c in chunks]
        try:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(model_name)
            self.emb = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            self.backend = "sentence-transformers"
        except Exception as exc:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.preprocessing import normalize as sk_normalize

            self.fallback_reason = f"{type(exc).__name__}: {exc}"
            print(f"[DenseIndex] sentence-transformers unavailable ({self.fallback_reason}); using tfidf-fallback", file=sys.stderr)
            self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
            mat = self.vectorizer.fit_transform(texts)
            self.emb = sk_normalize(mat).toarray()
            self.backend = "tfidf-fallback"

    def search(self, query: str, k: int = 5) -> list[dict]:
        if self.backend == "sentence-transformers":
            q = self.model.encode([query], normalize_embeddings=True)[0]
            scores = self.emb @ q
        else:
            from sklearn.preprocessing import normalize as sk_normalize

            q = sk_normalize(self.vectorizer.transform([query])).toarray()[0]
            scores = self.emb @ q
        order = np.argsort(scores)[::-1][:k]
        out = []
        for rank, idx in enumerate(order, start=1):
            hit = dict(self.chunks[int(idx)])
            hit["score"] = float(scores[int(idx)])
            hit["rank"] = rank
            hit["method"] = f"dense:{self.backend}"
            out.append(hit)
        return out


def rrf_fuse(lists: list[list[dict]], k: int = 5, rrf_k: int = 60) -> list[dict]:
    scores: dict[str, float] = {}
    payload: dict[str, dict] = {}
    for results in lists:
        for hit in results:
            cid = hit["chunk_id"]
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + hit["rank"])
            payload[cid] = hit
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]
    out = []
    for rank, (cid, score) in enumerate(ranked, start=1):
        hit = dict(payload[cid])
        hit["score"] = float(score)
        hit["rank"] = rank
        hit["method"] = "rrf"
        out.append(hit)
    return out


def reformulate_with_glossary(query: str, glossary: list[dict] | None = None) -> str:
    # Expand citizen wording with matching glossary entries; does not add docs to the index.
    glossary = glossary if glossary is not None else load_glossary_chunks()
    if not glossary:
        return query
    qn = normalize(query)
    extras: list[str] = []
    for entry in glossary:
        term = normalize(str(entry.get("articulo") or ""))
        if not term:
            continue
        term_tokens = [t for t in term.split() if len(t) > 3]
        matched = term in qn or (term_tokens and all(t in qn for t in term_tokens))
        if not matched:
            continue
        body = (entry.get("body") or "").strip().split("\n")[0].strip()
        snippet = body[:180]
        extras.append(f"{entry['articulo']}: {snippet}" if snippet else str(entry["articulo"]))
    if not extras:
        return query
    return f"{query}\n" + "\n".join(extras)


def build_indexes(
    chunks: list[dict] | None = None,
    *,
    include_glossary: bool = False,
) -> tuple[BM25Index, DenseIndex, list[dict]]:
    # Default: article-only index (Ley + Decreto). Glossary is a reformulation variant.
    chunks = chunks if chunks is not None else load_chunks(include_glossary=include_glossary)
    return BM25Index(chunks), DenseIndex(chunks), chunks


def save_index_meta(dense: DenseIndex, *, include_glossary: bool = False) -> None:
    meta = {
        "dense_backend": dense.backend,
        "model_name": dense.model_name,
        "n_chunks": len(dense.chunks),
        "include_glossary": include_glossary,
        "glossary_role": "query_reformulation_variant",
    }
    if dense.fallback_reason:
        meta["fallback_reason"] = dense.fallback_reason
    path = PROCESSED / "index_meta.json"
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    bm25, dense, chunks = build_indexes(include_glossary=False)
    save_index_meta(dense, include_glossary=False)
    q = "¿Qué es un consumidor según la ley?"
    q2 = reformulate_with_glossary(q)
    print("backend dense:", dense.backend)
    print("n_chunks (articles only):", len(chunks))
    print("BM25:", [h["chunk_id"] for h in bm25.search(q, 3)])
    print("Dense:", [h["chunk_id"] for h in dense.search(q, 3)])
    print("reformulated:", q2.split("\n", 1)[0], "…" if "\n" in q2 else "")
