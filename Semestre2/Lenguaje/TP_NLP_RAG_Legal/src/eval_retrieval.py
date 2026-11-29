#!/usr/bin/env python3
"""Evalúa BM25 / dense / RRF (+ variante glosario) con Recall@k y MRR@k."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from ingest import ROOT, load_glossary_chunks  # noqa: E402
from retrieve import build_indexes, reformulate_with_glossary, rrf_fuse  # noqa: E402

ANN = ROOT / "data" / "annotations"
RESULTS = ROOT / "results"
KS = (1, 3, 5, 10)
MRR_CUTOFF = max(KS)  # MRR@10 — same pool as Recall@10


def load_qrels(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def recall_at_k(retrieved_ids: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    top = set(retrieved_ids[:k])
    return len(top & relevant) / len(relevant)


def mrr_at_k(retrieved_ids: list[str], relevant: set[str], k: int) -> float:
    for i, cid in enumerate(retrieved_ids[:k], start=1):
        if cid in relevant:
            return 1.0 / i
    return 0.0


def evaluate(method: str, search_fn, qrels: list[dict], ks=KS, mrr_cutoff=MRR_CUTOFF) -> dict:
    recalls = {k: [] for k in ks}
    mrrs = []
    for row in qrels:
        relevant = set(row["relevant_ids"])
        hits = search_fn(row["question"], k=max(ks))
        ids = [h["chunk_id"] for h in hits]
        for k in ks:
            recalls[k].append(recall_at_k(ids, relevant, k))
        mrrs.append(mrr_at_k(ids, relevant, mrr_cutoff))
    n = len(qrels) or 1
    return {
        "method": method,
        "n_queries": len(qrels),
        "index": "articles_only",
        "mrr_cutoff": mrr_cutoff,
        **{f"recall@{k}": sum(recalls[k]) / n for k in ks},
        f"mrr@{mrr_cutoff}": sum(mrrs) / n,
    }


def analyze_unanswered(search_fns: dict, unanswered: list[dict], k: int = 5) -> list[dict]:
    """For queries with no relevant article: report what each method still returns."""
    rows = []
    for row in unanswered:
        entry = {
            "qid": row["qid"],
            "question": row["question"],
            "rationale": row.get("rationale", ""),
            "methods": {},
        }
        for name, fn in search_fns.items():
            hits = fn(row["question"], k=k)
            entry["methods"][name] = [
                {"chunk_id": h["chunk_id"], "rank": h["rank"], "score": h["score"], "header": h.get("header")}
                for h in hits
            ]
        rows.append(entry)
    return rows


def main() -> None:
    qrels_path = ANN / "qrels.jsonl"
    if not qrels_path.exists():
        raise SystemExit(f"Falta {qrels_path}. Creá consultas anotadas primero.")
    qrels = load_qrels(qrels_path)

    answered = [r for r in qrels if r.get("has_answer", True) and r.get("relevant_ids")]
    unanswered = [r for r in qrels if not r.get("has_answer", True) or not r.get("relevant_ids")]

    # Guard: evaluation unit = article IDs only.
    bad = []
    for row in answered:
        for cid in row["relevant_ids"]:
            if cid.startswith("glosario_") or "glosario" in cid:
                bad.append((row["qid"], cid))
    if bad:
        raise SystemExit(f"qrels must use article IDs only; found glossary refs: {bad}")

    bm25, dense, chunks = build_indexes(include_glossary=False)
    glossary = load_glossary_chunks()

    def bm25_fn(q, k):
        return bm25.search(q, k)

    def dense_fn(q, k):
        return dense.search(q, k)

    def rrf_fn(q, k):
        return rrf_fuse([bm25.search(q, 20), dense.search(q, 20)], k=k)

    def bm25_glossary_fn(q, k):
        return bm25.search(reformulate_with_glossary(q, glossary), k)

    RESULTS.mkdir(parents=True, exist_ok=True)
    metrics = [
        evaluate("bm25", bm25_fn, answered),
        evaluate(f"dense:{dense.backend}", dense_fn, answered),
        evaluate("rrf", rrf_fn, answered),
        evaluate("bm25+glossary_reformulation", bm25_glossary_fn, answered),
    ]

    by_type: dict[str, list[dict]] = {}
    for row in answered:
        by_type.setdefault(row.get("type", "other"), []).append(row)
    per_type = {}
    for t, rows in sorted(by_type.items()):
        per_type[t] = [
            evaluate("bm25", bm25_fn, rows),
            evaluate(f"dense:{dense.backend}", dense_fn, rows),
            evaluate("rrf", rrf_fn, rows),
        ]

    unanswered_report = analyze_unanswered(
        {
            "bm25": bm25_fn,
            f"dense:{dense.backend}": dense_fn,
            "rrf": rrf_fn,
        },
        unanswered,
        k=5,
    )

    out = {
        "config": {
            "index": "articles_only",
            "n_chunks": len(chunks),
            "glossary_role": "query_reformulation_separate_variant",
            "metrics": ["Recall@k", f"MRR@{MRR_CUTOFF}"],
            "k_values": list(KS),
            "n_answered": len(answered),
            "n_unanswered": len(unanswered),
        },
        "metrics": metrics,
        "metrics_by_query_type": per_type,
        "unanswered_analysis": unanswered_report,
    }
    out_path = RESULTS / "retrieval_metrics.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"config": out["config"], "metrics": metrics}, ensure_ascii=False, indent=2))
    print(f"Escrito {out_path}")
    print(f"Unanswered analyzed: {len(unanswered_report)} (see JSON)")


if __name__ == "__main__":
    main()
