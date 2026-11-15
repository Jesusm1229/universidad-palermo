#!/usr/bin/env python3
"""Evalúa BM25 / dense / RRF con Recall@k y MRR sobre qrels."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from ingest import ROOT  # noqa: E402
from retrieve import build_indexes, rrf_fuse  # noqa: E402

ANN = ROOT / "data" / "annotations"
RESULTS = ROOT / "results"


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


def mrr(retrieved_ids: list[str], relevant: set[str]) -> float:
    for i, cid in enumerate(retrieved_ids, start=1):
        if cid in relevant:
            return 1.0 / i
    return 0.0


def evaluate(method: str, search_fn, qrels: list[dict], ks=(1, 3, 5, 10)) -> dict:
    recalls = {k: [] for k in ks}
    mrrs = []
    for row in qrels:
        relevant = set(row["relevant_ids"])
        hits = search_fn(row["question"], k=max(ks))
        ids = [h["chunk_id"] for h in hits]
        for k in ks:
            recalls[k].append(recall_at_k(ids, relevant, k))
        mrrs.append(mrr(ids, relevant))
    return {
        "method": method,
        "n_queries": len(qrels),
        **{f"recall@{k}": sum(recalls[k]) / len(recalls[k]) for k in ks},
        "mrr": sum(mrrs) / len(mrrs) if mrrs else 0.0,
    }


def main() -> None:
    qrels_path = ANN / "qrels.jsonl"
    if not qrels_path.exists():
        raise SystemExit(f"Falta {qrels_path}. Creá consultas anotadas primero.")
    qrels = load_qrels(qrels_path)
    bm25, dense, _ = build_indexes()

    def bm25_fn(q, k):
        return bm25.search(q, k)

    def dense_fn(q, k):
        return dense.search(q, k)

    def rrf_fn(q, k):
        return rrf_fuse([bm25.search(q, 20), dense.search(q, 20)], k=k)

    RESULTS.mkdir(parents=True, exist_ok=True)
    metrics = [
        evaluate("bm25", bm25_fn, qrels),
        evaluate(f"dense:{dense.backend}", dense_fn, qrels),
        evaluate("rrf", rrf_fn, qrels),
    ]
    out = RESULTS / "retrieval_metrics.json"
    out.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Escrito {out}")


if __name__ == "__main__":
    main()
