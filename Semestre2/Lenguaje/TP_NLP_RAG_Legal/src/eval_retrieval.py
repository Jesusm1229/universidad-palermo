#!/usr/bin/env python3
"""Evalúa BM25 / dense / RRF (+ variante glosario) con Recall@k y MRR@k."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from ingest import ROOT, load_glossary_chunks  # noqa: E402
from retrieve import (  # noqa: E402
    build_indexes,
    reformulate_with_glossary,
    rrf_fuse,
    save_index_meta,
)

ANN = ROOT / "data" / "annotations"
RESULTS = ROOT / "results"
KS = (1, 3, 5, 10)
MRR_CUTOFF = max(KS)  # MRR@10 — same pool as Recall@10
BOOTSTRAP_N = 2000
BOOTSTRAP_SEED = 42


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


def per_query_metrics(search_fns: dict, answered: list[dict]) -> list[dict]:
    """Per-query Recall@k / MRR@10 for every method."""
    rows = []
    for row in answered:
        relevant = set(row["relevant_ids"])
        entry = {
            "qid": row["qid"],
            "type": row.get("type", "other"),
            "question": row["question"],
            "relevant_ids": row["relevant_ids"],
            "methods": {},
        }
        for name, fn in search_fns.items():
            hits = fn(row["question"], k=max(KS))
            ids = [h["chunk_id"] for h in hits]
            entry["methods"][name] = {
                **{f"recall@{k}": recall_at_k(ids, relevant, k) for k in KS},
                f"mrr@{MRR_CUTOFF}": mrr_at_k(ids, relevant, MRR_CUTOFF),
                "top10": ids,
            }
        rows.append(entry)
    return rows


def bootstrap_ci(per_query: list[dict], methods: list[str], n_boot: int = BOOTSTRAP_N, seed: int = BOOTSTRAP_SEED) -> dict:
    """Percentile 95% CI of macro means by resampling queries."""
    rng = np.random.default_rng(seed)
    n = len(per_query)
    metric_keys = [f"recall@{k}" for k in KS] + [f"mrr@{MRR_CUTOFF}"]
    out: dict = {}
    for method in methods:
        out[method] = {}
        for mk in metric_keys:
            vals = np.array([row["methods"][method][mk] for row in per_query], dtype=float)
            boots = np.empty(n_boot, dtype=float)
            for i in range(n_boot):
                idx = rng.integers(0, n, n)
                boots[i] = vals[idx].mean()
            boots.sort()
            out[method][mk] = {
                "mean": float(vals.mean()),
                "ci95_low": float(np.quantile(boots, 0.025)),
                "ci95_high": float(np.quantile(boots, 0.975)),
                "n": n,
                "n_bootstrap": n_boot,
            }
    return out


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
    save_index_meta(dense, include_glossary=False)
    glossary = load_glossary_chunks()
    dense_method = f"dense:{dense.backend}"

    def bm25_fn(q, k):
        return bm25.search(q, k)

    def dense_fn(q, k):
        return dense.search(q, k)

    def rrf_fn(q, k):
        return rrf_fuse([bm25.search(q, 20), dense.search(q, 20)], k=k)

    def bm25_glossary_fn(q, k):
        return bm25.search(reformulate_with_glossary(q, glossary), k)

    search_fns = {
        "bm25": bm25_fn,
        dense_method: dense_fn,
        "rrf": rrf_fn,
        "bm25+glossary_reformulation": bm25_glossary_fn,
    }

    RESULTS.mkdir(parents=True, exist_ok=True)
    metrics = [evaluate(name, fn, answered) for name, fn in search_fns.items()]

    by_type: dict[str, list[dict]] = {}
    for row in answered:
        by_type.setdefault(row.get("type", "other"), []).append(row)
    per_type = {}
    for t, rows in sorted(by_type.items()):
        per_type[t] = [
            evaluate("bm25", bm25_fn, rows),
            evaluate(dense_method, dense_fn, rows),
            evaluate("rrf", rrf_fn, rows),
        ]

    unanswered_report = analyze_unanswered(
        {"bm25": bm25_fn, dense_method: dense_fn, "rrf": rrf_fn},
        unanswered,
        k=5,
    )
    per_query = per_query_metrics(search_fns, answered)
    ci = bootstrap_ci(per_query, list(search_fns.keys()))
    misses = [
        {
            "qid": row["qid"],
            "question": row["question"],
            "relevant_ids": row["relevant_ids"],
            "top10": row["methods"]["bm25"]["top10"],
        }
        for row in per_query
        if row["methods"]["bm25"]["recall@10"] == 0.0
    ]

    out = {
        "config": {
            "index": "articles_only",
            "n_chunks": len(chunks),
            "dense_backend": dense.backend,
            "model_name": dense.model_name,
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

    extended = {
        "config": {
            **out["config"],
            "spurious_chunk_ids": [
                "ley_24240_art_169",
                "ley_24240_art_2170",
                "ley_24240_art_2176",
                "ley_24240_art_2325",
            ],
            "tokenizer_note": "tokens matching [a-z0-9]+ with len>1; single-digit numbers discarded",
            "bootstrap": {"n": BOOTSTRAP_N, "seed": BOOTSTRAP_SEED, "alpha": 0.05},
        },
        "metrics": [
            {
                "method": m["method"],
                "n_queries": m["n_queries"],
                **{k: m[k] for k in [f"recall@{k}" for k in KS] + [f"mrr@{MRR_CUTOFF}"]},
            }
            for m in metrics
        ],
        "bootstrap_ci": ci,
        "metrics_by_query_type": per_type,
        "per_query": per_query,
        "bm25_complete_misses_top10": misses,
    }
    ext_path = RESULTS / "retrieval_metrics_extended.json"
    ext_path.write_text(json.dumps(extended, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({"config": out["config"], "metrics": metrics}, ensure_ascii=False, indent=2))
    print(f"Escrito {out_path}")
    print(f"Escrito {ext_path}")
    print(f"Unanswered analyzed: {len(unanswered_report)}")


if __name__ == "__main__":
    main()
