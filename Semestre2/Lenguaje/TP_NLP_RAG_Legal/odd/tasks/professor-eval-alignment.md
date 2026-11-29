# professor-eval-alignment

Objective: Align TP_NLP_RAG_Legal evaluation with Hernán's feedback (article unit, qrels design, glossary role, Recall@k + MRR@k, RRF as third variant).
Branch: local workspace · Delivery: ask-on-risk · Runner: `python -m unittest` + `python src/eval_retrieval.py`

## Specs

S1. Human: "just do the recomendadtion" — glossary as help to reformulate queries, not in the main evaluation index; if used, report as a separate variant.
S2. Human/professor: "mantené el artículo como unidad de evaluación" — qrels `relevant_ids` point only to article chunk IDs (ley/decreto), never `glosario_*`.
S3. Professor: include everyday-language queries, article-number searches, multi-relevant-article cases; unanswered queries analyzed separately; for each answered query indicate relevant articles and why.
S4. Professor: Use Recall@k and MRR; if MRR limited to top-k, state that cutoff. RRF as third variant. Search UI with scores/links is enough (no generation required).

## Tasks

- T1 [done] S1-S2 — article-only index (`include_glossary=False`) + `reformulate_with_glossary` — route: inline — evidence: tests OK
- T2 [done] S3 — `qrels.jsonl` 30 answered + 5 unanswered with types/rationales — route: inline
- T3 [done] S4 — `eval_retrieval.py` Recall@k + MRR@10, unanswered JSON, glossary variant — route: inline — `results/retrieval_metrics.json`
- T4 [done] S1-S4 — tests (7 OK), Streamlit, README/PROPUESTA/REVISION_PRUEBAS — route: inline

## Log

L1. Human: "ok, lets proceed now. just do the recomendadtion, pelase" after gap analysis of Hernán's approval email (Ley 24.240 + Decreto 1798/94; BM25 vs dense; optional RRF; qrels design as main point).
L2. 2026-11-23 — Glossary decision locked: reformulation variant (A). Main index = 144 articles. Eval: BM25 MRR@10≈0.60 > dense TF-IDF fallback ≈0.47; RRF third; glossary reform does not beat plain BM25 on this set. Dense still tfidf-fallback on Python 3.14.

