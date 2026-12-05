# Versions and run configuration

Record of the **measured** local run that produced `results/retrieval_metrics*.json` and `docs/PAPER.pdf` (2026-12-05).

## Software

| Component | Version |
|---|---|
| Python | 3.x (project `.venv`) |
| rank-bm25 | 0.2.2 |
| numpy | 2.5.4 |
| scikit-learn | 1.9.1 |
| streamlit | 1.67.0 |
| sentence-transformers | 6.3.0 |
| torch | 2.15.0 |
| transformers | 5.24.0 |

Install baseline: `requirements.txt`. Exact pins above come from `pip freeze` in the evaluation environment.

## Model / “API”

| Item | Value |
|---|---|
| Dense model | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| Backend declared | `sentence-transformers` (`data/processed/index_meta.json`) |
| Paid API | none |
| Hugging Face download | authenticated local token when needed |
| Cost of measured run | **USD 0** (local CPU encode of 144 articles) |
| Fallback if model missing | TF-IDF (`tfidf-fallback`), declared, not reported as embeddings |

## Retrieval parameters

| Method | Parameters |
|---|---|
| BM25 | `BM25Okapi` defaults: $k_1=1.5$, $b=0.75$, $\varepsilon=0.25$ |
| Dense | `normalize_embeddings=True`; rank by cosine (dot of L2-normalized vectors) |
| RRF | $k_{\mathrm{rrf}}=60$; fuse BM25 top-20 + dense top-20 |
| Glossary variant | query reformulation only; glossary **not** in eval index |

## Evaluation protocol

| Item | Value |
|---|---|
| Index | articles only (Ley + Decreto), $n=144$ |
| Answered queries | 30 |
| Unanswered (analyzed apart) | 5 |
| Metrics | Recall@{1,3,5,10}, MRR@10 |
| Bootstrap | $B=2000$, seed **42**, 95% percentile CI |
| Train/test split | none (no learned ranker) |
| Prompts | none (no LLM generation in the measured pipeline) |
