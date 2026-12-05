# TP NLP — RAG legal acotado (Ley 24.240)

Universidad de Palermo · Procesamiento del Lenguaje Natural (2026)

**Estudiante:** Jesús Medina · jesusmedina1229@gmail.com  
**Línea:** 7 · RAG y evaluación de recuperación  
**Modalidad:** A · Implementación  

Pregunta: ¿BM25 o recuperación densa recupera mejor artículos de un corpus legal acotado en español?

> **Disclaimer:** no es asesoramiento jurídico. Verificar siempre el texto en InfoLEG.

## Corpus

| Documento | Rol |
|---|---|
| Ley 24.240 (texto actualizado) | Índice de evaluación ([InfoLEG](https://servicios.infoleg.gob.ar/infolegInternet/anexos/0-4999/638/texact.htm)) |
| Decreto 1798/94 | Índice de evaluación ([InfoLEG](https://servicios.infoleg.gob.ar/infolegInternet/anexos/10000-14999/13734/texact.htm)) |
| Glosario (`data/raw/glosario.md`) | **Reformulación de consultas** (variante aparte; no entra al índice de métricas principales) |

Unidad de evaluación: **artículo**.

Técnicas inspiradas en [NirDiamant/RAG_Techniques](https://github.com/NirDiamant/RAG_Techniques).

## Setup local

```bash
cd TP_NLP_RAG_Legal
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Hugging Face auth (needed to download MiniLM if anonymous access is blocked)
# huggingface-cli login
# or: export HF_TOKEN=...

# 1) Chunks por artículo (+ glosario guardado, filtrado en eval)
python src/ingest.py

# 2) Probar recuperación (índice artículos) — prints dense backend
python src/retrieve.py

# 3) Métricas: Recall@k + MRR@10; unanswered; extended (per-query + bootstrap)
python src/eval_retrieval.py

# 4) App (prefer project-root entry for Streamlit Cloud)
streamlit run streamlit_app.py
# local alternative: streamlit run app/streamlit_app.py
```

### Streamlit Community Cloud

- Repository: `Jesusm1229/universidad-palermo`
- Branch: `main`
- Main file path: `Semestre2/Lenguaje/TP_NLP_RAG_Legal/streamlit_app.py`
- Access: **Public** (so the professor can open the URL without signing in)

Dense backend: `sentence-transformers` with `paraphrase-multilingual-MiniLM-L12-v2` when the model loads.
If download/import fails, the code falls back to **TF-IDF** and records it in `data/processed/index_meta.json` (never reported as embeddings).

## Evaluación (alineada a feedback de cátedra)

- Qrels en `data/annotations/qrels.jsonl`: `type`, `has_answer`, `relevant_ids` (solo artículos), `rationale`.
- Métodos: BM25, dense (MiniLM), RRF, y **BM25 + glosario (reformulación)** como variante separada.
- Resultados: `results/retrieval_metrics.json` y `results/retrieval_metrics_extended.json` (por consulta + bootstrap 2000).

## Propuesta

Texto: [`docs/PROPUESTA.md`](docs/PROPUESTA.md)

## Estructura

```
TP_NLP_RAG_Legal/
  data/raw/           # HTML oficiales + glosario
  data/processed/     # chunks.jsonl
  data/annotations/   # qrels.jsonl
  src/                # ingest, retrieve, eval
  app/streamlit_app.py
  docs/PROPUESTA.md
  results/            # métricas
  odd/tasks/          # logbook ODD del feature de evaluación
```
