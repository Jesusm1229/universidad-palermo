# TP NLP — RAG legal acotado (Ley 24.240)

Universidad de Palermo · Procesamiento del Lenguaje Natural (2026)

**Estudiante:** Jesús Medina · jesusmedina1229@gmail.com  
**Línea:** 7 · RAG y evaluación de recuperación  
**Modalidad:** A · Implementación  

Pregunta: ¿BM25 o *dense retrieval* (MiniLM) recupera mejor artículos de un corpus legal acotado en español?

> **Disclaimer:** no es asesoramiento jurídico. Verificar siempre el texto en InfoLEG.

## Demo (online)

Aplicación Streamlit desplegada (buscador con scores y enlaces InfoLEG):

**https://universidad-palermo-gwgyegr4raccynjdazfqv3.streamlit.app/**

Paper PDF: [`docs/PAPER.pdf`](docs/PAPER.pdf)

## Corpus y obtención de datos

| Documento | Rol | Cómo obtenerlo |
|---|---|---|
| Ley 24.240 (texto actualizado) | Índice de evaluación | InfoLEG: https://servicios.infoleg.gob.ar/infolegInternet/anexos/0-4999/638/texact.htm |
| Decreto 1798/94 | Índice de evaluación | InfoLEG: https://servicios.infoleg.gob.ar/infolegInternet/anexos/10000-14999/13734/texact.htm |
| Glosario (`data/raw/glosario.md`) | Reformulación de consultas (no entra al índice de métricas) | Incluido en el repo |

Una copia local ya está en `data/raw/` (HTML + texto). Fechas y URLs: [`data/raw/SOURCES.md`](data/raw/SOURCES.md).  
El corpus es norma pública argentina: no hay PII que anonimizar.

Unidad de evaluación: **artículo**.

## Setup local

```bash
git clone https://github.com/Jesusm1229/universidad-palermo-nlp-rag-legal.git
cd universidad-palermo-nlp-rag-legal
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Hugging Face auth (si la descarga anónima de MiniLM falla con HTTP 403)
# huggingface-cli login
# o: export HF_TOKEN=...
```

Versiones usadas en la corrida medida: [`docs/VERSIONS.md`](docs/VERSIONS.md).

## Ejemplo extremo a extremo (reproducir métricas)

```bash
# 1) Chunks por artículo (+ glosario guardado, filtrado en eval)
python src/ingest.py

# 2) Probar recuperación (imprime backend dense)
python src/retrieve.py

# 3) Métricas globales + extended (per-query + bootstrap seed=42, B=2000)
python src/eval_retrieval.py

# 4) Demo local
streamlit run streamlit_app.py
```

Salidas esperadas:

- `data/processed/chunks.jsonl`, `data/processed/index_meta.json`
- `results/retrieval_metrics.json`
- `results/retrieval_metrics_extended.json`

Notebook de humo (misma API de recuperación): [`notebooks/demo_retrieval.ipynb`](notebooks/demo_retrieval.ipynb).

### Streamlit Community Cloud (re-deploy)

- Repository: `Jesusm1229/universidad-palermo-nlp-rag-legal`
- Branch: `main`
- Main file path: `streamlit_app.py`
- Access: **Public**

Dense backend: `sentence-transformers` / `paraphrase-multilingual-MiniLM-L12-v2` cuando el modelo carga.  
Si falla, el código cae a **TF-IDF** y lo declara en `index_meta.json` (nunca se reporta como embeddings).

## Evaluación

- Qrels: `data/annotations/qrels.jsonl` (`type`, `has_answer`, `relevant_ids`, `rationale`)
- Métodos: BM25, MiniLM, RRF, BM25+glosario (reformulación)
- Parámetros clave: BM25Okapi defaults; RRF `k=60`, pool 20; bootstrap seed `42`
- APIs de pago: **ninguna**. MiniLM se descarga de Hugging Face (costo $0 en la corrida local documentada)

## Estructura

```
universidad-palermo-nlp-rag-legal/
  data/raw/           # HTML oficiales + glosario + SOURCES.md
  data/processed/     # chunks.jsonl, index_meta.json
  data/annotations/   # qrels.jsonl
  src/                # ingest, retrieve, eval
  notebooks/          # demo extremo a extremo
  streamlit_app.py    # demo
  docs/PAPER.pdf      # informe
  results/            # métricas JSON
  tests/
```
