# TP NLP — RAG legal acotado (Ley 24.240)

Universidad de Palermo · Procesamiento del Lenguaje Natural (2026)

**Estudiante:** Jesús Medina · jesusmedina1229@gmail.com  
**Línea:** 7 · RAG y evaluación de recuperación  
**Modalidad:** A · Implementación  

Pregunta: ¿BM25 o recuperación densa recupera mejor artículos de un corpus legal acotado en español?

> **Disclaimer:** no es asesoramiento jurídico. Verificar siempre el texto en InfoLEG.

## Corpus

| Documento | Fuente |
|---|---|
| Ley 24.240 (texto actualizado) | [InfoLEG](https://servicios.infoleg.gob.ar/infolegInternet/anexos/0-4999/638/texact.htm) |
| Decreto 1798/94 | [InfoLEG](https://servicios.infoleg.gob.ar/infolegInternet/anexos/10000-14999/13734/texact.htm) |
| Glosario | `data/raw/glosario.md` |

Técnicas inspiradas en [NirDiamant/RAG_Techniques](https://github.com/NirDiamant/RAG_Techniques).

## Setup local

```bash
cd TP_NLP_RAG_Legal
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1) Chunks por artículo
python src/ingest.py

# 2) Probar recuperación
python src/retrieve.py

# 3) Métricas (qrels de ejemplo en data/annotations/)
python src/eval_retrieval.py

# 4) App
streamlit run app/streamlit_app.py
```

Si `sentence-transformers` no está disponible, el índice denso usa **TF-IDF** como fallback (queda registrado en `data/processed/index_meta.json`).

## Propuesta

Texto para el formulario: [`docs/PROPUESTA.md`](docs/PROPUESTA.md)  
Formulario: https://forms.gle/2qvU3mEoU7vo8Jvx6 (límite 17/11/2026).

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
```
