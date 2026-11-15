# Revisión y pruebas — 2026-11-08

## Bugs encontrados y corregidos

1. **Header contextual contaminaba el índice**  
   Cada chunk repetía “Ley 24.240 — Defensa del Consumidor…”, así BM25/TF-IDF confundían consultas con la palabra “ley/consumidor”.  
   **Fix:** `search_text` = `Art. N` + cuerpo; header largo solo para UI.

2. **Art. 40 pisado por Art. 40 bis**  
   El regex capturaba solo el número; el dedupe por `art_40` guardaba el texto del *bis* (“daño directo”) y perdía “responsabilidad solidaria”.  
   **Fix:** sufijos `bis/ter/quater` en `chunk_id` (`ley_24240_art_40_bis`). Chunks ley: 70 → **78**.

3. **Stopwords ES** en tokenización BM25 (qué, es, un, según, la…).

## Unit tests (`tests/test_retrieval.py`)

```
Ran 5 tests … OK
```

- conteo de chunks / IDs gold  
- art. 1 en top-3 para “¿Qué es un consumidor…?”  
- art. 40 no es 40 bis  
- qrels referencian IDs existentes  
- “responsabilidad solidaria” recupera art. 40 o glosario_07  

## Métricas qrels (15 consultas) — post-fix

| Método | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.37 | 0.67 | 0.67 | 0.70 | **0.64** |
| Dense TF-IDF (fallback) | 0.27 | 0.53 | 0.53 | 0.70 | 0.52 |
| RRF | 0.37 | 0.53 | 0.67 | 0.70 | 0.60 |

Antes del fix de headers: BM25 MRR ≈ 0.46.  
Dense aún es **TF-IDF fallback** (Python 3.14 no instaló `sentence-transformers`).

## Caso límite documentable

Sin stemming, “solidariamente” ≠ “solidaria”. Las consultas ciudadanas con morfología distinta pueden fallar hasta que haya dense embeddings o un stemmer.

## App UI (Playwright)

URL: `http://127.0.0.1:8501`

- Carga: título **RAG Legal · Defensa del Consumidor**, **154 chunks**, backend `tfidf-fallback`.
- Click ejemplo *“¿Quién se considera consumidor…?”* con motor **Comparar**:
  - **BM25 #1** = Ley 24.240 · Art. 1 (score ≈ 5.01)
  - **Dense #1** = Ley 24.240 · Art. 1 (score ≈ 0.19)
- Disclaimer y links InfoLEG visibles.

Screenshot: capturado vía Playwright (`tp-rag-legal-compare.png`).
