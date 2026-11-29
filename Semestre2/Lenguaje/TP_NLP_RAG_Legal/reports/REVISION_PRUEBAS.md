# Revisión y pruebas — 2026-11-23

Alineación con feedback de Hernán (tema/alcance aprobados).

## Decisiones de evaluación

| Tema | Decisión |
|---|---|
| Unidad de evaluación | **Artículo** (Ley 24.240 + Decreto 1798/94) |
| Glosario | **Reformulación de consultas** (variante `bm25+glossary_reformulation`); **no** entra al índice de métricas principales |
| Métodos | BM25 · dense · **RRF** (tercera) · BM25+glosario |
| Métricas | Recall@k (k∈{1,3,5,10}) y **MRR@10** (mismo corte) |
| Unanswered | 5 consultas sin respuesta en el corpus; analizadas aparte en `results/retrieval_metrics.json` |
| Producto | Buscador Streamlit con scores y enlaces (sin generación) |

## Qrels

Archivo: `data/annotations/qrels.jsonl`

- 30 consultas **con respuesta** (`has_answer: true`) con `relevant_ids` solo de artículos y campo `rationale`.
- Tipos: `everyday`, `article_number`, `multi_relevant`, `definitional`.
- 5 consultas **sin respuesta** (`unanswered`): IVA, divorcio, CCyC internacional, horario municipal, millas aéreas.

## Unit tests

```
Ran 7 tests … OK
```

## Métricas (30 consultas con respuesta, índice 144 artículos)

| Método | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.39 | 0.61 | 0.65 | **0.77** | **0.60** |
| Dense TF-IDF (fallback) | 0.32 | 0.46 | 0.51 | 0.61 | 0.47 |
| RRF | 0.38 | 0.47 | 0.52 | 0.72 | 0.55 |
| BM25 + glosario (reform.) | 0.36 | 0.56 | 0.62 | 0.70 | 0.55 |

Dense sigue siendo **TF-IDF fallback** si `sentence-transformers` no instala en el Python del entorno (p. ej. 3.14). Queda registrado en `data/processed/index_meta.json`.

## Notas / casos límite

1. **Art. 11 (garantía)** llega incompleto desde el HTML InfoLEG (párrafos observados). Las qrels de garantía usan arts. 14–16 con texto usable.
2. Sin stemming, morfología ciudadana (“solidariamente” vs “solidaria”) sigue siendo un riesgo para BM25; conviene dense real o stemmer.
3. Consultas **sin respuesta** aún pueden devolver top-k; el informe las lista para discutir umbral / abstención (fuera del alcance mínimo del producto).
4. Chunks espurios tipo `ley_24240_art_2325` (referencias al Código Civil embebidas en el HTML) existen en el parseo; no se usan como gold en qrels.

## App

`streamlit run app/streamlit_app.py` — índice de artículos; motor extra **BM25 + glosario (reformulación)**.
