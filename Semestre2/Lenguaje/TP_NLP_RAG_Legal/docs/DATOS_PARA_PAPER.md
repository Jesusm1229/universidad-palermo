# Datos literales para expandir el paper

Fuente: repo local `Semestre2/Lenguaje/TP_NLP_RAG_Legal`.
Generado: 2026-12-05.
Regla: todo lo entre fences es copia literal del archivo indicado. No hay cifras inventadas.

## Estado del experimento (hechos del repo)

- Dense backend registrado: `tfidf-fallback` (no embeddings reales en la corrida principal).
- Modelo intentado: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.
- Chunks indexados: 144; glosario no entra al índice de métricas.
- `retrieval_metrics.json` **no** incluye desglose por consulta individual; solo `metrics` global, `metrics_by_query_type` y `unanswered_analysis`.
- DeepEval: no implementado.
- Demo Streamlit: https://universidad-palermo-gwgyegr4raccynjdazfqv3.streamlit.app/
- Repo GitHub (si Claude puede leerlo): `Jesusm1229/universidad-palermo` (ruta del TP: `Semestre2/Lenguaje/TP_NLP_RAG_Legal`).

## Huecos para Claude (no rellenar)

- Sin métricas por `query_id` en el JSON actual.
- Sin corrida con embeddings reales (403 HuggingFace).
- Formato de cátedra (portada, legajo, normas de citado, si el límite 7–8 incluye referencias): **no está en el repo**; preguntar al usuario.
- Legajo en `PROPUESTA.md`: placeholder sin completar.

## Archivo: `data/processed/index_meta.json`

```json
{
  "dense_backend": "tfidf-fallback",
  "model_name": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
  "n_chunks": 144,
  "include_glossary": false,
  "glossary_role": "query_reformulation_variant"
}
```

## Archivo: `results/retrieval_metrics.json` (completo)

```json
{
  "config": {
    "index": "articles_only",
    "n_chunks": 144,
    "glossary_role": "query_reformulation_separate_variant",
    "metrics": [
      "Recall@k",
      "MRR@10"
    ],
    "k_values": [
      1,
      3,
      5,
      10
    ],
    "n_answered": 30,
    "n_unanswered": 5
  },
  "metrics": [
    {
      "method": "bm25",
      "n_queries": 30,
      "index": "articles_only",
      "mrr_cutoff": 10,
      "recall@1": 0.3944444444444445,
      "recall@3": 0.611111111111111,
      "recall@5": 0.65,
      "recall@10": 0.7666666666666667,
      "mrr@10": 0.5956481481481481
    },
    {
      "method": "dense:tfidf-fallback",
      "n_queries": 30,
      "index": "articles_only",
      "mrr_cutoff": 10,
      "recall@1": 0.31666666666666665,
      "recall@3": 0.45555555555555555,
      "recall@5": 0.5055555555555555,
      "recall@10": 0.6055555555555556,
      "mrr@10": 0.4709656084656084
    },
    {
      "method": "rrf",
      "n_queries": 30,
      "index": "articles_only",
      "mrr_cutoff": 10,
      "recall@1": 0.3777777777777778,
      "recall@3": 0.4722222222222222,
      "recall@5": 0.5222222222222223,
      "recall@10": 0.7222222222222222,
      "mrr@10": 0.5454497354497355
    },
    {
      "method": "bm25+glossary_reformulation",
      "n_queries": 30,
      "index": "articles_only",
      "mrr_cutoff": 10,
      "recall@1": 0.3611111111111111,
      "recall@3": 0.5611111111111111,
      "recall@5": 0.6166666666666667,
      "recall@10": 0.7,
      "mrr@10": 0.5503703703703704
    }
  ],
  "metrics_by_query_type": {
    "article_number": [
      {
        "method": "bm25",
        "n_queries": 6,
        "index": "articles_only",
        "mrr_cutoff": 10,
        "recall@1": 0.3333333333333333,
        "recall@3": 0.6666666666666666,
        "recall@5": 0.6666666666666666,
        "recall@10": 0.8333333333333334,
        "mrr@10": 0.49074074074074076
      },
      {
        "method": "dense:tfidf-fallback",
        "n_queries": 6,
        "index": "articles_only",
        "mrr_cutoff": 10,
        "recall@1": 0.3333333333333333,
        "recall@3": 0.3333333333333333,
        "recall@5": 0.3333333333333333,
        "recall@10": 0.5,
        "mrr@10": 0.35185185185185186
      },
      {
        "method": "rrf",
        "n_queries": 6,
        "index": "articles_only",
        "mrr_cutoff": 10,
        "recall@1": 0.3333333333333333,
        "recall@3": 0.3333333333333333,
        "recall@5": 0.3333333333333333,
        "recall@10": 0.8333333333333334,
        "mrr@10": 0.40343915343915343
      }
    ],
    "definitional": [
      {
        "method": "bm25",
        "n_queries": 6,
        "index": "articles_only",
        "mrr_cutoff": 10,
        "recall@1": 0.6666666666666666,
        "recall@3": 0.6666666666666666,
        "recall@5": 0.6666666666666666,
        "recall@10": 0.8333333333333334,
        "mrr@10": 0.6875
      },
      {
        "method": "dense:tfidf-fallback",
        "n_queries": 6,
        "index": "articles_only",
        "mrr_cutoff": 10,
        "recall@1": 0.6666666666666666,
        "recall@3": 0.6666666666666666,
        "recall@5": 0.6666666666666666,
        "recall@10": 0.8333333333333334,
        "mrr@10": 0.6944444444444445
      },
      {
        "method": "rrf",
        "n_queries": 6,
        "index": "articles_only",
        "mrr_cutoff": 10,
        "recall@1": 0.6666666666666666,
        "recall@3": 0.6666666666666666,
        "recall@5": 0.6666666666666666,
        "recall@10": 0.8333333333333334,
        "mrr@10": 0.6944444444444445
      }
    ],
    "everyday": [
      {
        "method": "bm25",
        "n_queries": 12,
        "index": "articles_only",
        "mrr_cutoff": 10,
        "recall@1": 0.3333333333333333,
        "recall@3": 0.625,
        "recall@5": 0.6666666666666666,
        "recall@10": 0.75,
        "mrr@10": 0.5416666666666666
      },
      {
        "method": "dense:tfidf-fallback",
        "n_queries": 12,
        "index": "articles_only",
        "mrr_cutoff": 10,
        "recall@1": 0.20833333333333334,
        "recall@3": 0.4583333333333333,
        "recall@5": 0.5416666666666666,
        "recall@10": 0.5416666666666666,
        "mrr@10": 0.3819444444444444
      },
      {
        "method": "rrf",
        "n_queries": 12,
        "index": "articles_only",
        "mrr_cutoff": 10,
        "recall@1": 0.3333333333333333,
        "recall@3": 0.4583333333333333,
        "recall@5": 0.5416666666666666,
        "recall@10": 0.6666666666666666,
        "mrr@10": 0.48333333333333334
      }
    ],
    "multi_relevant": [
      {
        "method": "bm25",
        "n_queries": 6,
        "index": "articles_only",
        "mrr_cutoff": 10,
        "recall@1": 0.3055555555555555,
        "recall@3": 0.47222222222222227,
        "recall@5": 0.5833333333333334,
        "recall@10": 0.6666666666666666,
        "mrr@10": 0.7166666666666667
      },
      {
        "method": "dense:tfidf-fallback",
        "n_queries": 6,
        "index": "articles_only",
        "mrr_cutoff": 10,
        "recall@1": 0.16666666666666666,
        "recall@3": 0.3611111111111111,
        "recall@5": 0.4444444444444444,
        "recall@10": 0.611111111111111,
        "mrr@10": 0.5446428571428571
      },
      {
        "method": "rrf",
        "n_queries": 6,
        "index": "articles_only",
        "mrr_cutoff": 10,
        "recall@1": 0.2222222222222222,
        "recall@3": 0.4444444444444444,
        "recall@5": 0.5277777777777778,
        "recall@10": 0.611111111111111,
        "mrr@10": 0.6626984126984127
      }
    ]
  },
  "unanswered_analysis": [
    {
      "qid": "u01",
      "question": "¿Cuál es la alícuota del IVA para electrodomésticos en 2026?",
      "rationale": "Fuera del corpus: tributario/IVA no está en Ley 24.240 ni Decreto 1798/94.",
      "methods": {
        "bm25": [
          {
            "chunk_id": "decreto_1798_94_art_47",
            "rank": 1,
            "score": 7.990543904105207,
            "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 47"
          },
          {
            "chunk_id": "decreto_1798_94_art_66",
            "rank": 2,
            "score": 0.0,
            "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 66"
          },
          {
            "chunk_id": "decreto_1798_94_art_64",
            "rank": 3,
            "score": 0.0,
            "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 64"
          },
          {
            "chunk_id": "decreto_1798_94_art_65",
            "rank": 4,
            "score": 0.0,
            "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 65"
          },
          {
            "chunk_id": "decreto_1798_94_art_62",
            "rank": 5,
            "score": 0.0,
            "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 62"
          }
        ],
        "dense:tfidf-fallback": [
          {
            "chunk_id": "decreto_1798_94_art_47",
            "rank": 1,
            "score": 0.22129966374548685,
            "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 47"
          },
          {
            "chunk_id": "ley_24240_art_32",
            "rank": 2,
            "score": 0.12065991606477884,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 32"
          },
          {
            "chunk_id": "ley_24240_art_30",
            "rank": 3,
            "score": 0.11894438776208768,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 30"
          },
          {
            "chunk_id": "ley_24240_art_36",
            "rank": 4,
            "score": 0.1146959858965613,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 36"
          },
          {
            "chunk_id": "ley_24240_art_2",
            "rank": 5,
            "score": 0.09605265198887777,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 2"
          }
        ],
        "rrf": [
          {
            "chunk_id": "decreto_1798_94_art_47",
            "rank": 1,
            "score": 0.03278688524590164,
            "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 47"
          },
          {
            "chunk_id": "decreto_1798_94_art_66",
            "rank": 2,
            "score": 0.016129032258064516,
            "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 66"
          },
          {
            "chunk_id": "ley_24240_art_32",
            "rank": 3,
            "score": 0.016129032258064516,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 32"
          },
          {
            "chunk_id": "decreto_1798_94_art_64",
            "rank": 4,
            "score": 0.015873015873015872,
            "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 64"
          },
          {
            "chunk_id": "ley_24240_art_30",
            "rank": 5,
            "score": 0.015873015873015872,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 30"
          }
        ]
      }
    },
    {
      "qid": "u02",
      "question": "¿Cómo divorciarme de mutuo acuerdo en CABA?",
      "rationale": "Fuera del corpus: derecho de familia, no defensa del consumidor.",
      "methods": {
        "bm25": [
          {
            "chunk_id": "decreto_1798_94_art_49",
            "rank": 1,
            "score": 4.362388584457155,
            "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 49"
          },
          {
            "chunk_id": "ley_24240_art_54_bis",
            "rank": 2,
            "score": 3.175345988849617,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 54 bis"
          },
          {
            "chunk_id": "ley_24240_art_54",
            "rank": 3,
            "score": 2.4058456737296727,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 54"
          },
          {
            "chunk_id": "decreto_1798_94_art_45",
            "rank": 4,
            "score": 2.306381173197183,
            "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 45"
          },
          {
            "chunk_id": "ley_24240_art_58",
            "rank": 5,
            "score": 2.2889811091609547,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 58"
          }
        ],
        "dense:tfidf-fallback": [
          {
            "chunk_id": "ley_24240_art_43",
            "rank": 1,
            "score": 0.16996289200262082,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 43"
          },
          {
            "chunk_id": "decreto_1798_94_art_49",
            "rank": 2,
            "score": 0.16879698048269706,
            "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 49"
          },
          {
            "chunk_id": "ley_24240_art_54_bis",
            "rank": 3,
            "score": 0.16786679886444345,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 54 bis"
          },
          {
            "chunk_id": "ley_24240_art_54",
            "rank": 4,
            "score": 0.1534783388361144,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 54"
          },
          {
            "chunk_id": "ley_24240_art_45",
            "rank": 5,
            "score": 0.1431180549955231,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 45"
          }
        ],
        "rrf": [
          {
            "chunk_id": "decreto_1798_94_art_49",
            "rank": 1,
            "score": 0.03252247488101534,
            "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 49"
          },
          {
            "chunk_id": "ley_24240_art_54_bis",
            "rank": 2,
            "score": 0.03200204813108039,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 54 bis"
          },
          {
            "chunk_id": "ley_24240_art_43",
            "rank": 3,
            "score": 0.031544957774465976,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 43"
          },
          {
            "chunk_id": "ley_24240_art_54",
            "rank": 4,
            "score": 0.03149801587301587,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 54"
          },
          {
            "chunk_id": "decreto_1798_94_art_45",
            "rank": 5,
            "score": 0.030776515151515152,
            "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 45"
          }
        ]
      }
    },
    {
      "qid": "u03",
      "question": "¿Qué dice el Código Civil y Comercial sobre la compraventa internacional?",
      "rationale": "Fuera del corpus acotado: no indexamos el CCyC ni compraventa internacional.",
      "methods": {
        "bm25": [
          {
            "chunk_id": "ley_24240_art_2176",
            "rank": 1,
            "score": 10.36392825179464,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 2176"
          },
          {
            "chunk_id": "ley_24240_art_2170",
            "rank": 2,
            "score": 9.1180795101906,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 2170"
          },
          {
            "chunk_id": "ley_24240_art_2325",
            "rank": 3,
            "score": 4.5436832446913815,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 2325"
          },
          {
            "chunk_id": "ley_24240_art_52_bis",
            "rank": 4,
            "score": 3.9863202217873446,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 52 bis"
          },
          {
            "chunk_id": "ley_24240_art_32",
            "rank": 5,
            "score": 3.518911773808938,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 32"
          }
        ],
        "dense:tfidf-fallback": [
          {
            "chunk_id": "ley_24240_art_2176",
            "rank": 1,
            "score": 0.2766521300559418,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 2176"
          },
          {
            "chunk_id": "ley_24240_art_2170",
            "rank": 2,
            "score": 0.16120565118118058,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 2170"
          },
          {
            "chunk_id": "ley_24240_art_32",
            "rank": 3,
            "score": 0.07252116381456772,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 32"
          },
          {
            "chunk_id": "ley_24240_art_2325",
            "rank": 4,
            "score": 0.07141402918752406,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 2325"
          },
          {
            "chunk_id": "ley_24240_art_3",
            "rank": 5,
            "score": 0.06730663276527044,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 3"
          }
        ],
        "rrf": [
          {
            "chunk_id": "ley_24240_art_2176",
            "rank": 1,
            "score": 0.03278688524590164,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 2176"
          },
          {
            "chunk_id": "ley_24240_art_2170",
            "rank": 2,
            "score": 0.03225806451612903,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 2170"
          },
          {
            "chunk_id": "ley_24240_art_2325",
            "rank": 3,
            "score": 0.03149801587301587,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 2325"
          },
          {
            "chunk_id": "ley_24240_art_32",
            "rank": 4,
            "score": 0.03125763125763126,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 32"
          },
          {
            "chunk_id": "ley_24240_art_52_bis",
            "rank": 5,
            "score": 0.03055037313432836,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 52 bis"
          }
        ]
      }
    },
    {
      "qid": "u04",
      "question": "¿Cuál es el horario de atención de Defensa del Consumidor en mi municipio?",
      "rationale": "Dato operativo local no contenido en los textos legales del corpus.",
      "methods": {
        "bm25": [
          {
            "chunk_id": "ley_24240_art_27",
            "rank": 1,
            "score": 4.72775083301594,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 27"
          },
          {
            "chunk_id": "ley_24240_art_25",
            "rank": 2,
            "score": 3.871298767370158,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 25"
          },
          {
            "chunk_id": "decreto_1798_94_art_52",
            "rank": 3,
            "score": 3.443419113727812,
            "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 52"
          },
          {
            "chunk_id": "ley_24240_art_4",
            "rank": 4,
            "score": 3.2029098075065137,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 4"
          },
          {
            "chunk_id": "ley_24240_art_1",
            "rank": 5,
            "score": 3.1227075196991043,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 1"
          }
        ],
        "dense:tfidf-fallback": [
          {
            "chunk_id": "ley_24240_art_4",
            "rank": 1,
            "score": 0.16497996947621055,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 4"
          },
          {
            "chunk_id": "ley_24240_art_3",
            "rank": 2,
            "score": 0.14634568354720728,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 3"
          },
          {
            "chunk_id": "decreto_1798_94_art_45",
            "rank": 3,
            "score": 0.13312724684895696,
            "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 45"
          },
          {
            "chunk_id": "ley_24240_art_36",
            "rank": 4,
            "score": 0.1319185128991464,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 36"
          },
          {
            "chunk_id": "ley_24240_art_25",
            "rank": 5,
            "score": 0.13114795614093513,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 25"
          }
        ],
        "rrf": [
          {
            "chunk_id": "ley_24240_art_4",
            "rank": 1,
            "score": 0.032018442622950824,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 4"
          },
          {
            "chunk_id": "ley_24240_art_25",
            "rank": 2,
            "score": 0.0315136476426799,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 25"
          },
          {
            "chunk_id": "ley_24240_art_3",
            "rank": 3,
            "score": 0.03128054740957967,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 3"
          },
          {
            "chunk_id": "decreto_1798_94_art_45",
            "rank": 4,
            "score": 0.030158730158730156,
            "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 45"
          },
          {
            "chunk_id": "ley_24240_art_37",
            "rank": 5,
            "score": 0.03007688828584351,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 37"
          }
        ]
      }
    },
    {
      "qid": "u05",
      "question": "¿Puedo reclamar millas de Aerolíneas Argentinas vencidas por la pandemia?",
      "rationale": "Caso fáctico/sectorial específico ausente del corpus normativo acotado.",
      "methods": {
        "bm25": [
          {
            "chunk_id": "decreto_1798_94_art_52",
            "rank": 1,
            "score": 4.793299535964397,
            "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 52"
          },
          {
            "chunk_id": "ley_24240_art_25",
            "rank": 2,
            "score": 2.1264995133079565,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 25"
          },
          {
            "chunk_id": "ley_24240_art_31",
            "rank": 3,
            "score": 1.2127834474528296,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 31"
          },
          {
            "chunk_id": "decreto_1798_94_art_66",
            "rank": 4,
            "score": 0.0,
            "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 66"
          },
          {
            "chunk_id": "decreto_1798_94_art_62",
            "rank": 5,
            "score": 0.0,
            "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 62"
          }
        ],
        "dense:tfidf-fallback": [
          {
            "chunk_id": "ley_24240_art_47",
            "rank": 1,
            "score": 0.1724350040541788,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 47"
          },
          {
            "chunk_id": "ley_24240_art_25",
            "rank": 2,
            "score": 0.1648333486611543,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 25"
          },
          {
            "chunk_id": "ley_24240_art_50",
            "rank": 3,
            "score": 0.1501260366612601,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 50"
          },
          {
            "chunk_id": "decreto_1798_94_art_10",
            "rank": 4,
            "score": 0.13159999240006878,
            "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 10"
          },
          {
            "chunk_id": "decreto_1798_94_art_17",
            "rank": 5,
            "score": 0.13141039152366654,
            "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 17"
          }
        ],
        "rrf": [
          {
            "chunk_id": "ley_24240_art_25",
            "rank": 1,
            "score": 0.03225806451612903,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 25"
          },
          {
            "chunk_id": "decreto_1798_94_art_52",
            "rank": 2,
            "score": 0.03131881575727918,
            "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 52"
          },
          {
            "chunk_id": "ley_24240_art_31",
            "rank": 3,
            "score": 0.030158730158730156,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 31"
          },
          {
            "chunk_id": "ley_24240_art_47",
            "rank": 4,
            "score": 0.01639344262295082,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 47"
          },
          {
            "chunk_id": "ley_24240_art_50",
            "rank": 5,
            "score": 0.015873015873015872,
            "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 50"
          }
        ]
      }
    }
  ]
}
```

## Archivo: `data/annotations/qrels.jsonl` (completo, 35 filas)

```jsonl
{"qid": "q01", "type": "everyday", "has_answer": true, "question": "Compré un televisor y quiero saber si la ley me considera consumidor", "relevant_ids": ["ley_24240_art_1"], "rationale": "El art. 1 define quién es consumidor/usuario y la equiparación; responde la pregunta ciudadana sobre si la ley lo alcanza."}
{"qid": "q02", "type": "everyday", "has_answer": true, "question": "El local me tiene que explicar bien qué estoy comprando?", "relevant_ids": ["ley_24240_art_4"], "rationale": "El art. 4 impone el deber de información cierta, clara y detallada al consumidor."}
{"qid": "q03", "type": "everyday", "has_answer": true, "question": "Me trataron mal en la atención al cliente, ¿la ley dice algo?", "relevant_ids": ["ley_24240_art_8_bis"], "rationale": "El art. 8 bis regula trato digno y prácticas abusivas por parte de proveedores."}
{"qid": "q04", "type": "everyday", "has_answer": true, "question": "Me llegó un producto roto y me hizo un daño, ¿quién me responde?", "relevant_ids": ["ley_24240_art_40"], "rationale": "El art. 40 establece responsabilidad solidaria de productor, fabricante, importador, distribuidor, proveedor y vendedor por vicio o riesgo."}
{"qid": "q05", "type": "everyday", "has_answer": true, "question": "Compré algo por internet y me arrepentí, ¿puedo devolverlo?", "relevant_ids": ["ley_24240_art_34"], "rationale": "El art. 34 regula la revocación de aceptación en ventas a distancia/domiciliarias (arts. 32 y 33)."}
{"qid": "q06", "type": "everyday", "has_answer": true, "question": "El ticket de compra qué datos tiene que tener?", "relevant_ids": ["ley_24240_art_10"], "rationale": "El art. 10 detalla el contenido obligatorio del documento de venta."}
{"qid": "q07", "type": "everyday", "has_answer": true, "question": "¿La ley protege mi salud si el producto es peligroso?", "relevant_ids": ["ley_24240_art_5"], "rationale": "El art. 5 exige que bienes y servicios no presenten peligro para la salud o integridad física."}
{"qid": "q08", "type": "everyday", "has_answer": true, "question": "Si hay duda en el contrato, ¿a favor de quién se interpreta?", "relevant_ids": ["ley_24240_art_3", "ley_24240_art_37"], "rationale": "El art. 3 fija la preeminencia/integración a favor del consumidor; el art. 37 detalla interpretación y cláusulas nulas en contratos."}
{"qid": "q09", "type": "article_number", "has_answer": true, "question": "artículo 1 ley 24240", "relevant_ids": ["ley_24240_art_1"], "rationale": "Búsqueda directa por número: el único hit esperado es el art. 1 de la Ley 24.240."}
{"qid": "q10", "type": "article_number", "has_answer": true, "question": "Qué dice el artículo 40 de la ley de defensa del consumidor", "relevant_ids": ["ley_24240_art_40"], "rationale": "Consulta por número de artículo apuntando a responsabilidad por daños (no al 40 bis)."}
{"qid": "q11", "type": "article_number", "has_answer": true, "question": "art. 8 bis trato digno", "relevant_ids": ["ley_24240_art_8_bis"], "rationale": "Búsqueda por número con sufijo bis; debe recuperar el art. 8 bis, no el art. 8."}
{"qid": "q12", "type": "article_number", "has_answer": true, "question": "artículo 4 del decreto 1798/94", "relevant_ids": ["decreto_1798_94_art_4"], "rationale": "Búsqueda por número en el decreto reglamentario (comunicación de peligrosidad)."}
{"qid": "q13", "type": "article_number", "has_answer": true, "question": "art 52 bis daño punitivo", "relevant_ids": ["ley_24240_art_52_bis"], "rationale": "Consulta explícita al art. 52 bis sobre multa civil / daño punitivo."}
{"qid": "q14", "type": "multi_relevant", "has_answer": true, "question": "¿Qué dice la norma sobre la garantía de un producto y el certificado?", "relevant_ids": ["ley_24240_art_14", "ley_24240_art_15", "ley_24240_art_16"], "rationale": "Garantía legal se desarrolla en varios artículos: certificado (14), constancia de reparación (15) y prolongación del plazo (16). El art. 11 del HTML InfoLEG llega incompleto; se anotan los artículos con texto usable."}
{"qid": "q15", "type": "multi_relevant", "has_answer": true, "question": "Compré fuera del local y por correo, ¿puedo arrepentirme?", "relevant_ids": ["ley_24240_art_32", "ley_24240_art_33", "ley_24240_art_34"], "rationale": "Venta domiciliaria (32), por correspondencia/medios similares (33) y revocación (34) son el bloque conjunto del derecho de arrepentimiento."}
{"qid": "q16", "type": "multi_relevant", "has_answer": true, "question": "¿Quién es consumidor según la ley y según el decreto reglamentario?", "relevant_ids": ["ley_24240_art_1", "decreto_1798_94_art_1"], "rationale": "Definición legal en art. 1 de la 24.240 y precisiones reglamentarias en art. 1 del Decreto 1798/94 (p. ej. muestras gratis)."}
{"qid": "q17", "type": "multi_relevant", "has_answer": true, "question": "Información al consumidor: ¿qué obliga la ley y qué agrega el decreto?", "relevant_ids": ["ley_24240_art_4", "decreto_1798_94_art_4"], "rationale": "Deber de información en art. 4 de la ley; el decreto art. 4 añade el deber de comunicar peligrosidad sobreviniente."}
{"qid": "q18", "type": "multi_relevant", "has_answer": true, "question": "Daño al consumidor: responsabilidad y daño directo", "relevant_ids": ["ley_24240_art_40", "ley_24240_art_40_bis"], "rationale": "Art. 40 (responsabilidad solidaria) y art. 40 bis (daño directo) cubren el bloque de daños; ambos son relevantes y distintos."}
{"qid": "q19", "type": "definitional", "has_answer": true, "question": "¿Quién se considera consumidor según la ley?", "relevant_ids": ["ley_24240_art_1"], "rationale": "Definición normativa de consumidor/usuario en art. 1."}
{"qid": "q20", "type": "definitional", "has_answer": true, "question": "¿Qué es un proveedor?", "relevant_ids": ["ley_24240_art_2"], "rationale": "El art. 2 define proveedor y el alcance profesional de la actividad."}
{"qid": "q21", "type": "definitional", "has_answer": true, "question": "¿Qué es una relación de consumo?", "relevant_ids": ["ley_24240_art_3"], "rationale": "El art. 3 define relación de consumo e integración normativa."}
{"qid": "q22", "type": "definitional", "has_answer": true, "question": "¿Los profesionales liberales están alcanzados por la ley?", "relevant_ids": ["ley_24240_art_2"], "rationale": "El art. 2 trata el alcance subjetivo del proveedor, incluyendo menciones a profesionales liberales según el texto vigente."}
{"qid": "q23", "type": "definitional", "has_answer": true, "question": "¿Qué es el trato digno al consumidor?", "relevant_ids": ["ley_24240_art_8_bis"], "rationale": "Trato digno y prácticas abusivas están en el art. 8 bis (unidad artículo, no glosario)."}
{"qid": "q24", "type": "definitional", "has_answer": true, "question": "¿Qué dice la reglamentación sobre quiénes son consumidores?", "relevant_ids": ["decreto_1798_94_art_1"], "rationale": "El art. 1 del decreto reglamenta/amplía supuestos de consumidores o usuarios."}
{"qid": "q25", "type": "everyday", "has_answer": true, "question": "Me quieren meter cláusulas abusivas en el contrato de adhesión", "relevant_ids": ["ley_24240_art_37", "ley_24240_art_38"], "rationale": "Art. 37 (cláusulas no convenidas / interpretación) y art. 38 (contratos de adhesión y control por autoridad)."}
{"qid": "q26", "type": "everyday", "has_answer": true, "question": "¿Puedo denunciar ante la autoridad de aplicación?", "relevant_ids": ["ley_24240_art_45"], "rationale": "El art. 45 regula actuaciones administrativas ante presuntas infracciones."}
{"qid": "q27", "type": "everyday", "has_answer": true, "question": "¿Existe una multa extra a favor del consumidor por incumplimiento grave?", "relevant_ids": ["ley_24240_art_52_bis"], "rationale": "El art. 52 bis contempla el daño punitivo / multa civil a favor del consumidor."}
{"qid": "q28", "type": "everyday", "has_answer": true, "question": "Me dieron garantía escrita, ¿qué tiene que decir el certificado?", "relevant_ids": ["ley_24240_art_14"], "rationale": "El art. 14 exige certificado de garantía por escrito con contenido específico."}
{"qid": "q29", "type": "article_number", "has_answer": true, "question": "artículo 34 ley defensa del consumidor", "relevant_ids": ["ley_24240_art_34"], "rationale": "Búsqueda por número del artículo de revocación de aceptación."}
{"qid": "q30", "type": "multi_relevant", "has_answer": true, "question": "Oferta y publicidad engañosa hacia consumidores", "relevant_ids": ["ley_24240_art_7", "ley_24240_art_8"], "rationale": "El art. 7 regula la oferta y el art. 8 efectos de la publicidad; ambos relevan para publicidad/oferta al consumidor."}
{"qid": "u01", "type": "unanswered", "has_answer": false, "question": "¿Cuál es la alícuota del IVA para electrodomésticos en 2026?", "relevant_ids": [], "rationale": "Fuera del corpus: tributario/IVA no está en Ley 24.240 ni Decreto 1798/94."}
{"qid": "u02", "type": "unanswered", "has_answer": false, "question": "¿Cómo divorciarme de mutuo acuerdo en CABA?", "relevant_ids": [], "rationale": "Fuera del corpus: derecho de familia, no defensa del consumidor."}
{"qid": "u03", "type": "unanswered", "has_answer": false, "question": "¿Qué dice el Código Civil y Comercial sobre la compraventa internacional?", "relevant_ids": [], "rationale": "Fuera del corpus acotado: no indexamos el CCyC ni compraventa internacional."}
{"qid": "u04", "type": "unanswered", "has_answer": false, "question": "¿Cuál es el horario de atención de Defensa del Consumidor en mi municipio?", "relevant_ids": [], "rationale": "Dato operativo local no contenido en los textos legales del corpus."}
{"qid": "u05", "type": "unanswered", "has_answer": false, "question": "¿Puedo reclamar millas de Aerolíneas Argentinas vencidas por la pandemia?", "relevant_ids": [], "rationale": "Caso fáctico/sectorial específico ausente del corpus normativo acotado."}
```

## Extracto útil: `unanswered_analysis` (mismo JSON)

```json
[
  {
    "qid": "u01",
    "question": "¿Cuál es la alícuota del IVA para electrodomésticos en 2026?",
    "rationale": "Fuera del corpus: tributario/IVA no está en Ley 24.240 ni Decreto 1798/94.",
    "methods": {
      "bm25": [
        {
          "chunk_id": "decreto_1798_94_art_47",
          "rank": 1,
          "score": 7.990543904105207,
          "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 47"
        },
        {
          "chunk_id": "decreto_1798_94_art_66",
          "rank": 2,
          "score": 0.0,
          "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 66"
        },
        {
          "chunk_id": "decreto_1798_94_art_64",
          "rank": 3,
          "score": 0.0,
          "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 64"
        },
        {
          "chunk_id": "decreto_1798_94_art_65",
          "rank": 4,
          "score": 0.0,
          "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 65"
        },
        {
          "chunk_id": "decreto_1798_94_art_62",
          "rank": 5,
          "score": 0.0,
          "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 62"
        }
      ],
      "dense:tfidf-fallback": [
        {
          "chunk_id": "decreto_1798_94_art_47",
          "rank": 1,
          "score": 0.22129966374548685,
          "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 47"
        },
        {
          "chunk_id": "ley_24240_art_32",
          "rank": 2,
          "score": 0.12065991606477884,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 32"
        },
        {
          "chunk_id": "ley_24240_art_30",
          "rank": 3,
          "score": 0.11894438776208768,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 30"
        },
        {
          "chunk_id": "ley_24240_art_36",
          "rank": 4,
          "score": 0.1146959858965613,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 36"
        },
        {
          "chunk_id": "ley_24240_art_2",
          "rank": 5,
          "score": 0.09605265198887777,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 2"
        }
      ],
      "rrf": [
        {
          "chunk_id": "decreto_1798_94_art_47",
          "rank": 1,
          "score": 0.03278688524590164,
          "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 47"
        },
        {
          "chunk_id": "decreto_1798_94_art_66",
          "rank": 2,
          "score": 0.016129032258064516,
          "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 66"
        },
        {
          "chunk_id": "ley_24240_art_32",
          "rank": 3,
          "score": 0.016129032258064516,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 32"
        },
        {
          "chunk_id": "decreto_1798_94_art_64",
          "rank": 4,
          "score": 0.015873015873015872,
          "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 64"
        },
        {
          "chunk_id": "ley_24240_art_30",
          "rank": 5,
          "score": 0.015873015873015872,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 30"
        }
      ]
    }
  },
  {
    "qid": "u02",
    "question": "¿Cómo divorciarme de mutuo acuerdo en CABA?",
    "rationale": "Fuera del corpus: derecho de familia, no defensa del consumidor.",
    "methods": {
      "bm25": [
        {
          "chunk_id": "decreto_1798_94_art_49",
          "rank": 1,
          "score": 4.362388584457155,
          "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 49"
        },
        {
          "chunk_id": "ley_24240_art_54_bis",
          "rank": 2,
          "score": 3.175345988849617,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 54 bis"
        },
        {
          "chunk_id": "ley_24240_art_54",
          "rank": 3,
          "score": 2.4058456737296727,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 54"
        },
        {
          "chunk_id": "decreto_1798_94_art_45",
          "rank": 4,
          "score": 2.306381173197183,
          "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 45"
        },
        {
          "chunk_id": "ley_24240_art_58",
          "rank": 5,
          "score": 2.2889811091609547,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 58"
        }
      ],
      "dense:tfidf-fallback": [
        {
          "chunk_id": "ley_24240_art_43",
          "rank": 1,
          "score": 0.16996289200262082,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 43"
        },
        {
          "chunk_id": "decreto_1798_94_art_49",
          "rank": 2,
          "score": 0.16879698048269706,
          "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 49"
        },
        {
          "chunk_id": "ley_24240_art_54_bis",
          "rank": 3,
          "score": 0.16786679886444345,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 54 bis"
        },
        {
          "chunk_id": "ley_24240_art_54",
          "rank": 4,
          "score": 0.1534783388361144,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 54"
        },
        {
          "chunk_id": "ley_24240_art_45",
          "rank": 5,
          "score": 0.1431180549955231,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 45"
        }
      ],
      "rrf": [
        {
          "chunk_id": "decreto_1798_94_art_49",
          "rank": 1,
          "score": 0.03252247488101534,
          "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 49"
        },
        {
          "chunk_id": "ley_24240_art_54_bis",
          "rank": 2,
          "score": 0.03200204813108039,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 54 bis"
        },
        {
          "chunk_id": "ley_24240_art_43",
          "rank": 3,
          "score": 0.031544957774465976,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 43"
        },
        {
          "chunk_id": "ley_24240_art_54",
          "rank": 4,
          "score": 0.03149801587301587,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 54"
        },
        {
          "chunk_id": "decreto_1798_94_art_45",
          "rank": 5,
          "score": 0.030776515151515152,
          "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 45"
        }
      ]
    }
  },
  {
    "qid": "u03",
    "question": "¿Qué dice el Código Civil y Comercial sobre la compraventa internacional?",
    "rationale": "Fuera del corpus acotado: no indexamos el CCyC ni compraventa internacional.",
    "methods": {
      "bm25": [
        {
          "chunk_id": "ley_24240_art_2176",
          "rank": 1,
          "score": 10.36392825179464,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 2176"
        },
        {
          "chunk_id": "ley_24240_art_2170",
          "rank": 2,
          "score": 9.1180795101906,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 2170"
        },
        {
          "chunk_id": "ley_24240_art_2325",
          "rank": 3,
          "score": 4.5436832446913815,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 2325"
        },
        {
          "chunk_id": "ley_24240_art_52_bis",
          "rank": 4,
          "score": 3.9863202217873446,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 52 bis"
        },
        {
          "chunk_id": "ley_24240_art_32",
          "rank": 5,
          "score": 3.518911773808938,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 32"
        }
      ],
      "dense:tfidf-fallback": [
        {
          "chunk_id": "ley_24240_art_2176",
          "rank": 1,
          "score": 0.2766521300559418,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 2176"
        },
        {
          "chunk_id": "ley_24240_art_2170",
          "rank": 2,
          "score": 0.16120565118118058,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 2170"
        },
        {
          "chunk_id": "ley_24240_art_32",
          "rank": 3,
          "score": 0.07252116381456772,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 32"
        },
        {
          "chunk_id": "ley_24240_art_2325",
          "rank": 4,
          "score": 0.07141402918752406,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 2325"
        },
        {
          "chunk_id": "ley_24240_art_3",
          "rank": 5,
          "score": 0.06730663276527044,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 3"
        }
      ],
      "rrf": [
        {
          "chunk_id": "ley_24240_art_2176",
          "rank": 1,
          "score": 0.03278688524590164,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 2176"
        },
        {
          "chunk_id": "ley_24240_art_2170",
          "rank": 2,
          "score": 0.03225806451612903,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 2170"
        },
        {
          "chunk_id": "ley_24240_art_2325",
          "rank": 3,
          "score": 0.03149801587301587,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 2325"
        },
        {
          "chunk_id": "ley_24240_art_32",
          "rank": 4,
          "score": 0.03125763125763126,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 32"
        },
        {
          "chunk_id": "ley_24240_art_52_bis",
          "rank": 5,
          "score": 0.03055037313432836,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 52 bis"
        }
      ]
    }
  },
  {
    "qid": "u04",
    "question": "¿Cuál es el horario de atención de Defensa del Consumidor en mi municipio?",
    "rationale": "Dato operativo local no contenido en los textos legales del corpus.",
    "methods": {
      "bm25": [
        {
          "chunk_id": "ley_24240_art_27",
          "rank": 1,
          "score": 4.72775083301594,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 27"
        },
        {
          "chunk_id": "ley_24240_art_25",
          "rank": 2,
          "score": 3.871298767370158,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 25"
        },
        {
          "chunk_id": "decreto_1798_94_art_52",
          "rank": 3,
          "score": 3.443419113727812,
          "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 52"
        },
        {
          "chunk_id": "ley_24240_art_4",
          "rank": 4,
          "score": 3.2029098075065137,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 4"
        },
        {
          "chunk_id": "ley_24240_art_1",
          "rank": 5,
          "score": 3.1227075196991043,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 1"
        }
      ],
      "dense:tfidf-fallback": [
        {
          "chunk_id": "ley_24240_art_4",
          "rank": 1,
          "score": 0.16497996947621055,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 4"
        },
        {
          "chunk_id": "ley_24240_art_3",
          "rank": 2,
          "score": 0.14634568354720728,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 3"
        },
        {
          "chunk_id": "decreto_1798_94_art_45",
          "rank": 3,
          "score": 0.13312724684895696,
          "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 45"
        },
        {
          "chunk_id": "ley_24240_art_36",
          "rank": 4,
          "score": 0.1319185128991464,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 36"
        },
        {
          "chunk_id": "ley_24240_art_25",
          "rank": 5,
          "score": 0.13114795614093513,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 25"
        }
      ],
      "rrf": [
        {
          "chunk_id": "ley_24240_art_4",
          "rank": 1,
          "score": 0.032018442622950824,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 4"
        },
        {
          "chunk_id": "ley_24240_art_25",
          "rank": 2,
          "score": 0.0315136476426799,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 25"
        },
        {
          "chunk_id": "ley_24240_art_3",
          "rank": 3,
          "score": 0.03128054740957967,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 3"
        },
        {
          "chunk_id": "decreto_1798_94_art_45",
          "rank": 4,
          "score": 0.030158730158730156,
          "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 45"
        },
        {
          "chunk_id": "ley_24240_art_37",
          "rank": 5,
          "score": 0.03007688828584351,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 37"
        }
      ]
    }
  },
  {
    "qid": "u05",
    "question": "¿Puedo reclamar millas de Aerolíneas Argentinas vencidas por la pandemia?",
    "rationale": "Caso fáctico/sectorial específico ausente del corpus normativo acotado.",
    "methods": {
      "bm25": [
        {
          "chunk_id": "decreto_1798_94_art_52",
          "rank": 1,
          "score": 4.793299535964397,
          "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 52"
        },
        {
          "chunk_id": "ley_24240_art_25",
          "rank": 2,
          "score": 2.1264995133079565,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 25"
        },
        {
          "chunk_id": "ley_24240_art_31",
          "rank": 3,
          "score": 1.2127834474528296,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 31"
        },
        {
          "chunk_id": "decreto_1798_94_art_66",
          "rank": 4,
          "score": 0.0,
          "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 66"
        },
        {
          "chunk_id": "decreto_1798_94_art_62",
          "rank": 5,
          "score": 0.0,
          "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 62"
        }
      ],
      "dense:tfidf-fallback": [
        {
          "chunk_id": "ley_24240_art_47",
          "rank": 1,
          "score": 0.1724350040541788,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 47"
        },
        {
          "chunk_id": "ley_24240_art_25",
          "rank": 2,
          "score": 0.1648333486611543,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 25"
        },
        {
          "chunk_id": "ley_24240_art_50",
          "rank": 3,
          "score": 0.1501260366612601,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 50"
        },
        {
          "chunk_id": "decreto_1798_94_art_10",
          "rank": 4,
          "score": 0.13159999240006878,
          "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 10"
        },
        {
          "chunk_id": "decreto_1798_94_art_17",
          "rank": 5,
          "score": 0.13141039152366654,
          "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 17"
        }
      ],
      "rrf": [
        {
          "chunk_id": "ley_24240_art_25",
          "rank": 1,
          "score": 0.03225806451612903,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 25"
        },
        {
          "chunk_id": "decreto_1798_94_art_52",
          "rank": 2,
          "score": 0.03131881575727918,
          "header": "Decreto 1798/94 — Reglamentación Ley 24.240 · Art. 52"
        },
        {
          "chunk_id": "ley_24240_art_31",
          "rank": 3,
          "score": 0.030158730158730156,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 31"
        },
        {
          "chunk_id": "ley_24240_art_47",
          "rank": 4,
          "score": 0.01639344262295082,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 47"
        },
        {
          "chunk_id": "ley_24240_art_50",
          "rank": 5,
          "score": 0.015873015873015872,
          "header": "Ley 24.240 — Defensa del Consumidor (texto actualizado) · Art. 50"
        }
      ]
    }
  }
]
```

## Extracto útil: `config` + `metrics` + `metrics_by_query_type`

```json
{
  "config": {
    "index": "articles_only",
    "n_chunks": 144,
    "glossary_role": "query_reformulation_separate_variant",
    "metrics": [
      "Recall@k",
      "MRR@10"
    ],
    "k_values": [
      1,
      3,
      5,
      10
    ],
    "n_answered": 30,
    "n_unanswered": 5
  },
  "metrics": [
    {
      "method": "bm25",
      "n_queries": 30,
      "index": "articles_only",
      "mrr_cutoff": 10,
      "recall@1": 0.3944444444444445,
      "recall@3": 0.611111111111111,
      "recall@5": 0.65,
      "recall@10": 0.7666666666666667,
      "mrr@10": 0.5956481481481481
    },
    {
      "method": "dense:tfidf-fallback",
      "n_queries": 30,
      "index": "articles_only",
      "mrr_cutoff": 10,
      "recall@1": 0.31666666666666665,
      "recall@3": 0.45555555555555555,
      "recall@5": 0.5055555555555555,
      "recall@10": 0.6055555555555556,
      "mrr@10": 0.4709656084656084
    },
    {
      "method": "rrf",
      "n_queries": 30,
      "index": "articles_only",
      "mrr_cutoff": 10,
      "recall@1": 0.3777777777777778,
      "recall@3": 0.4722222222222222,
      "recall@5": 0.5222222222222223,
      "recall@10": 0.7222222222222222,
      "mrr@10": 0.5454497354497355
    },
    {
      "method": "bm25+glossary_reformulation",
      "n_queries": 30,
      "index": "articles_only",
      "mrr_cutoff": 10,
      "recall@1": 0.3611111111111111,
      "recall@3": 0.5611111111111111,
      "recall@5": 0.6166666666666667,
      "recall@10": 0.7,
      "mrr@10": 0.5503703703703704
    }
  ],
  "metrics_by_query_type": {
    "article_number": [
      {
        "method": "bm25",
        "n_queries": 6,
        "index": "articles_only",
        "mrr_cutoff": 10,
        "recall@1": 0.3333333333333333,
        "recall@3": 0.6666666666666666,
        "recall@5": 0.6666666666666666,
        "recall@10": 0.8333333333333334,
        "mrr@10": 0.49074074074074076
      },
      {
        "method": "dense:tfidf-fallback",
        "n_queries": 6,
        "index": "articles_only",
        "mrr_cutoff": 10,
        "recall@1": 0.3333333333333333,
        "recall@3": 0.3333333333333333,
        "recall@5": 0.3333333333333333,
        "recall@10": 0.5,
        "mrr@10": 0.35185185185185186
      },
      {
        "method": "rrf",
        "n_queries": 6,
        "index": "articles_only",
        "mrr_cutoff": 10,
        "recall@1": 0.3333333333333333,
        "recall@3": 0.3333333333333333,
        "recall@5": 0.3333333333333333,
        "recall@10": 0.8333333333333334,
        "mrr@10": 0.40343915343915343
      }
    ],
    "definitional": [
      {
        "method": "bm25",
        "n_queries": 6,
        "index": "articles_only",
        "mrr_cutoff": 10,
        "recall@1": 0.6666666666666666,
        "recall@3": 0.6666666666666666,
        "recall@5": 0.6666666666666666,
        "recall@10": 0.8333333333333334,
        "mrr@10": 0.6875
      },
      {
        "method": "dense:tfidf-fallback",
        "n_queries": 6,
        "index": "articles_only",
        "mrr_cutoff": 10,
        "recall@1": 0.6666666666666666,
        "recall@3": 0.6666666666666666,
        "recall@5": 0.6666666666666666,
        "recall@10": 0.8333333333333334,
        "mrr@10": 0.6944444444444445
      },
      {
        "method": "rrf",
        "n_queries": 6,
        "index": "articles_only",
        "mrr_cutoff": 10,
        "recall@1": 0.6666666666666666,
        "recall@3": 0.6666666666666666,
        "recall@5": 0.6666666666666666,
        "recall@10": 0.8333333333333334,
        "mrr@10": 0.6944444444444445
      }
    ],
    "everyday": [
      {
        "method": "bm25",
        "n_queries": 12,
        "index": "articles_only",
        "mrr_cutoff": 10,
        "recall@1": 0.3333333333333333,
        "recall@3": 0.625,
        "recall@5": 0.6666666666666666,
        "recall@10": 0.75,
        "mrr@10": 0.5416666666666666
      },
      {
        "method": "dense:tfidf-fallback",
        "n_queries": 12,
        "index": "articles_only",
        "mrr_cutoff": 10,
        "recall@1": 0.20833333333333334,
        "recall@3": 0.4583333333333333,
        "recall@5": 0.5416666666666666,
        "recall@10": 0.5416666666666666,
        "mrr@10": 0.3819444444444444
      },
      {
        "method": "rrf",
        "n_queries": 12,
        "index": "articles_only",
        "mrr_cutoff": 10,
        "recall@1": 0.3333333333333333,
        "recall@3": 0.4583333333333333,
        "recall@5": 0.5416666666666666,
        "recall@10": 0.6666666666666666,
        "mrr@10": 0.48333333333333334
      }
    ],
    "multi_relevant": [
      {
        "method": "bm25",
        "n_queries": 6,
        "index": "articles_only",
        "mrr_cutoff": 10,
        "recall@1": 0.3055555555555555,
        "recall@3": 0.47222222222222227,
        "recall@5": 0.5833333333333334,
        "recall@10": 0.6666666666666666,
        "mrr@10": 0.7166666666666667
      },
      {
        "method": "dense:tfidf-fallback",
        "n_queries": 6,
        "index": "articles_only",
        "mrr_cutoff": 10,
        "recall@1": 0.16666666666666666,
        "recall@3": 0.3611111111111111,
        "recall@5": 0.4444444444444444,
        "recall@10": 0.611111111111111,
        "mrr@10": 0.5446428571428571
      },
      {
        "method": "rrf",
        "n_queries": 6,
        "index": "articles_only",
        "mrr_cutoff": 10,
        "recall@1": 0.2222222222222222,
        "recall@3": 0.4444444444444444,
        "recall@5": 0.5277777777777778,
        "recall@10": 0.611111111111111,
        "mrr@10": 0.6626984126984127
      }
    ]
  }
}
```

