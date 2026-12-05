# Informe de evidencia (verificación contra el repositorio)

Fecha: 2026-11-29  
Repo: `Semestre2/Lenguaje/TP_NLP_RAG_Legal`  
Nota: no se encontró `paper_mejorado.md` en el workspace. Se verificó `docs/PAPER.md` y el código; el paper corregido quedó en `docs/PAPER.md`.

## 1. Alcance verificado

- Línea 7, modalidad A. Pregunta: BM25 vs recuperación densa sobre Ley 24.240 + Decreto 1798/94.
- Unidad de evaluación: artículo. Índice principal: 144 artículos (78 ley + 66 decreto). Glosario: 10 entradas, no entra al índice de métricas.
- Producto: Streamlit (`streamlit_app.py` en raíz y `app/streamlit_app.py`). Demo en nube verificada: https://universidad-palermo-gwgyegr4raccynjdazfqv3.streamlit.app/
- Generación: no implementada. DeepEval: no aparece en código ni `requirements.txt`.

## 2. Implementación verificada

- Ingesta: HTML InfoLEG → artículos (`src/ingest.py`).
- BM25: `rank_bm25.BM25Okapi` con defaults **k1=1.5, b=0.75, epsilon=0.25**. Tokenización: minúsculas, NFD sin acentos, tokens `[a-z0-9]+`, stopwords ES, longitud > 1.
- Dense: intenta `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`; si falla, **TF-IDF** `TfidfVectorizer(ngram_range=(1,2), min_df=1)` + cosine (vectores L2). Meta actual: `dense_backend: tfidf-fallback`. Causa observada: HuggingFace **403** al resolver el commit del modelo (el paquete sí está instalado en el venv local).
- RRF: `rrf_k=60`; fusiona top-20 de BM25 y dense.
- Glosario: si el término (o todos los tokens >3 caracteres del término) aparece en la query normalizada, concatena la primera línea del cuerpo (máx. 180 caracteres).

## 3. Protocolo de evaluación verificado

- `data/annotations/qrels.jsonl`: 35 filas. 30 respondibles + 5 unanswered. Todas tienen `rationale` y `type`.
- Tipos respondibles: everyday 12, article_number 6, multi_relevant 6, definitional 6.
- Gold IDs existen en el índice; ninguno es `glosario_*`; art. 11 no se usa como gold.
- **Recall@k** en `eval_retrieval.py`: `|top-k ∩ relevantes| / |relevantes|` (proporción de relevantes recuperados, no acierto binario).
- **MRR@10**: 1/rank del primer relevante, corte 10. Promedio sobre las 30 respondibles.

## 4. Resultados verificados

Tabla global coincide con `results/retrieval_metrics.json` (redondeo a 2 decimales). Tests: **7 OK**. Eval no se reescribió en esta pasada; los JSON ya coinciden con una corrida previa (backend `tfidf-fallback`).

Consultas sin respuesta: hay resultados guardados en `unanswered_analysis` (top-5 por método). El sistema siempre devuelve ranking; no hay abstención.

## 5. Limitaciones verificadas

- Art. 11 existe pero el cuerpo es residual (130 caracteres: “párrafos observados…”).
- IDs espurios **dentro de los 144**: `ley_24240_art_2170`, `ley_24240_art_2176`, `ley_24240_art_2325`.
- Dense nunca quedó registrado como `sentence-transformers` en `index_meta.json`.
- Fallos BM25 reales (gold fuera del top-10): q02 (art. 4 información), q05 (art. 34 arrepentimiento), q06 (art. 10 ticket), q12 (art. 4 decreto), q24 (art. 1 decreto).

## 6. Huecos abiertos

- `paper_mejorado.md` no está en el disco (el contraste se hizo contra `docs/PAPER.md` + el prompt de Claude).
- No hay embeddings densos medidos en el resultado principal.
- DeepEval no implementado.
- Legajo del estudiante no está en `PROPUESTA.md`.
- Autoría de IA: no hay proveedores/modelos registrados en el repo; solo commits de asistencia de coding.

## Diferencias frente al borrador (`docs/PAPER.md` previo)

El archivo `paper_mejorado.md` **no estaba en el repositorio**. Cambios respecto del paper local anterior:

- Tabla 1: cifras ya coincidían con el JSON (redondeo a 2 decimales); se explicitó la fuente.
- Se agregó **Tabla 2** por tipo (N=12/6/6/6) desde `metrics_by_query_type`.
- Recall@k: se aclaró que es **proporción de relevantes**, no hit binario (`eval_retrieval.py`).
- Parámetros: k1=1,5, b=0,75, TF-IDF n-gramas 1–2, RRF k=60, top-20, mecanismo exacto del glosario.
- Fallback: causa concreta **HTTP 403** de HuggingFace; no hay corrida con embeddings reales.
- Corpus: 78 + 66 = 144; ids espurios **dentro** de los 144; art. 11 residual y ausente del gold.
- Qrels: 12/6/6/6 + 5 unanswered; todas con rationale.
- Unanswered: resumen de lo guardado en JSON (siempre hay top-5).
- Errores: q02, q05, q06 con gold y causa probable.
- Producto: descripción según código + demo Cloud con `tfidf-fallback`.
- DeepEval: solo futuro; no se afirma uso.
- Referencias: se añadieron BM25 Okapi y RRF; no se inventaron papers no usados.

## Gaps to fix before submission

- Pegar `paper_mejorado.md` en el repo si querés un diff línea a línea contra el texto de Claude.
- Opcional: re-ejecutar `python src/eval_retrieval.py` y commitear si querés timestamp fresco (los números actuales ya coinciden).
- Legajo en la portada si la cátedra lo pide.
- PDF de entrega (el entregable editable sigue en Markdown).
- DeepEval y dense real: fuera de este paper, salvo que se implementen.
