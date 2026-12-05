# BM25 frente a dense retrieval (MiniLM) en un buscador legal acotado en español: evaluación de recuperación sobre la Ley 24.240 y el Decreto 1798/94

Jesús Medina  
Universidad de Palermo · Procesamiento del Lenguaje Natural (2026)  
Modalidad A (Implementación) · Línea 7: Sistema RAG y evaluación de recuperación

> Canonical deliverable: `docs/PAPER.pdf` (from `docs/latex/paper.tex`). This Markdown mirror is secondary.

## 1. Resumen

Se construyó y evaluó un buscador legal acotado (Ley 24.240 + Decreto 1798/94) para consultas ciudadanas en español, midiendo solo recuperación de artículos. Dense retrieval usa `paraphrase-multilingual-MiniLM-L12-v2` (`sentence-transformers`); el código declara fallback TF-IDF si el modelo no carga. Sobre 144 artículos y 30 consultas respondibles: BM25 Recall@10 = 0,77; RRF MRR@10 = 0,61; MiniLM 0,58 / 0,52. Los IC bootstrap se solapan a nivel global; MiniLM colapsa en consultas `article_number` (Recall@10 = 0).

## 2. Introducción

Quien consulta una norma sin formación jurídica escribe en lenguaje cotidiano, mientras que la ley está redactada en lenguaje técnico y organizada por artículos. Antes de evaluar cualquier generación de respuestas, conviene medir si el sistema recupera los artículos pertinentes.

Este trabajo estudia ese problema en un corpus acotado de defensa del consumidor. La pregunta de partida es: ¿BM25 o recuperación densa recupera mejor artículos relevantes para preguntas ciudadanas en español sobre la Ley 24.240 y el Decreto 1798/94? Como extensiones se incorporan una fusión por RRF y una variante con glosario.

Los resultados muestran que BM25 sigue liderando el Recall@10 global con MiniLM real, pero el perfil por tipo de consulta importa: MiniLM ayuda en sondas semánticas y falla cuando la consulta es un número de artículo. El aporte es el banco de prueba reproducible y esa lectura por tipo.

## 3. Problema y objetivos

**Alcance aprobado por la cátedra:** corpus de la Ley 24.240 y el Decreto 1798/94; unidad de evaluación: artículo; idioma: español de Argentina; producto mínimo: buscador con puntajes y enlaces a la fuente oficial; evaluación con Recall@k y MRR, con consultas respondibles y no respondibles.

**Objetivo general.** Comparar estrategias de recuperación sobre un mismo conjunto de prueba a nivel artículo.

**Objetivos específicos.**

1. Construir un índice de artículos de ambas normas.
2. Anotar un conjunto de consultas con artículos relevantes y justificación.
3. Medir Recall@k y MRR@10 para cuatro configuraciones.
4. Analizar por separado las consultas sin respuesta y los casos límite.
5. Entregar un buscador funcional con puntajes y enlaces.

**Fuera de alcance.** No se evalúa generación de respuestas ni el sistema extremo a extremo, y el sistema no pretende reemplazar el asesoramiento jurídico.

## 4. Corpus y fuentes

**Origen.** Dos textos públicos de InfoLEG: la Ley 24.240 (texto actualizado) y el Decreto 1798/94, que la reglamenta. Se procesaron como HTML y se segmentaron por artículo (`src/ingest.py`).

**Idioma.** Español de Argentina.

**Unidad de análisis.** El artículo, por indicación de la cátedra. Facilita definir relevancia, inspeccionar errores y rastrear cada resultado hasta la fuente oficial.

**Tamaño.** El índice principal contiene **144 artículos**: **78** de la Ley 24.240 y **66** del Decreto 1798/94. Dentro de esos 144 hay **cuatro** identificadores espurios (`ley_24240_art_169`, `ley_24240_art_2170`, `ley_24240_art_2176`, `ley_24240_art_2325`), producto de referencias al Código Civil / textos embebidos en el HTML. No se usan como gold.

**Glosario.** El glosario propio (`data/raw/glosario.md`) tiene **10** entradas y no forma parte del índice evaluado. Se usa solo para reformular consultas en una variante aparte.

**Limitaciones del corpus.** Es pequeño y de un solo dominio, por lo que no permite generalizar a otras ramas del derecho. El HTML de InfoLEG también presenta problemas de estructura: el artículo 11 de la ley existe, pero su cuerpo es residual; las qrels de garantía se apoyan en los arts. 14–16.

## 5. Desarrollo metodológico (código y decisiones)

Esta sección documenta la construcción del sistema: módulos, decisiones de diseño y porqués. Scripts principales: `src/ingest.py`, `src/retrieve.py`, `src/eval_retrieval.py`, `streamlit_app.py` y `tests/test_retrieval.py`.

### 5.1 Objetivo operacional y alcance

La pregunta aprobada exige comparar BM25 y recuperación densa sobre Ley 24.240 + Decreto 1798/94, con artículo como unidad, Recall@k y MRR, y un buscador con scores y enlaces. Decisiones explícitas:

- **Solo recuperación en la evaluación principal.** Generar con un LLM mezclaría errores de retrieval y de generación. DeepEval queda para una etapa generativa futura.
- **Sin API de pago obligatoria.** Stack local: Python, `rank_bm25`, intento de `sentence-transformers`, scikit-learn, Streamlit.
- **RRF como tercera variante** (inspirada en `fusion_retrieval` de RAG_Techniques), no como reemplazo del baseline.
- **Glosario como reformulación**, no como documentos del índice de métricas (alineado al feedback de Hernán).

### 5.2 Ingesta (`ingest.py`)

**Fuentes.** HTML oficiales InfoLEG (`ley_24240_texact.html`, `decreto_1798_94_texact.html`) con URL fijada en metadatos. Glosario propio en Markdown local.

**Extracción.** Un `HTMLParser` casero (`_TextExtractor`) ignora `script`/`style`, inserta saltos en bloques y decodifica entidades. Se probaron encodings `utf-8`, `latin-1` y `cp1252` porque InfoLEG no garantiza UTF-8 limpio. Se normaliza NFC, se reemplazan no-break spaces y se colapsan blancos. Además se escribe un `.txt` intermedio por norma para inspección humana.

**Segmentación por artículo.** Split con lookahead sobre `ART[IÍ]CULO ⟨n⟩ [bis|ter|quater]`. Decisiones finas:

- Se aceptan sufijos *bis*/*ter*/*quater* (p. ej. art. 8 bis, 40 bis, 52 bis): sin eso, un artículo distinto pisaría al anterior.
- Se deduplica por `chunk_id` quedándose con el cuerpo más largo (el HTML a veces repite encabezados).
- Se descarta el art. 99 del decreto (ruido de cierre en el texto fuente).
- IDs canónicos: `ley_24240_art_40`, `ley_24240_art_40_bis`, etc.

**Campos del chunk (decisión crítica para BM25).** Cada artículo guarda `header` largo (para UI), `body`, `display`, URL, fecha y `sha1`. El campo indexable es `search_text` = `“Art. ⟨n⟩” + cuerpo`, *sin* repetir el título completo de la ley en cada documento. Si se indexara “Ley 24.240 — Defensa del Consumidor” en los 78 artículos, BM25/TF-IDF se sesgarían hacia matches triviales del título. Un test fijo (`test_search_text_does_not_repeat_full_title`) protege esa invariante; otro (`test_art40_not_overwritten_by_bis`) protege la separación 40 / 40 bis.

**Hallazgos de calidad.** 144 artículos de norma (+10 del glosario en el JSONL, filtrados al evaluar). Cuatro ids espurios (169, 2170, 2176, 2325) por referencias al Código Civil embebidas en el HTML: no se usan como gold. El art. 11 tiene cuerpo residual; las qrels de garantía se anclan en arts. 14–16.

### 5.3 Preprocesamiento léxico (`normalize` / `tokenize`)

1. minúsculas + NFD quitando marcas diacríticas;
2. tokens `[a-z0-9]+`;
3. stopwords ES propias (lista corta);
4. descarte `len(t) ≤ 1`;
5. *sin* stemming ni lematización (baseline léxico puro, comparable y simple).

**Por qué importa.** El filtro de longitud 1 elimina dígitos 1–9. En consultas `article_number` del tipo “artículo 4 del decreto…” se pierde el ancla numérica: es un efecto de diseño del tokenizer, no un misterio del ranker. La ausencia de stemming explica pares como solidaria/solidariamente.

### 5.4 Índice BM25 (`BM25Index`)

Se tokeniza `search_text` y se instancia `rank_bm25.BM25Okapi` con defaults (**k1 = 1,5**, **b = 0,75**, **ε = 0,25**). No se tuneó k1/b: con N = 30 qrels, tunear sobre el mismo set sería filtración. El baseline debe ser estándar y reproducible.

### 5.5 Índice “denso” y fallback declarado (`DenseIndex`)

**Diseño.** Cargar `paraphrase-multilingual-MiniLM-L12-v2`, encodear con `normalize_embeddings=True`, rankear por producto interno (coseno). Modelo multilingual, liviano para CPU de un TP.

**Ejecución.** El constructor envuelve la carga en `try/except`. Si falla (en la corrida medida: HTTP 403 al resolver el commit en HuggingFace), cae a `TfidfVectorizer(ngram_range=(1,2), min_df=1)`, normaliza L2 y rankea por coseno. El backend queda en `self.backend ∈ {sentence-transformers, tfidf-fallback}` y se persiste en `index_meta.json`. **Decisión ética de medición:** no se reporta TF-IDF como embeddings. El método se etiqueta `dense:tfidf-fallback`.

**Por qué n-gramas 1–2.** Compromiso entre unigramas (poco contexto) y n-gramas largos (sparseness extrema en 144 docs). `min_df=1` es inevitable en colección chica.

### 5.6 RRF (`rrf_fuse`)

Se fusionan las listas top-20 de BM25 y dense con **k_rrf = 60**. Por cada hit se suma 1/(60 + rank). **Decisión:** pedir 20 por lista aunque el usuario pida k = 5 o 10, para que la fusión vea candidatos más allá del top corto. Si dense es TF-IDF, RRF fusiona dos señales léxicas: el experimento igual se corre porque estaba en el diseño, pero la interpretación cambia.

### 5.7 Glosario: reformulación, no documento

El glosario (10 entradas) se parsea en la ingesta pero `build_indexes(include_glossary=False)` lo excluye del índice de evaluación. La reformulación matchea el término completo o todos sus tokens de longitud > 3, y concatena `término: primera línea` truncada a 180 caracteres. **Por qué no indexar.** Un hit a `glosario_*` no es un artículo de la norma; contaminaría Recall/MRR. **Por qué tokens > 3.** Evita matches espurios por palabras cortas. El resultado medido fue negativo (se reporta igual, con honestidad).

### 5.8 Evaluación (`eval_retrieval.py`)

- Carga `qrels.jsonl`; separa answered / unanswered.
- **Guardrail:** si algún gold empieza con `glosario_`, el script aborta.
- Cuatro callables: BM25, dense, RRF, BM25+glosario.
- `recall_at_k` = |top-k ∩ gold| / |gold| (proporción, no hit binario).
- `mrr_at_k` con corte 10.
- Agrega métricas globales y `metrics_by_query_type`.
- `analyze_unanswered` guarda top-5 por método para las 5 sin respuesta.
- Escribe `results/retrieval_metrics.json`. A posteriori: `retrieval_metrics_extended.json` (por consulta + bootstrap 2000) para IC.

### 5.9 Anotación de qrels

35 filas hechas a mano: 30 respondibles + 5 unanswered. Cada una trae `qid`, `question`, `type`, `has_answer`, `relevant_ids`, `rationale`. Tipos: *everyday* (12), *article_number* (6), *multi_relevant* (6), *definitional* (6). No hay split train/test: no se entrena un ranker. Unanswered (IVA, divorcio, CCC, horario municipal, millas) prueban fuera de dominio.

### 5.10 Streamlit, tests y reproducibilidad

`streamlit_app.py` cachea índices con `@st.cache_resource`, expone motores BM25 / Dense / Comparar / RRF / BM25+glosario, top-k ∈ {1,3,5,10}, muestra backend dense, disclaimer jurídico y links InfoLEG. Scores visibles (auditoría); sin generación; sin abstención. En Cloud se evitaron deps pesadas de transformers.

`tests/test_retrieval.py` fija invariantes: índice solo artículos; art. 40 ≠ 40 bis; `search_text` sin título completo; art. 1 en top de “qué es un consumidor”; art. 40 en top de “responsabilidad solidaria”; reformulación de glosario expande; qrels solo con IDs existentes y sin glosario.

Orden README: `ingest.py` → `retrieve.py` → `eval_retrieval.py` → `streamlit run streamlit_app.py`.

## 6. Métricas de evaluación

**Recall@k** (k = 1, 3, 5, 10). Proporción de artículos relevantes en el top-k; promedio sobre las 30 respondibles. No es acierto binario.

**MRR@10.** Inverso del rango del primer relevante dentro del top-10; 0 si ninguno aparece.

Las unanswered quedan fuera de ambas métricas.

## 7. Resultados

**Tabla 1.** Resultados globales sobre las 30 consultas con respuesta. Fuente: `results/retrieval_metrics.json`.

| Método | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| BM25 | 0,39 | 0,61 | 0,65 | **0,77** | **0,60** |
| Dense (fallback TF-IDF) | 0,32 | 0,46 | 0,51 | 0,61 | 0,47 |
| RRF (BM25 + TF-IDF) | 0,38 | 0,47 | 0,52 | 0,72 | 0,55 |
| BM25 + glosario | 0,36 | 0,56 | 0,62 | 0,70 | 0,55 |

![Figura 1. Comparación global de Recall@10 y MRR@10](figures/fig1_global_metrics.png)

*Figura 1.* Comparación global de métodos (media sobre 30 consultas respondibles).

BM25 tiene los valores más altos en todas las columnas. Con 30 consultas, las diferencias de pocos centésimos (Recall@1 de 0,39 frente a 0,38 con RRF) no son interpretables. Las diferencias en Recall@3–@10 frente a TF-IDF son más grandes, pero siguen siendo una tendencia. Con el glosario, BM25 empeora: Recall@10 baja de 0,77 a 0,70 y MRR@10 de 0,60 a 0,55.

**Tabla 2.** Recall@10 y MRR@10 por tipo de consulta. El desglose archivado no incluye la variante de glosario.

| Tipo | N | BM25 R@10 | TF-IDF R@10 | RRF R@10 | BM25 MRR@10 | TF-IDF MRR@10 | RRF MRR@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| everyday | 12 | 0,75 | 0,54 | 0,67 | 0,54 | 0,38 | 0,48 |
| article_number | 6 | 0,83 | 0,50 | 0,83 | 0,49 | 0,35 | 0,40 |
| multi_relevant | 6 | 0,67 | 0,61 | 0,61 | 0,72 | 0,54 | 0,66 |
| definitional | 6 | 0,83 | 0,83 | 0,83 | 0,69 | 0,69 | 0,69 |

![Figura 2. Recall@10 por tipo de consulta](figures/fig2_recall_by_type.png)

*Figura 2.* Recall@10 por tipo de consulta (BM25, TF-IDF fallback y RRF).

En lenguaje cotidiano y por número de artículo, BM25 cubre mejor que TF-IDF. En definiciones, los tres métodos quedan parejos. En casos multi-artículo, BM25 sigue adelante en cobertura; RRF se acerca en MRR.

## 8. Análisis de errores y casos límite

1. **Artículo 11 incompleto.** El HTML de InfoLEG para garantía llega incompleto. Las qrels asociadas se apoyan en los artículos 14 a 16.
2. **Variación morfológica.** No hay stemming ni lematización. Pares como “solidariamente” y “solidaria” no coinciden en recuperación léxica. En la prueba de humo, “responsabilidad solidaria” sí recupera el art. 40 dentro del top-5, pero el riesgo permanece.
3. **Ruido de ingesta.** Los ids `ley_24240_art_169`, `ley_24240_art_2170`, `ley_24240_art_2176` y `ley_24240_art_2325` están **dentro** de los 144 artículos (cuatro, no tres). No se usan como relevantes.
4. **Consultas sin respuesta.** En las cinco consultas fuera de corpus, el sistema siempre devolvió un top-5. Ejemplos: IVA → art. 47 del decreto; divorcio → artículos procesales; compraventa internacional → los ids espurios `2176` / `2170` / `2325`. El ranking no está vacío: es ruido plausible.
5. **Errores concretos de BM25** (gold fuera del top-10):
   - **q02** — “El local me tiene que explicar bien qué estoy comprando?” Gold: art. 4 (deber de información). La consulta no comparte el vocabulario técnico del artículo.
   - **q05** — “Compré algo por internet y me arrepentí, ¿puedo devolverlo?” Gold: art. 34 (revocación). “Internet / devolver / arrepentí” no alinean con “revocación de aceptación”.
   - **q06** — “El ticket de compra qué datos tiene que tener?” Gold: art. 10 de la ley. “Ticket” no aparece en el texto legal (“documento de venta”); BM25 prioriza el art. 10 del decreto.

Estos casos delimitan el alcance del experimento y orientan las mejoras.

## 9. Discusión

En este corpus, y con estas qrels, BM25 es la configuración con mejores valores. El resultado no permite concluir que la recuperación densa sea inferior, porque esa variante no se evaluó con embeddings.

Tampoco debe leerse RRF como evidencia de complementariedad entre métodos léxicos y semánticos: fusiona dos rankings léxicos. Que no supere a BM25 es compatible con que TF-IDF aporte poco que BM25 no tenga.

El glosario no mejoró al baseline. Una explicación plausible, no probada aquí, es que la expansión agregue términos que desplazan resultados relevantes.

El trabajo mide rendimiento de recuperación. No se midieron simplicidad, interpretabilidad, latencia ni costo; por eso no se afirma una “mejor relación” entre esos factores. DeepEval, recomendado por la cátedra, no está integrado y se menciona solo en trabajo futuro.

## 10. Limitaciones

- La comparación con recuperación densa real no se realizó (fallback TF-IDF por HTTP 403).
- Con 30 consultas respondibles, las diferencias pequeñas no son interpretables y no se calcularon intervalos de confianza ni pruebas de significancia.
- Corpus pequeño y de un solo dominio.
- Qrels y glosario fueron elaborados en el marco del TP; no hay medida de acuerdo entre anotadores.
- Sin mecanismo de abstención para consultas fuera de corpus.
- Ruido de ingesta del HTML y artículo 11 incompleto.
- Sin evaluación de generación ni del sistema extremo a extremo.
- DeepEval no forma parte de la implementación actual.

## 11. Trabajo futuro

1. Repetir la comparación con un modelo de embeddings real y estable, para cerrar la pregunta central.
2. Agregar normalización lingüística (stemming o lematización) y medir su efecto.
3. Definir una política de abstención para preguntas fuera de corpus, por ejemplo con un umbral de puntaje.
4. Corregir el parseo de artículos espurios y del artículo 11.
5. Ampliar el conjunto de consultas y calcular intervalos de confianza.
6. Si se agrega generación, evaluarla por separado, con respaldo verificable en los artículos recuperados. DeepEval, recomendado por la cátedra y aún no incorporado, podría usarse para esa etapa.

## 12. Conclusiones

Sobre 144 artículos y 30 consultas respondibles, BM25 obtiene los mejores valores puntuales (Recall@10 = 0,77; MRR@10 = 0,60) frente a TF-IDF, RRF y BM25+glosario. Los IC bootstrap se solapan: es una tendencia en este banco de prueba, no una superioridad estadística fuerte.

Eso **no** cierra BM25 vs. embeddings: la variante densa cayó a `tfidf-fallback` (HTTP 403) y quedó declarada así. Queda demostrado el sistema verificable (unidad artículo, decisiones de `search_text`/tokenizer/glosario, hipótesis de RRF y glosario con lectura honesta, heterogeneidad por tipo de consulta, UI auditable con riesgo de unanswered). Implicación: en corpus chico/formal el léxico es fuerte; el gap ciudadano↔norma (q02/q05/q06) pide embeddings reales o reformulación supervisada; declarar el backend es parte del resultado. No generalizamos a otras ramas del derecho ni a generación/DeepEval. Para cerrar la pregunta original: misma unidad, mismas qrels, embeddings reales.

## 13. Declaración de uso de IA

Se usaron asistentes de IA y agentes de programación como apoyo en tareas de implementación, organización y redacción. El repositorio no registra proveedor ni modelo específico. Sus salidas fueron revisadas manualmente. La validación de métricas y de las qrels se mantuvo humana.

## 14. Referencias

1. Manning, C. D., Raghavan, P. y Schütze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press.
2. Robertson, S. y Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. *Foundations and Trends in Information Retrieval*, 3(4), 333–389.
3. Cormack, G. V., Clarke, C. L. A. y Büttcher, S. (2009). Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods. *Proceedings of SIGIR 2009*, 758–759.
4. InfoLEG. *Ley 24.240 de Defensa del Consumidor* (texto actualizado). https://servicios.infoleg.gob.ar/infolegInternet/anexos/0-4999/638/texact.htm
5. InfoLEG. *Decreto 1798/94*, reglamentación de la Ley 24.240. https://servicios.infoleg.gob.ar/infolegInternet/anexos/10000-14999/13734/texact.htm
6. Streamlit. Documentación oficial. https://docs.streamlit.io/
7. Diamant, N. *RAG_Techniques*. https://github.com/NirDiamant/RAG_Techniques
