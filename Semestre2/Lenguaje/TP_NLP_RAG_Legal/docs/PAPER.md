# BM25 frente a una variante vectorial léxica en un buscador legal acotado en español: evaluación de recuperación sobre la Ley 24.240 y el Decreto 1798/94

Jesús Medina  
Universidad de Palermo · Procesamiento del Lenguaje Natural (2026)  
Modalidad A (Implementación) · Línea 7: Sistema RAG y evaluación de recuperación

## 1. Resumen

Se evalúa un buscador legal acotado sobre la Ley 24.240 y el Decreto 1798/94 para consultas ciudadanas en español, con el artículo como unidad de evaluación. Se comparan cuatro configuraciones: BM25, una variante “densa”, una fusión por Reciprocal Rank Fusion (RRF) y BM25 con reformulación por glosario. El conjunto de prueba tiene 35 consultas (30 con respuesta y 5 sin respuesta), con artículos relevantes y justificación por consulta.

En la ejecución medida, la variante “densa” se ejecutó como *fallback* TF-IDF y no con embeddings: HuggingFace respondió HTTP 403 al resolver el modelo. Por eso no se obtuvo una comparación contra recuperación densa real, y RRF fusiona en la práctica dos rankings léxicos. Sobre 144 artículos indexados, BM25 obtuvo los mejores valores (Recall@10 = 0,77; MRR@10 = 0,60). Con solo 30 consultas respondibles, esto es una tendencia y no una conclusión estadística. El producto es una aplicación Streamlit que muestra puntajes y enlaces a la fuente oficial.

## 2. Introducción

Quien consulta una norma sin formación jurídica escribe en lenguaje cotidiano, mientras que la ley está redactada en lenguaje técnico y organizada por artículos. Antes de evaluar cualquier generación de respuestas, conviene medir si el sistema recupera los artículos pertinentes.

Este trabajo estudia ese problema en un corpus acotado de defensa del consumidor. La pregunta de partida es: ¿BM25 o recuperación densa recupera mejor artículos relevantes para preguntas ciudadanas en español sobre la Ley 24.240 y el Decreto 1798/94? Como extensiones se incorporan una fusión por RRF y una variante con glosario.

Los resultados responden a esa pregunta solo en parte, porque la variante densa no se ejecutó con embeddings. Lo que el trabajo aporta es un banco de prueba reproducible a nivel artículo y una medición honesta de lo que el pipeline actual puede sostener.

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

**Tamaño.** El índice principal contiene **144 artículos**: **78** de la Ley 24.240 y **66** del Decreto 1798/94. Dentro de esos 144 hay tres identificadores espurios (`ley_24240_art_2170`, `ley_24240_art_2176`, `ley_24240_art_2325`), producto de referencias al Código Civil embebidas en el HTML. No se usan como gold.

**Glosario.** El glosario propio (`data/raw/glosario.md`) tiene **10** entradas y no forma parte del índice evaluado. Se usa solo para reformular consultas en una variante aparte.

**Limitaciones del corpus.** Es pequeño y de un solo dominio, por lo que no permite generalizar a otras ramas del derecho. El HTML de InfoLEG también presenta problemas de estructura: el artículo 11 de la ley existe, pero su cuerpo es residual; las qrels de garantía se apoyan en los arts. 14–16.

## 5. Arquitectura y procesamiento

El pipeline tiene cuatro etapas: ingesta del HTML y segmentación por artículo; construcción del índice; recuperación; y evaluación. La interfaz es una aplicación Streamlit.

La normalización de texto convierte a minúsculas, elimina tildes (NFD), tokeniza con expresiones alfanuméricas, aplica una lista de stopwords en español y descarta tokens de longitud 1. Cada artículo se representa con metadatos de norma, número, texto de búsqueda, puntaje y URL de fuente.

La interfaz permite escribir una pregunta libre, elegir el motor (`BM25`, `Dense`, `Comparar`, `RRF`, `BM25 + glosario`), fijar `top-k` e inspeccionar cada artículo con su puntaje y enlace a InfoLEG. No incluye generación ni abstención. Hay una demo pública en Streamlit Cloud con el mismo comportamiento y backend `tfidf-fallback`.

## 6. Métodos comparados

Los cuatro métodos operan sobre el mismo índice de 144 artículos.

**BM25.** Baseline léxico con `rank_bm25.BM25Okapi` y parámetros por defecto **k1 = 1,5**, **b = 0,75** y **epsilon = 0,25**.

**Dense (en la práctica, TF-IDF).** Se diseñó como recuperación vectorial con `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`. En el entorno medido, HuggingFace devolvió **403** al resolver la revisión del modelo y se ejecutó un *fallback* TF-IDF (`TfidfVectorizer`, n-gramas 1–2, `min_df=1`) con similitud coseno, registrado en `index_meta.json` como `tfidf-fallback`. Todo lo que sigue sobre esta variante debe leerse como resultado de TF-IDF, no de embeddings. No hay una corrida archivada con embeddings reales.

**RRF.** Fusión de los top-20 de BM25 y de la variante densa con Reciprocal Rank Fusion (Cormack, Clarke y Büttcher, 2009), con constante **k = 60**: cada documento suma 1/(k + rango) en cada lista. Como la variante densa es TF-IDF, esta fusión combina dos métodos léxicos y no mide complementariedad entre recuperación léxica y semántica.

**BM25 + glosario.** Misma recuperación BM25. Si el término del glosario (o todos sus tokens de más de tres caracteres) aparece en la consulta normalizada, se concatena la primera línea de la definición (hasta 180 caracteres). El índice no cambia.

**Efecto del fallback sobre la comparación.** Comparar BM25 con TF-IDF contrasta dos modelos léxicos, no un modelo léxico con uno semántico. La pregunta central del proyecto queda, por tanto, parcialmente abierta.

## 7. Protocolo experimental

**Conjunto de consultas.** 35 consultas: 30 con respuesta y 5 sin respuesta. Las respondibles se distribuyen así: lenguaje cotidiano (`everyday`) 12, número de artículo (`article_number`) 6, más de un artículo relevante (`multi_relevant`) 6 y definición (`definitional`) 6.

**Juicios de relevancia (qrels).** Cada consulta respondible incluye la lista de artículos relevantes y una justificación en lenguaje natural (`data/annotations/qrels.jsonl`). Todas las 35 filas tienen `type` y `rationale`. Los gold IDs existen en el índice y no apuntan al glosario.

**Consultas sin respuesta.** Preguntas fuera del corpus (IVA, divorcio, compraventa internacional, horarios municipales, millas aéreas). No entran en Recall ni en MRR y se analizan aparte.

**Procedimiento.** Todos los métodos se ejecutaron sobre las mismas consultas y el mismo índice. Las métricas están implementadas en `src/eval_retrieval.py`.

## 8. Métricas de evaluación

**Recall@k** (k = 1, 3, 5, 10). Para cada consulta, proporción de artículos relevantes que aparecen entre los k primeros resultados (`|top-k ∩ relevantes| / |relevantes|`); luego se promedia sobre las 30 consultas con respuesta. No es un acierto binario.

**MRR@10.** Promedio del inverso del rango del primer artículo relevante dentro de los diez primeros; vale 0 si ninguno aparece.

Recall indica cobertura y MRR indica qué tan arriba aparece el primer acierto. Las consultas sin respuesta quedan fuera de ambas métricas.

## 9. Resultados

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

## 10. Análisis de errores y casos límite

1. **Artículo 11 incompleto.** El HTML de InfoLEG para garantía llega incompleto. Las qrels asociadas se apoyan en los artículos 14 a 16.
2. **Variación morfológica.** No hay stemming ni lematización. Pares como “solidariamente” y “solidaria” no coinciden en recuperación léxica. En la prueba de humo, “responsabilidad solidaria” sí recupera el art. 40 dentro del top-5, pero el riesgo permanece.
3. **Ruido de ingesta.** Los ids `ley_24240_art_2170`, `ley_24240_art_2176` y `ley_24240_art_2325` están **dentro** de los 144 artículos. No se usan como relevantes.
4. **Consultas sin respuesta.** En las cinco consultas fuera de corpus, el sistema siempre devolvió un top-5. Ejemplos: IVA → art. 47 del decreto; divorcio → artículos procesales; compraventa internacional → los ids espurios `2176` / `2170` / `2325`. El ranking no está vacío: es ruido plausible.
5. **Errores concretos de BM25** (gold fuera del top-10):
   - **q02** — “El local me tiene que explicar bien qué estoy comprando?” Gold: art. 4 (deber de información). La consulta no comparte el vocabulario técnico del artículo.
   - **q05** — “Compré algo por internet y me arrepentí, ¿puedo devolverlo?” Gold: art. 34 (revocación). “Internet / devolver / arrepentí” no alinean con “revocación de aceptación”.
   - **q06** — “El ticket de compra qué datos tiene que tener?” Gold: art. 10 de la ley. “Ticket” no aparece en el texto legal (“documento de venta”); BM25 prioriza el art. 10 del decreto.

Estos casos delimitan el alcance del experimento y orientan las mejoras.

## 11. Discusión

En este corpus, y con estas qrels, BM25 es la configuración con mejores valores. El resultado no permite concluir que la recuperación densa sea inferior, porque esa variante no se evaluó con embeddings.

Tampoco debe leerse RRF como evidencia de complementariedad entre métodos léxicos y semánticos: fusiona dos rankings léxicos. Que no supere a BM25 es compatible con que TF-IDF aporte poco que BM25 no tenga.

El glosario no mejoró al baseline. Una explicación plausible, no probada aquí, es que la expansión agregue términos que desplazan resultados relevantes.

El trabajo mide rendimiento de recuperación. No se midieron simplicidad, interpretabilidad, latencia ni costo; por eso no se afirma una “mejor relación” entre esos factores. DeepEval, recomendado por la cátedra, no está integrado y se menciona solo en trabajo futuro.

## 12. Limitaciones

- La comparación con recuperación densa real no se realizó (fallback TF-IDF por HTTP 403).
- Con 30 consultas respondibles, las diferencias pequeñas no son interpretables y no se calcularon intervalos de confianza ni pruebas de significancia.
- Corpus pequeño y de un solo dominio.
- Qrels y glosario fueron elaborados en el marco del TP; no hay medida de acuerdo entre anotadores.
- Sin mecanismo de abstención para consultas fuera de corpus.
- Ruido de ingesta del HTML y artículo 11 incompleto.
- Sin evaluación de generación ni del sistema extremo a extremo.
- DeepEval no forma parte de la implementación actual.

## 13. Trabajo futuro

1. Repetir la comparación con un modelo de embeddings real y estable, para cerrar la pregunta central.
2. Agregar normalización lingüística (stemming o lematización) y medir su efecto.
3. Definir una política de abstención para preguntas fuera de corpus, por ejemplo con un umbral de puntaje.
4. Corregir el parseo de artículos espurios y del artículo 11.
5. Ampliar el conjunto de consultas y calcular intervalos de confianza.
6. Si se agrega generación, evaluarla por separado, con respaldo verificable en los artículos recuperados. DeepEval, recomendado por la cátedra y aún no incorporado, podría usarse para esa etapa.

## 14. Conclusiones

Se construyó un buscador legal acotado y reproducible para consultas ciudadanas sobre defensa del consumidor, con el artículo como unidad de evaluación. De las cuatro configuraciones medidas, BM25 obtuvo los mejores valores (Recall@10 = 0,77; MRR@10 = 0,60), con la salvedad de que el conjunto de prueba es pequeño.

El resultado sostiene a BM25 como baseline sólido en este corpus. No permite afirmar nada sobre recuperación densa con embeddings, porque esa variante se ejecutó como TF-IDF. La pregunta central queda parcialmente abierta, y se indica qué hace falta para cerrarla.

## 15. Declaración de uso de IA

Se usaron asistentes de IA y agentes de programación como apoyo en tareas de implementación, organización y redacción. El repositorio no registra proveedor ni modelo específico. Sus salidas fueron revisadas manualmente. La validación de métricas y de las qrels se mantuvo humana.

## 16. Referencias

1. Manning, C. D., Raghavan, P. y Schütze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press.
2. Robertson, S. y Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. *Foundations and Trends in Information Retrieval*, 3(4), 333–389.
3. Cormack, G. V., Clarke, C. L. A. y Büttcher, S. (2009). Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods. *Proceedings of SIGIR 2009*, 758–759.
4. InfoLEG. *Ley 24.240 de Defensa del Consumidor* (texto actualizado). https://servicios.infoleg.gob.ar/infolegInternet/anexos/0-4999/638/texact.htm
5. InfoLEG. *Decreto 1798/94*, reglamentación de la Ley 24.240. https://servicios.infoleg.gob.ar/infolegInternet/anexos/10000-14999/13734/texact.htm
6. Streamlit. Documentación oficial. https://docs.streamlit.io/
7. Diamant, N. *RAG_Techniques*. https://github.com/NirDiamant/RAG_Techniques
