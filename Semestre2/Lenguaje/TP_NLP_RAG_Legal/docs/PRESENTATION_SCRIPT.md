# Guion oral — TP NLP RAG legal (Ley 24.240)

**Curso:** Procesamiento del Lenguaje Natural · Universidad de Palermo  
**Cátedra / feedback de alcance:** Hernán (nov. 2026)  
**Alumno:** Jesús Medina · jesusmedina1229@gmail.com  
**Línea:** 7 · Sistema RAG y evaluación de recuperación  
**Modalidad:** A · Implementación  
**Duración objetivo:** ~12–15 minutos + preguntas  

Leé la tarjeta de números primero. Después el guion, en voz alta, de corrido. Los números salen de `results/retrieval_metrics.json` y `results/retrieval_metrics_extended.json`. Si un número no está ahí, no lo digas.

Backend de la corrida: `data/processed/index_meta.json` → `sentence-transformers`  
Informe: `docs/PAPER.pdf`  
Demo: https://universidad-palermo-gwgyegr4raccynjdazfqv3.streamlit.app/  
Repo: https://github.com/Jesusm1229/universidad-palermo-nlp-rag-legal  

---

## Tarjeta de números (no se lee como tabla)

| Hecho | Valor |
|---|---|
| Artículos en índice | 144 (Ley 78 + Decreto 66) |
| Consultas respondibles \(N\) | 30 |
| Unanswered (aparte) | 5 |
| BM25 Recall@10 / MRR@10 | 0,77 / 0,60 |
| MiniLM Recall@10 / MRR@10 | 0,58 / 0,52 |
| RRF Recall@10 / MRR@10 | 0,73 / 0,61 |
| BM25+glosario R@10 / MRR | 0,70 / 0,55 |
| MiniLM en `article_number` R@10 | 0,00 (\(n=6\)) |
| Everyday MiniLM MRR vs BM25 | 0,64 vs 0,54 |
| Multi MiniLM MRR vs BM25 | 0,77 vs 0,72 |
| RRF Recall@1 | 0,43 |
| Bootstrap | \(B=2000\), seed 42 |
| RRF | \(k=60\), pool top-20 |
| Dense model | `paraphrase-multilingual-MiniLM-L12-v2` |

---

## Guion hablado

### 1. Apertura (~1 min)

Buenas. Armé un buscador para preguntas de un ciudadano sobre la Ley 24.240 y el Decreto 1798/94. Es Modalidad A, línea 7: implementación, con experimentos que se pueden volver a correr.

El sistema no redacta un dictamen. Devuelve artículos, con puntaje y link a InfoLEG. Si después alguien pone un modelo de lenguaje encima, el error del ranking y el error del texto se mezclan, y no se sabe cuál falló. Por eso medí solo el ranking.

### 2. El problema (~1,5 min)

Alguien compra un televisor y pregunta si la ley lo considera consumidor. O si puede devolver algo que compró por internet. O qué datos tiene que traer el ticket. Habla así. La ley no. Está partida en artículos y escrita en otro registro.

Si el buscador trae el artículo equivocado, cualquier texto que se genere después puede citar mal y sonar seguro. En este corpus, BM25 anda cuando la pregunta y el artículo comparten palabras. Dense retrieval apunta a otra cosa: que “me arrepentí de la compra” quede cerca de un artículo que dice “revocación”, aunque las palabras no coincidan.

Con la cátedra el alcance quedó acotado. Comparar BM25 y dense sobre los mismos artículos. Unidad de evaluación: el artículo. Consultas tipadas: lenguaje cotidiano, número de artículo, varias relevantes, definiciones. Las que no tienen respuesta en el corpus, aparte. Métricas: Recall en varios cortes y MRR con corte en diez.

### 3. Pregunta (~45 s)

La pregunta es esta: ¿BM25 o dense retrieval recupera mejor los artículos para esas preguntas ciudadanas, sobre la Ley 24.240 y el Decreto 1798/94?

Lo que salió, en corto, para que se escuche el resto con ese marco: BM25 tiene el Recall@10 más alto. MiniLM sube el MRR en preguntas cotidianas y en las de varios artículos, y en las de número de artículo el Recall@10 de MiniLM es cero. El promedio solo no cuenta esa diferencia.

### 4. Corpus y consultas (~1,5–2 min)

El índice tiene 144 artículos. 78 de la ley y 66 del decreto. Un hit válido es un artículo. Un párrafo suelto no cuenta. Una ficha de glosario tampoco: si la indexaba, podía “acertar” texto que no es la norma. El glosario está en el repo, y entra en una sola variante: si la pregunta nombra un término, le pego una definición corta y vuelvo a buscar con BM25. Esa corrida se reporta sola. No se mezcla con el índice de las métricas principales.

Las qrels las anoté a mano. 30 consultas con artículos gold y un rationale, y 5 unanswered. “¿Me considera consumidor?” no se parece a “artículo 4 del decreto 1798/94”, ni a una pregunta con dos o tres artículos relevantes, ni a una definición donde la palabra ya está escrita en el artículo. Por eso tienen tipo.

Las unanswered no entran al promedio. IVA, compraventa internacional, cosas así. Sirven para ver qué hace el ranking cuando no hay artículo que recuperar. Hoy siempre devuelve un top 5. No dice “esto no está en el corpus”. En el HTML de InfoLEG además aparecen ids que no son artículos reales, y a veces el ranking los muestra.

### 5. Cómo está armado (~2 min)

Bajé el HTML de InfoLEG y lo partí por artículo. El campo que se indexa es `search_text`. El título “Ley 24.240 — Defensa del Consumidor” no va repetido en los 78 artículos. Si va en todos, BM25 se queda con el título y deja de mirar el cuerpo. Eso está en los tests.

BM25 es `BM25Okapi` con los defaults: k1 = 1,5 y b = 0,75. No los toqué sobre las mismas 30 qrels. Si los ajustaba ahí, el baseline quedaba hecho a medida de este set.

Dense es MiniLM, `paraphrase-multilingual-MiniLM-L12-v2`. Encodeo el corpus con vectores normalizados y ordeno por coseno. En `index_meta` el backend de esta corrida es `sentence-transformers`. Si el modelo no baja, el código pasa a TF-IDF, lo escribe en el meta y lo imprime. Esa corrida no se presenta como embeddings. En la del paper, MiniLM cargó.

La tercera variante es RRF: top 20 de BM25 y top 20 de MiniLM, con k = 60. La cuarta es BM25 con la reformulación del glosario. La evaluación guarda la media, el corte por tipo, el corte por consulta, y un bootstrap de 2000 réplicas con semilla 42. Con 30 consultas, el número solo es poco.

### 6. Demo (~1–1,5 min)

Abro la app. El link está en el README. Corro dos preguntas.

La primera: “compré un televisor y quiero saber si la ley me considera consumidor”. Suele salir el artículo 1, con puntaje y con el motor que elegí.

La segunda: “artículo 4 del decreto 1798/94”. En el promedio de `article_number`, MiniLM no mete el gold en el top 10. Si en Cloud el backend dice `tfidf-fallback`, lo digo. Esa pantalla no es la corrida del paper.

Sin red, abro `src/retrieve.py` y `src/eval_retrieval.py`. `DenseIndex` intenta MiniLM y, si falla, deja el fallback escrito. El eval escribe el JSON global y el extended con el bootstrap.

### 7. Qué miden Recall y MRR (~1,5–2 min)

Gold es el artículo (o los artículos) que anoté como correctos para esa pregunta. Ejemplo: “compré un televisor y quiero saber si la ley me considera consumidor” → gold = artículo 1.

Recall@k es la fracción del gold que cayó en los primeros k resultados. Un solo artículo gold y está en el top 10 → Recall@10 = 1. Dos artículos gold y solo uno entró al top 10 → Recall@10 = 0,5. Mide cuánto del gold recuperé, no si quedó primero.

MRR es Mean Reciprocal Rank: promedio del rango recíproco. “Rango recíproco” es uno dividido el puesto del primer gold. “Mean” es el promedio de eso sobre las consultas. MRR@10 mira solo el primer gold, y solo si aparece en el top 10.

Busco en qué puesto aparece el primer artículo correcto y el score de esa pregunta es uno dividido ese puesto. Si está primero → 1/1 = 1. Si está segundo → 1/2 = 0,5. Si está tercero → 1/3 ≈ 0,33 (rango 3 quiere decir: hay dos artículos delante que no son el gold, y el correcto es el tercero de la lista). Si no aparece en el top 10 → 0. Ejemplo: el ranking sale art. 3, art. 52, art. 1, y el gold era art. 1 → puesto 3 → MRR de esa pregunta = 1/3.

Después promedio esas 30 consultas respondibles. Ese promedio es el MRR@10 del método. El corte es 10, el mismo pool que Recall@10. En la corrida, BM25 da MRR@10 ≈ 0,60: en promedio el primer gold no siempre es el primero, pero suele estar arriba.

Las uso juntas. Un MRR alto con Recall bajo es “cuando aparece, aparece arriba, y a veces falta parte del gold”. Un Recall alto con MRR bajo es “está en el top 10, y no primero”.

### 8. Números globales (~1,5 min)

En las 30 consultas, BM25 tiene Recall@10 = 0,77 y MRR@10 = 0,60. MiniLM, 0,58 y 0,52. RRF, 0,73 y 0,61. RRF también tiene el Recall@1 más alto: 0,43. BM25 con glosario baja el Recall@10 a 0,70. Pegarle definiciones a la pregunta, en este set, empeoró el ranking.

Los intervalos al 95%, con 2000 réplicas, se solapan. Con N = 30 eso no alcanza para decir que BM25 gana fuera de este corpus. La diferencia media de Recall@10 entre BM25 y MiniLM es cerca de 0,18. La mediana por consulta es 0. El promedio lo mueven pocas consultas, no un margen parejo en las 30.

### 9. Por tipo de consulta (~1,5–2 min)

En everyday, el MRR de MiniLM es 0,64 y el de BM25 es 0,54. En multi_relevant, 0,77 contra 0,72, y RRF queda un poco más arriba. En definitional el Recall@10 empata en 0,83: la palabra de la definición ya está en el artículo, y el match léxico alcanza.

En article_number hay 6 consultas. BM25 tiene Recall@10 = 0,83. MiniLM tiene 0. RRF queda en 0,67, porque todavía usa la lista de BM25. MiniLM, en este corpus, no fija el número de artículo.

RRF sube el MRR global y el Recall@1. No pasa el Recall@10 de BM25 solo. Fusiona dos listas. Cuando una de las dos falla en un tipo, la fusión no lo arregla.

### 10. Consultas que fallan (~1,5–2 min)

Hay cinco consultas con Recall@10 de BM25 en 0.

“El local me tiene que explicar bien qué estoy comprando” apunta al artículo 4. BM25, MiniLM y RRF fallan el top 10. “Explicar la compra” y el texto del deber de información no se encuentran.

“Compré algo por internet y me arrepentí, ¿puedo devolverlo?” apunta al artículo 34. BM25 y RRF no lo meten en el top 10. MiniLM sí, con Recall@10 = 1 y MRR = 0,12. Aparece, y tarde.

“El ticket de compra qué datos tiene que tener” apunta al artículo 10. La pregunta dice ticket. El artículo habla de documento de venta. Ninguno lo recupera en el top 10.

“Artículo 4 del decreto 1798/94” falla por dos lados. El tokenizer tira los dígitos de un solo carácter, así que BM25 pierde el 4. MiniLM tampoco trae ese id.

“¿Qué dice la reglamentación sobre quiénes son consumidores?” tiene como gold el artículo 1 del decreto. El ranking se va a artículos de la ley.

En unanswered el ranking igual arma un top 5. En la de compraventa internacional aparecen ids que vienen del HTML y no son artículos. El buscador no tiene una salida de “no está en el corpus”.

### 11. Límites (~45 s)

El encoder es MiniLM genérico, multilingual, no un modelo entrenado en derecho argentino. Hay un solo anotador. El HTML de InfoLEG mete ruido. El tokenizer le saca a BM25 los números de un dígito. No medí generación ni DeepEval: el TP era el ranking. En Streamlit Cloud, si no está `sentence-transformers`, puede aparecer el fallback TF-IDF. Hay que leer el backend en pantalla.

### 12. Cierre (~40 s)

BM25 tiene el mejor Recall@10 de esta corrida, 0,77. RRF tiene el mejor MRR@10, 0,61. MiniLM queda en 0,58 y 0,52, sube el MRR en preguntas de significado, y en número de artículo el Recall@10 es 0.

Lo que queda usable es el set de 144 artículos, las 30 qrels con tipo y rationale, las cuatro variantes, y la app con puntajes. El paso siguiente es un encoder, o una fusión, que no pierda el número de artículo. El glosario sigue fuera del índice.

El PDF está en `docs/PAPER.pdf`. El código, en el repo público. La demo, en Streamlit. Si quieren, paso a las preguntas.

---

## Si piden la fórmula

Recall@k = |top-k ∩ gold| / |gold|. MRR = Mean Reciprocal Rank. MRR@k = promedio de (1 / puesto del primer gold), o 0 si no está en el top k. Rango 3 = el gold correcto es el tercer resultado → 1/3. El promedio es sobre las 30 consultas con respuesta. Acá el documento relevante es un artículo anotado en las qrels.

---

## Mientras corre la demo

Estoy en la app. Elijo el motor, dejo el top k en 10, y escribo una pregunta de ciudadano. La lista trae artículo, puntaje y link a InfoLEG. Cambio a una pregunta que nombra un artículo del decreto y se ve cómo se mueve el ranking. En el paper eso mismo está agregado en Recall y MRR, sobre las 30 qrels.

---

## Q&A

**¿Por qué no hay texto generado ni DeepEval?**  
Quería ver el ranking solo. Si genero el párrafo, un error puede venir del artículo recuperado o del modelo que escribe. DeepEval iría después, con el ranking ya medido.

**¿Por qué el glosario no está en el índice?**  
Una ficha de glosario no es un artículo de la ley ni del decreto. La unidad que pidió la cátedra es el artículo. El glosario solo alarga la pregunta en una variante aparte, y esa variante bajó el Recall@10 de 0,77 a 0,70.

**¿RRF no debería ganar siempre?**  
Fusiona dos listas. En este set sube el MRR a 0,61 y el Recall@1 a 0,43. El Recall@10 de BM25 solo sigue en 0,77. Cuando MiniLM falla en los números de artículo, RRF queda en el medio, 0,67, porque todavía tiene a BM25.

**¿Dense no sirve?**  
En everyday el MRR de MiniLM es 0,64 contra 0,54 de BM25. En multi_relevant, 0,77 contra 0,72. En article_number el Recall@10 de MiniLM es 0. Ahí el embedding no reemplaza el match del número.

**¿Y el HTTP 403 / TF-IDF?**  
Si MiniLM no descarga, el código usa TF-IDF y lo deja escrito en `index_meta`. La corrida del paper es `sentence-transformers`. Esas métricas no son las de TF-IDF.

**¿Esto vale para todo el derecho argentino?**  
No. Es defensa del consumidor, 144 artículos, 30 consultas, un anotador.

---

## Checklist (2 min)

- [ ] De memoria: BM25 0,77 · MiniLM 0,58 · RRF MRR 0,61 · article_number MiniLM = 0
- [ ] Streamlit abierto
- [ ] `docs/PAPER.pdf` a mano
- [ ] Si la pantalla dice `tfidf-fallback`, decirlo
- [ ] La declaración de uso de IA está al final del paper; los números se contrastaron con los JSON

---

## No decir

Dense no tiene el Recall@10 más alto. RRF no gana las cuatro métricas. El glosario no mejoró el índice: no está en el índice, y la reformulación bajó Recall@10. DeepEval no se corrió. Los JSON de métricas no los escribió el modelo de lenguaje; se revisaron contra la corrida.
