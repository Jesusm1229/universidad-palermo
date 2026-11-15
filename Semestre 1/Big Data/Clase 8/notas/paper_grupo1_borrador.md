# Benchmarking Pandas vs PySpark y Clasificación de Impacto Vial sobre US Accidents (2016–2023)

**Borrador v2 (tono más natural) — Grupo 1 · Big Data / MIA · Universidad de Palermo**  
*Pasar a `Formato_Investigadores.doc`. Completar autores, mails y link al código.*

---

**Autores (completar):**  
<<Apellido, Nombre>> · <<Apellido, Nombre>> · …  
Universidad de Palermo — Maestría en Inteligencia Artificial  
<<email>> · <<email>>

---

## Resumen

*Trabajamos sobre US Accidents (~7,7 millones de filas, CSV de ~3 GB) para resolver las cinco consultas del Grupo 1 (C1, C2, C4, C6 y C7) en Pandas y en PySpark, y para entrenar un clasificador con Spark MLlib (Consigna 6). Para que la comparación sea justa, convertimos una vez el CSV a Parquet y ambos motores leen el mismo archivo; la conversión y la carga quedan fuera del Speedup. Medimos en Google Colab (2 vCPU, 13,6 GB de RAM), con una corrida de calentamiento y la mediana de tres. Los números de las consultas coinciden entre motores. En cambio el Speedup cambia mucho según la consulta: en C2 Spark llega a ~2,45×, pero en C1, C4 y C7 Pandas es más rápido. Eso encaja con lo que se ve en benchmarks de un solo nodo, donde el costo de arrancar tareas en Spark pesa si el trabajo es chico. En ML, un Random Forest con variables de contexto y ubicación da ROC-AUC 0,75 (PR-AUC 0,41) en un split 80/20; si separamos por años, el PR-AUC cae bastante. Cerramos discutiendo lazy evaluation, Catalyst, particiones y Tungsten a partir de estos tiempos.*

**Palabras clave:** Big Data, PySpark, Pandas, benchmarking, US Accidents, Random Forest.

---

## 1. Introducción

Cuando un dataset vial pasa de algunos cientos de miles de filas a varios millones, deja de ser obvio si conviene quedarse en Pandas o pasar a Spark. Ese es el punto del proyecto final de Big Data: no solo “sacar” consultas, sino medir y explicar qué pasa en la práctica.

Usamos *US Accidents* (Moosavi et al. en Kaggle), con siniestros de EE.UU. entre 2016 y 2023 y campos de tiempo, ubicación, clima e infraestructura. Al Grupo 1 le tocó C4 (hotspots, común a todos) más C1, C2, C6 y C7, siempre en los dos motores, más la Consigna 6 en `pyspark.ml`.

Estudios recientes de dataframes en una sola máquina —por ejemplo la evaluación de Pandas, Polars y PySpark de Petrillo et al. (arXiv:2312.11122)— muestran algo parecido a lo que vimos nosotros: Spark ayuda cuando el volumen o el plan de consulta lo amortizan; si no, el overhead de la JVM y del scheduler se nota. Acá el escenario es todavía más chico (Colab con 2 núcleos), así que esperábamos Speedups mixtos y eso fue lo que obtuvimos.

El resto del artículo describe cómo armamos los datos y el banco de prueba, qué salió en cada consulta, el modelo de ML y la lectura de los tiempos.

---

## 2. Desarrollo metodológico

### 2.1. Datos y preprocesamiento

Partimos del CSV oficial `US_Accidents_March23.csv` (3,06 GB; 7.728.394 filas). Lo bajamos a Parquet con las columnas que necesitábamos (~0,38 GB). La idea es simple: si un motor lee CSV y el otro Parquet, el Speedup mezcla formato con cómputo. Acá los dos leen Parquet; lo que tarda armarlo y cargarlo lo anotamos aparte.

Además parseamos fechas, casteamos severidad y booleanos de infraestructura, normalizamos nombres de rutas en C6 y, en C4, armamos candidatos en grilla (corrigiendo un poco la longitud por latitud) para después refinar con Haversine a R = 2 km. Un detalle de dominio que importa para el ML: en este dataset `Severity` habla del impacto en el tráfico, no de heridos.

### 2.2. Entorno de cómputo

Corrimos todo en Google Colab. El runtime que usamos reportó:

| Ítem | Valor |
|------|--------|
| CPU | Intel Xeon @ 2,20 GHz |
| Núcleos | 2 lógicos (1 físico) |
| RAM | 13,61 GB |
| Python / Pandas / PySpark | 3.13.15 / 2.2.3 / 4.0.4 |
| Java | OpenJDK 21 |

Spark en `local[*]`. Después de leer el Parquet hicimos `.cache()` y un `.count()` para materializar. No reportamos tiempos de una PC local: el paper usa Colab.

### 2.3. Protocolo de benchmarking

Por consulta y por motor: una corrida de calentamiento que tiramos, tres cronometradas, nos quedamos con la mediana. También guardamos el RSS pico (proceso Python + hijos JVM). Speedup = mediana Pandas / mediana Spark. Checamos que Pandas y Spark den lo mismo en lo importante (`CHECKS` en True para C1–C7). De yapa exportamos algunos `.explain`, un escalado 10–100 % en C4/C6, y una prueba de OOM leyendo el CSV “lleno” de 46 columnas con Pandas (se corta por memoria, como esperábamos).

### 2.4. Acceso al código

Notebook: `grupo1_bigdata_v2_2.ipynb`. Salidas en la carpeta Drive `BigData_G1_resultados_v2_2` (tablas, gráficos, JSON, planes).  
**Link público:** <<pegar URL>>

---

## 3. Resultados analíticos

### 3.1. C1 — Filtro temporal y distribución horaria

Entre 2021 y 2022 hay **3.326.205** siniestros. Las horas que más aparecen son **16, 17 y 15**; después 7 y 14. Tiene sentido con el pico de la tarde. Los dos motores dan el mismo total y el mismo orden de horas.

### 3.2. C2 — Condiciones contextuales más frecuentes

Lo más frecuente es **Tarde + Fair + visibilidad alta + sin semáforo ni junction** (892.754 casos). O sea: a escala nacional el grueso del dataset no está en tormentas. Eso no dice que el mal clima no importe; dice que el conteo crudo está dominado por el “día normal”.

### 3.3. C4 — Hotspots espaciales (común)

Definimos peligrosidad como `score = n + 3·n_grave` dentro de un radio de 2 km. El 3 es una elección nuestra: un grave cuenta como tres ordinarios. Buscamos candidatos en grilla y refinamos con Haversine (más fiel al “radio R” del enunciado que usar solo celdas).

| Rank | Ciudad | Estado | n (R) | Graves | Score |
|------|--------|--------|------:|-------:|------:|
| 1 | Bronx | NY | 12.850 | 4.904 | 27.562 |
| 2 | Atlanta | GA | 8.286 | 4.853 | 22.845 |
| 3 | Los Angeles | CA | 11.085 | 3.459 | 21.462 |
| 4 | Los Angeles | CA | 11.159 | 2.540 | 18.779 |
| 5 | Dallas | TX | 9.719 | 2.884 | 18.371 |

Los dos de Los Ángeles son focos vecinos: con grillas siempre hay que mirar si uno solo se partió en dos.

### 3.4. C6 — Autopistas críticas y tiempo de despeje

Para el ranking usamos **cuántos** Severity ≥ 3 hay por autopista (eso tomamos como “índice”). Igual mostramos la **tasa** graves/total, por si el enunciado se lee de las dos maneras. El despeje promedio solo mira duraciones entre 0 y 24 h; si el timestamp está roto no entra al promedio, pero la fila sigue contando en graves.

| Autopista | n_graves | Tasa | Despeje medio (min) |
|-----------|---------:|-----:|--------------------:|
| I-95 | 62.206 | 0,355 | 75,6 |
| I-10 | 43.915 | 0,354 | 65,7 |
| I-5 | 38.877 | 0,287 | 67,0 |
| I-80 | 31.135 | 0,355 | 71,3 |
| I-75 | 29.478 | 0,426 | 80,4 |

I-95 gana por volumen. I-75 tiene tasa alta. En el top también hay rutas con despeje medio más largo (p. ej. I-70 / I-94).

### 3.5. C7 — Infraestructura y severidad

| Elemento | Δ sev. media | Δ tasa grave | Prevalencia |
|----------|-------------:|-------------:|------------:|
| Junction | +0,093 | +0,079 | 7,4 % |
| Railway | −0,054 | −0,044 | 0,9 % |
| Stop | −0,140 | −0,136 | 2,8 % |
| Traffic_Signal | −0,144 | −0,117 | 14,8 % |
| Roundabout | −0,144 | −0,150 | ~0,003 % |
| Crossing | −0,167 | −0,140 | 11,3 % |

Lo único que sube severidad y tasa de graves al estar presente es **Junction**. Crossing y semáforo dan medias más bajas; puede ser zona urbana más lenta o otro tipo de demora. Roundabout casi no aparece (249 filas), así que no le daríamos mucho peso.

---

## 4. Consigna 6 — Machine learning a escala (Spark MLlib)

### 4.1. Planteo

Fuimos por clasificación (opción A). Etiqueta: 1 si `Severity ≥ 3`. La apuesta era que clima, hora e infraestructura ayuden; sumar lat/lng puede subir el score pero también “memorizar” zonas.

Armamos un pipeline en MLlib (clima top-N, imputación, vector, Random Forest). Train/test 80/20 al azar. Al lado corrimos LogReg, una variante con features espaciales, un corte temporal (entrenar hasta 2021, testear 2022+) y entrenamientos al 5–25 % de los datos para ver tiempos.

### 4.2. Resultados

| Modelo | Fit (s) | ROC-AUC | PR-AUC | Acc. | Baseline | Prec+ | Rec+ | F1+ |
|--------|--------:|--------:|-------:|-----:|---------:|------:|-----:|----:|
| RF contextual | 1165 | 0,708 | 0,360 | 0,644 | 0,805 | 0,309 | 0,671 | 0,423 |
| RF ctx+espacial | 1303 | 0,753 | 0,407 | 0,677 | 0,805 | 0,342 | 0,715 | 0,463 |
| LogReg contextual | 154 | 0,684 | 0,336 | 0,620 | 0,805 | 0,291 | 0,662 | 0,404 |
| RF ctx (temporal) | 1051 | 0,579 | 0,076 | 0,642 | 0,936 | 0,081 | 0,445 | 0,137 |
| RF ctx+esp. (temporal) | 1165 | 0,661 | 0,112 | 0,618 | 0,936 | 0,099 | 0,613 | 0,170 |

La accuracy sola engaña: el baseline de “siempre clase mayoritaria” ya está en 0,80. Por eso miramos AUC y, sobre todo con desbalance, PR-AUC y recall/precision de la clase grave. El RF con espacial gana en el split aleatorio. En el temporal el PR-AUC se derrumba: el modelo se apoya en cosas que no se trasladan igual de un período a otro. Eso lo diríamos tal cual en la defensa.

---

## 5. Evaluación experimental de rendimiento

### 5.1. Tabla de Speedup

| Consulta | Pandas (s) | Spark (s) | Speedup | RSS Pandas (MB) | RSS Spark (MB) |
|----------|-----------:|----------:|--------:|----------------:|---------------:|
| C1 | 0,303 | 2,148 | 0,14× | 3217 | 4971 |
| C2 | 11,395 | 4,654 | 2,45× | 6358 | 5026 |
| C4 | 3,217 | 15,463 | 0,21× | 4325 | 5297 |
| C6 | 36,988 | 43,783 | 0,85× | 4659 | 5297 |
| C7 | 3,417 | 13,574 | 0,25× | 3405 | 5288 |
| C7 una pasada | — | 4,841 | — | — | 5417 |

Cargas fuera del Speedup: Spark cache+count ~76 s; Pandas `read_parquet` ~12,5 s; el DataFrame Pandas ronda 2,9 GB en memoria profunda.

### 5.2. Justificación arquitectural

**Lazy evaluation.** En Spark no cronometramos el armado del grafo: el reloj corre cuando hay acción (`.collect`, etc.) dentro de `bench`. Si no hay acción, no hay tiempo comparable.

**Catalyst.** En el `explain` de C1 se ve el camino típico: leer de cache → filtrar → proyectar la hora → agregar → **Exchange**. Ese shuffle es barato de escribir en el plan y caro de pagar con dos núcleos.

**Particionado.** Con poco paralelismo, C1 (casi un value_counts) y C4 (mucho shuffle espacial) le quedan chicos a Spark frente a Pandas que ya tiene todo en RAM. C2, con más trabajo por fila/grupo, es donde Spark se justifica (2,45×). En C7, hacer seis `groupBy` seguidos suma arranques; la variante de una pasada baja de ~13,6 s a ~4,8 s. Mismo resultado, menos “viajes”.

**Tungsten / memoria.** Parquet + cache mantienen el lado Spark en formato columnar; Pandas vive en el heap de CPython. Los dos pelean la misma RAM de Colab. El OOM al leer el CSV completo de 46 columnas es el recordatorio de techo mononodo.

No salimos a decir “Spark siempre gana”. En este hardware gana cuando hay agregación pesada; pierde cuando el overhead manda. Eso es un resultado, no un fallo del experimento.

---

## 6. Conclusiones

Pandas y Spark nos dieron las mismas respuestas en las cinco consultas. Los picos son de tarde (C1), el combo más común es clima bueno y alta visibilidad (C2), los hotspots más fuertes salieron en Bronx, Atlanta, LA y Dallas (C4), I-95 concentra graves (C6) y Junction es el único elemento de infraestructura que sube severidad al estar presente (C7).

En tiempos, Colab con 2 vCPU muestra Speedups de 0,14× a 2,45×. La lectura con lazy evaluation, Catalyst, particiones y Tungsten encaja con esa dispersión. En ML nos quedamos con el RF contextual+espacial para el split aleatorio, sin obsesionarnos con la accuracy, y con la salvedad fuerte del split temporal.

Si siguiéramos, lo natural sería repetir el banco en un cluster con más ejecutores y probar validación por estado para el tema de fuga espacial.

---

## 7. Referencias

[1] Moosavi, S., et al. US Accidents dataset. Kaggle. https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents  

[2] Petrillo et al. “Evaluation of Dataframe Libraries for Data Preparation on a Single Machine.” arXiv:2312.11122, 2024.  

[3] Apache Spark Documentation (SQL / MLlib). https://spark.apache.org/docs/latest/  

[4] Armbrust, M., et al. “Spark SQL: Relational Data Processing in Spark.” SIGMOD, 2015.  

[5] Universidad de Palermo — MIA. Enunciado Proyecto Final Integrador, Big Data (Clase 8).  

[6] McKinney, W. *Python for Data Analysis*. O’Reilly.

---

## Notas de edición (sacar al pasar a Word)

- Mismas secciones que pide el enunciado; solo cambió el tono.  
- Figuras: `c1_horaria.png`, `c2_…`, `c4_…`, `c6_…`, `c7_…`, `benchmark_grupo1.png`, `consigna6_ml.png`.  
- Completar autores + URL.  
- Números: outputs de `grupo1_bigdata_v2_2.ipynb`.
