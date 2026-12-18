# Guion oral — TP anomalías en radio (DSRH)

**Curso:** Machine Learning · Universidad de Palermo  
**Profesor:** Ing. Marcelo Bozunovsky  
**Alumno:** Jesús Medina  
**Duración objetivo:** ~10–11 minutos + preguntas (incluye 1 min código + bloque math del paper)  

English twin: `docs/PRESENTATION_SCRIPT_EN.md`.

Aprendé primero la **tarjeta de números**, después el **guion hablado**, después el **Q&A**. No inventes números.

Métricas congeladas: `data/processed/model_results_no_id.json`, `cv_results_no_id.json`.  
Código: `src/train_models.py`, `src/eda.py`.

---

## Tarjeta de números (memorizar)

| Hecho | Valor |
|---|---|
| Train etiquetado \(N\) | 1698 |
| Test sin etiqueta | 425 |
| Tasa de anomalías \(\pi\) | ≈ 20,4% (1351 normal, 347 anomalía) |
| Canales | 9 (`CADC0872`, …) |
| Dummy accuracy | ≈ 0,80 |
| Dummy F1 / recall | 0 / 0 |
| **RF holdout** umbral \(t^\star\) | **0,49** |
| **RF F1 / P / R** | **0,9277 / 0,9747 / 0,8851** |
| Matriz RF | TN 336, FP 2, FN 10, TP 77 |
| RF CV F1 medio | 0,893 |
| Logística F1 holdout | 0,8786 |
| Isolation Forest F1 | ≈ 0,47 |
| Feature sacada | `id` |
| Features útiles | picos (`n_peaks`, `diff2_peaks`, `smooth10_n_peaks`) |

---

## F1 — qué es, de dónde sale, por qué lo usamos (bloque “genio”)

Decí esto **completo** cuando llegues a métricas. Si te preguntan después, repetí solo el trozo que falte.

### Qué es

**Precision** \(P\) = “de las alarmas que disparé, ¿cuántas eran anomalías de verdad?”

\[
P = \frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FP}}
\]

**Recall** \(R\) = “de todas las anomalías reales, ¿cuántas atrapé?”

\[
R = \frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FN}}
\]

**F1** = media **armónica** de \(P\) y \(R\) (medida \(F\) clásica de recuperación de información, \(\beta=1\); no la inventamos nosotros; scikit-learn la implementa igual):

\[
\mathrm{F1} = \frac{2\,P\,R}{P+R}
\]

La media armónica **castiga** si una de las dos se va a cero. La media aritmética \((P+R)/2\) con \(P=1\), \(R=0\) daría 0,5 y **escondería** “no detecté nada”.

### De dónde vienen las fórmulas (origen — para el profesor)

No las inventó el TP ni sklearn “de la nada”.

1. **Precision y recall** vienen de **recuperación de información** (IR): buscar documentos relevantes.  
   - Precision = de lo que devolví, ¿cuánto era relevante?  
   - Recall = de todo lo relevante que existía, ¿cuánto traje?  
   En clasificación binaria se traduce con la matriz de confusión: relevante ↔ clase positiva (acá `anomaly=1`).

2. **F1 / F-measure** es la **media armónica** de P y R con peso igual (\(\beta=1\)). Es la medida \(F\) clásica de van Rijsbergen / literatura de IR; en ML se llama F1.  
   Forma general: \(F_\beta=(1+\beta^2)PR/(\beta^2 P+R)\). Con \(\beta=1\) queda \(2PR/(P+R)\).

3. **Por qué las usamos acá:** el problema es “marcar la clase rara bien”, no “acertar la mayoría”. Accuracy cuenta TN masivos; P/R/F1 miran la cola de alarmas y las anomalías reales. Sklearn solo **implementa** la definición estándar (`precision_score`, `recall_score`, `f1_score`).

**Frase corta:** *“P, R y F1 son métricas estándar de IR/ML; nosotros las aplicamos a la matriz del holdout.”*

### De dónde salen los números en *nuestro* TP

No vienen del telescopio. Vienen de la **matriz de confusión** en el **holdout** (25% de `train.csv`, estratificado):

- TP = 77, FP = 2, FN = 10  
- \(P = 77/(77+2) = 0{,}9747\)  
- \(R = 77/(77+10) = 0{,}8851\)  
- \(\mathrm{F1} = 2PR/(P+R) = 0{,}9277\)

### Por qué F1 y no accuracy

Con \(\pi \approx 0{,}20\), el predictor constante \(\hat y \equiv 0\) (siempre normal) tiene

\[
\mathrm{Acc} \approx 1-\pi \approx 0{,}80
\]

y **recall = 0**, **F1 = 0**. Accuracy parece buena y el detector es inútil. Por eso **rankeamos modelos y elegimos el umbral \(t^\star\)** maximizando F1 en validación.

---

## Guion hablado (aprender de memoria)

### 1. Apertura — qué es el dominio (~45 s)

Buenas. Este trabajo es **detección supervisada de anomalías** en segmentos de señal de radio, con **desbalance de clases**.

**No es radio FM de música.** El dataset público es el **DSRH 2026** de Kaggle, armado con **DARA — Development in Africa with Radio Astronomy**. En radioastronomía un telescopio graba voltajes en el tiempo; a veces hay **interferencia (RFI)** o un evento raro. Eso en un observatorio se ve en **espectrogramas** / *waterfall* (tiempo × frecuencia).

**Importante:** nosotros **no** tenemos espectrogramas ni la onda cruda. Cada fila de `train.csv` es una **ventana** (un recorte corto de un canal) ya comprimida a **estadísticas**: media, varianza, curtosis, conteos de picos, etc. Una ventana = una fila.

**Referencias visuales (para slide o demo en navegador — NO son el dataset):**
- VLA / NRAO, plots de RFI: https://www.vla.nrao.edu/astro/RFI/rfi_plots/
- Green Bank / NRAO, archivo de RFI: https://www.gb.nrao.edu/IPG/rfiarchivepage.orig.html  
Decí: *“Así se ve la interferencia en un observatorio; nosotros solo clasificamos el resumen tabular.”*

### 2. Problema que resolvemos (~70–80 s)

Primero, **qué es un segmento bueno y uno anómalo** en este TP:

- **Segmento bueno / normal** (`anomaly = 0`): la ventana se comporta como el cielo + el instrumento “en calma” — ruido suave, sin brotes raros. En un espectrograma de observatorio se vería parejo, sin rayas duras. En nuestro CSV eso queda como pocos picos extremos y etiqueta 0.
- **Segmento anómalo** (`anomaly = 1`): alguien etiquetó esa ventana como **rara**. En la práctica suele ser **interferencia de radiofrecuencia (RFI)** — TV, celular, satélite, chispa, radar — o un evento atípico del canal. En espectrograma: rayas **horizontales** (transmisor persistente) o **verticales** (chute corto). En nuestro CSV: más picos / forma rara en las estadísticas, etiqueta 1.

**No** estamos “encontrando galaxias”. Estamos **priorizando revisión**: marcar ventanas dudosas para un humano.

Casi todo es normal (~**80%**; \(\pi \approx 0{,}204\)). Un operador no puede mirar las **1698** ventanas una por una.

**Accuracy** = fracción de predicciones correctas:

\[
\mathrm{Acc} = \frac{\mathrm{TP}+\mathrm{TN}}{\mathrm{TP}+\mathrm{TN}+\mathrm{FP}+\mathrm{FN}}
\]

La **regla “siempre normal”** (dummy \(\hat y \equiv 0\)): nunca alarmás. Como ~80% de las filas son normales, Acc ≈ **0,80**, pero **recall = 0** y **F1 = 0**: no atrapás **ninguna** anomalía. Accuracy **miente**; el detector es inútil.

Lo que quiero entregar es una **cola corta de revisión**: pocas falsas alarmas (precision alta) y no perder demasiados casos raros (recall decente). Por eso rankeamos con **F1**, no con accuracy.

### 3. Pregunta de investigación (~30–35 s)

Con eso en mente, la pregunta es:

*¿Se puede detectar de forma confiable un segmento anómalo — frente a uno normal — a partir solo de variables estadísticas del segmento (sin espectrograma ni onda cruda), superar el baseline “siempre normal” / un modelo lineal simple, y no perder demasiados casos raros?*

En una frase: **¿el resumen tabular alcanza para priorizar anomalías mejor que la regla tonta?**

### 4. Datos y pipeline (~40 s)

**1698** filas etiquetadas, **425** de test sin etiqueta, **9** canales (`CADC…`).  
Sacamos **`id`** (leakage). One-hot de `channel`, estandarización numérica. Split estratificado 75/25, CV de 5 folds. Modelos: dummy, logística \(p=\sigma(w^\top x)\), Random Forest, HistGradientBoosting, Isolation Forest solo en normales.

### 4b. Mostrar código (~60–75 s)  ★ abrí este archivo en pantalla

**Archivo a mostrar:** `src/train_models.py`  
(Ese es el experimento. El paper resume; **este archivo es lo reproducible**.)

Opcional, 10 s: `src/eda.py` — “de acá salieron las figuras de EDA”.  
**No** muestres `export_paper_pdf.py` ni los notebooks.

**Qué decir mientras scrolleás (en este orden):**

1. **`build_preprocessor`** — “Acá: imputación, `StandardScaler` en numéricas y one-hot de `channel`. Todo dentro del pipeline para no filtrar info al holdout.”
2. **`supervised_registry` + `fit_isolation_forest`** — “Dummy, logística balanceada, Random Forest, HistGradientBoosting; Isolation Forest se ajusta **solo en filas normales**.”
3. **`score_from_scores` / `anomaly_scores`** — “Barrido de umbral \(t\in\{0{,}05,\ldots,0{,}95\}\) y me quedo con el que **maximiza F1**. Para Isolation Forest invierto el `decision_function`.”
4. **`main`** — “Leo `data/raw/train.csv` y `test.csv`, dropeo `id`, split 75/25, escribo métricas en `data/processed/*_no_id.json`, reentreno el mejor modelo en todo el train y exporto `data/predictions/submission_*.csv`.”

**Frase de cierre del código:**  
*“Si quieren reproducir el paper: `python src/eda.py` y `python src/train_models.py`.”*

### 5. Métricas — F1 con ecuación (~90 s)  ★ bloque clave

Acá uso la métrica estándar de clasificación desbalanceada.

Definimos:

\[
P = \frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FP}},\qquad
R = \frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FN}},\qquad
\mathrm{F1} = \frac{2PR}{P+R}.
\]

\(P\) = confiabilidad de la alarma. \(R\) = cobertura de anomalías reales. F1 = media armónica: si una se cae, F1 se cae.

El dummy siempre-normal: Acc≈0,80 y **F1=0**. Por eso **no** rankeo por accuracy. El umbral \(t=0{,}5\) es arbitrario: elijo

\[
t^\star = \arg\max_t \mathrm{F1}(t)
\]

en validación. Para el bosque, \(t^\star=0{,}49\).

### 6. Matemática del paper (~90–110 s)  ★ álgebra CS229 + decisión

Decí esto como el paper (Sección “Álgebra lineal…” + “Métricas…”). Si el tiempo aprieta, saltá a la frase de cierre al final del bloque.

**6a. Un segmento es un vector**

Tras sacar `id` y hacer one-hot de `channel`, cada fila es

\[
x\in\mathbb{R}^{d},\qquad x=(x_1,\ldots,x_d)^\top.
\]

Las coordenadas son estadísticas (media, picos, curtosis, …) + dummies de canal.  
El train es la **matriz de diseño** \(X\in\mathbb{R}^{N\times d}\) (\(N=1698\)) y etiquetas \(y\in\{0,1\}^N\).  
Un score lineal es el producto matriz–vector \(Xw\) (o el escalar \(w^\top x\) por fila): **producto interno** entre pesos y el segmento. Eso es el lenguaje de Kolter / CS229, no magia del código.

**6b. Pearson = coseno de columnas centradas**

Producto interno y norma \(\ell_2\):

\[
\langle u,v\rangle = u^\top v,\qquad \|u\|_2=\sqrt{u^\top u}.
\]

Si \(\tilde u,\tilde v\) son columnas centradas (media restada),

\[
\mathrm{corr}(u,v)=\frac{\tilde u^\top\tilde v}{\|\tilde u\|_2\,\|\tilde v\|_2}.
\]

“Top correlaciones con `anomaly`” = ordenar features por **alineación** de vectores en \(\mathbb{R}^{N}\). **Corr ≠ causa.**

**6c. Estandarización**

\[
z_j=\frac{x_j-\mu_j}{\sigma_j}
\]

con \((\mu_j,\sigma_j)\) solo de train (dentro del pipeline). Sin eso, una feature de escala grande dominaría \(w^\top x\) en la logística aunque aporte poco a la etiqueta. Los árboles casi no lo necesitan; igual unificamos el preproceso.

**6d. Logística = sigmoid de un producto interno**

\[
p_w(x)=\sigma(w^\top x),\qquad \sigma(t)=\frac{1}{1+e^{-t}}.
\]

Ajustamos \(w\) con pérdida de cross-entropy **ponderada** (clases desbalanceadas) + ridge \(\|w\|_2^2\).  
**No** es regresión lineal: el target es binario; la salida es una **probabilidad**.

**6e. Qué es un Random Forest (Breiman)**

Un **árbol de decisión** parte \(\mathbb{R}^{d}\) con cortes axis-aligned (“si `n_peaks` > …”) hasta cajas donde predice 0/1 (o una probabilidad). Un solo árbol **memoriza** ruido con facilidad.

**Random Forest** (Breiman, 2001) = **muchos** árboles + promedio/voto:

1. Cada árbol se entrena en un **bootstrap** (muestra con reemplazo del train).  
2. En cada split solo mira un **subconjunto aleatorio de features** (bagging + feature subsample).  
3. La predicción final es el **voto** (o el promedio de \(p\) de los árboles). En sklearn: `predict_proba` = fracción de árboles / promedio de probabilidades → nuestro score \(s(x)\).

En este TP: `RandomForestClassifier(n_estimators=400, class_weight="balanced_subsample", …)`.  
Los pesos ayudan con el desbalance; el umbral \(t^\star\) lo elegimos después por F1.

**Por qué acá:** los picos **interactúan**; un bosque aproxima regiones no lineales que un solo hiperplano \(w^\top x=t\) no corta bien. Por eso el RF supera a la logística (F1 0,9277 vs 0,8786).

**6f. Por qué un score lineal no alcanza — hiperplano, \(\mathbb{R}^{d}\), IF**  
(Paper § “Why a linear score is not enough here”. Decí esto si preguntan geometría.)

**Qué es \(\mathbb{R}^{d}\):** el espacio de features. Cada segmento es un punto \(x\) con \(d\) coordenadas (medias, picos, dummies de canal, …).  
- \(d=2\) → plano (hoja de papel)  
- \(d=3\) → espacio 3D  
- acá \(d\) es grande → misma idea, más ejes  

**Qué es un hiperplano:** un corte “plano” de dimensión \(d-1\).  
- en \(\mathbb{R}^{2}\) es una **recta**  
- en \(\mathbb{R}^{3}\) es un **plano**  
- en \(\mathbb{R}^{d}\) es una pared plana de dimensión \(d-1\)

**La ecuación** \(\{x : w^\top x = t\}\) significa:

\[
w_1 x_1 + w_2 x_2 + \cdots + w_d x_d = t
\]

\(w\) = pesos, \(x\) = features del segmento, \(t\) = umbral del corte.  
La logística usa exactamente ese score \(w^\top x\) (después sigmoid): decidir es “¿de qué **lado** del hiperplano estás?” → solo **dos** regiones.

**Por qué “corta \(\mathbb{R}^{d}\) una sola vez”:** una sola ecuación lineal = **una** pared plana. En 2D, una recta parte el papel en izquierda/derecha; **no** puede dibujar un rectángulo ni “picos altos Y diff altos pero no este canal”.  
Las regiones útiles acá son **cajas y uniones de cajas** (interacciones de picos crudos, suavizados, diferencias). Eso pide **muchos** cortes axis-aligned → árboles / Random Forest. Boosting = suma de árboles chicos.

**Isolation Forest:** también particiona \(\mathbb{R}^{d}\) con cortes aleatorios, pero **no usa \(y\)** al entrenar: solo mide qué tan fácil se aísla un punto de la nube normal.

**Cadena del paper:** logística = baseline transparente de producto interno; IF = geometría sin etiquetas; **RF supervisado rankea** porque, con labels, el problema es **no lineal en \(x\)** y label-aware.

**Frase lista:** *“\(x\) vive en \(\mathbb{R}^{d}\). El hiperplano \(w^\top x=t\) es un solo corte plano — solo dos lados. Los picos interactúan; hace falta cajas; por eso el bosque gana al score lineal.”*

**6g. Umbral como parte del clasificador**

Score \(s(x)\in[0,1]\); predicción \(\hat y=\mathbf{1}\{s(x)\ge t\}\).  
\(t=0{,}5\) es arbitrario con desbalance. Elegimos

\[
t^\star=\arg\max_{t\in\{0{,}05,\ldots,0{,}95\}}\mathrm{F1}(t)
\]

en validación (para RF: \(t^\star=0{,}49\)).

**Frase de cierre del bloque math:**  
*“Todo el detector es álgebra + umbral: vector \(x\), score lineal o Random Forest, y \(t^\star\) por F1. El código solo implementa eso.”*

### 7. Resultados (~50 s)

Holdout, Random Forest, \(t=0{,}49\): **F1 0,9277**, precision **0,9747**, recall **0,8851**.  
Matriz: **TN 336, FP 2, FN 10, TP 77** → cola corta, pocos misses.  
CV media F1 **0,893**.  
Logística F1 **0,8786** (baseline lineal sólido).  
Isolation Forest F1 **≈0,47**: las etiquetas **sí** aportan; el no supervisado pierde. Eso es un resultado, no un fracaso.

### 8. Conclusión (~40 s)

**Entendimos:** el dataset es resumen tabular de ventanas de canal (estilo radioastronomía / RFI), no espectrogramas ni audio. Accuracy miente; F1 no. El `id` no es física.

**Conclusión:** con estas features **sí** se priorizan anomalías de forma útil. El Random Forest con pesos y umbral por F1 es el mejor compromiso medido. El aporte de clase es la **cadena de decisiones**: métrica, higiene de leakage, baseline lineal, modelo no lineal, contraste no supervisado, y el umbral como parte del clasificador.

Límites: features preagregadas, \(N\) modesto, sin búsqueda grande de hiperparámetros, test público sin etiquetas.

Quedo a disposición para preguntas.

---

## Diapositivas

Deck listo (Marp, español): `docs/slides/PRESENTACION_ES.md`  
Abrir con extensión Marp / `npx @marp-team/marp-cli docs/slides/PRESENTACION_ES.md --pdf`

### Outline

1. Dominio: radioastronomía / RFI; links NRAO (espectrogramas de ejemplo)  
2. Segmento normal vs anómalo + accuracy / regla “siempre normal”  
3. Pregunta de investigación (tabular vs baseline tonto)  
4. **Ecuaciones \(P\), \(R\), F1** + dummy Acc≈0,80  
5. **Álgebra + RF:** \(x\in\mathbb{R}^d\), \(w^\top x\), Pearson, logística, **qué es Random Forest**, \(t^\star\)  
6. Decisiones: drop `id`, pesos, \(t^\star\)  
7. **Código vivo:** `src/train_models.py`  
8. Tabla de resultados + matriz de confusión  
9. Isolation Forest como contraste  
10. Conclusión + límites  
11. Preguntas  

## Mapa rápido del código (por si pregunta “¿dónde está X?”)

| Qué busca | Dónde está |
|---|---|
| Entrenamiento completo | `src/train_models.py` → `main` |
| Preprocesado | `build_preprocessor` |
| Lista de modelos supervisados | `supervised_registry` |
| Isolation Forest (solo normales) | `fit_isolation_forest` |
| Búsqueda de umbral por F1 | `score_from_scores` |
| Figuras EDA | `src/eda.py` |
| Métricas congeladas | `data/processed/model_results_no_id.json` |
| Predicciones test | `data/predictions/submission_*.csv` |

---

## Q&A de defensa

| Si pregunta… | Decís… |
|---|---|
| ¿Radio de música? | No. Proxy de radioastronomía / DSRH–DARA. Ventanas de canal. |
| ¿Espectrogramas? | En observatorio la RFI se ve en espectrogramas; **nuestro** dato es la serie temporal ya resumida a columnas. |
| ¿Qué es una ventana? | Un recorte corto de un canal = una fila. `duration` está entre 35 y 1335; **no** publicaron la unidad en segundos. |
| ¿Qué es F1? | Media armónica de precision y recall: \(2PR/(P+R)\). Definición estándar, no inventada. |
| ¿Qué es P y R? | \(P=\mathrm{TP}/(\mathrm{TP}+\mathrm{FP})\); \(R=\mathrm{TP}/(\mathrm{TP}+\mathrm{FN})\). |
| ¿De dónde sale la ecuación? | Literatura de IR / ML (F-measure); sklearn la calcula; nosotros plug-in TP, FP, FN del holdout. |
| ¿Por qué no deep learning? | ~20 escalares, no waveforms; \(N\) chico. |
| ¿Regresión lineal? | Target binario → **logística** \(p=\sigma(w^\top x)\), no regresión lineal. |
| ¿Qué es \(w^\top x\)? | Producto interno: score lineal del segmento \(x\) con pesos \(w\). |
| ¿Pearson en el paper? | Coseno de columnas centradas: \(\tilde u^\top\tilde v/(\|\tilde u\|_2\|\tilde v\|_2)\). |
| ¿Por qué estandarizar? | Sin \(z_j=(x_j-\mu_j)/\sigma_j\), escala cruda domina la logística. |
| ¿Qué es Random Forest? | Ensemble de árboles (Breiman): bootstrap + subsample de features; voto/promedio de \(p\). |
| ¿Por qué RF y no solo logística? | Interacciones de picos; un hiperplano no alcanza; RF F1 0,9277 > log 0,8786. |
| ¿Qué es \(\mathbb{R}^{d}\)? | Espacio de features: cada segmento es un punto con \(d\) coordenadas. |
| ¿Qué es un hiperplano? | Corte plano \(\{x:w^\top x=t\}\); en 2D es una recta; solo dos lados. |
| ¿Por qué no basta un hiperplano? | Una ecuación lineal corta una sola vez; picos interactúan → cajas; RF particiona. |
| ¿De dónde salen P, R, F1? | IR / F-measure estándar; sklearn las implementa; nosotros las aplicamos a la matriz. |
| ¿Clustering? | Ignora etiquetas. El contraste no supervisado es Isolation Forest (F1≈0,47). |
| ¿Por qué sacar `id`? | Leakage: identificador, no medición. |
| ¿Memorización? | Sin `id`; CV≈holdout; CV sin `channel` sigue alto. |
| ¿Corr = causa? | No. Asociación en la muestra (alineación de vectores). |
| ¿Dónde está el código? | `src/train_models.py`. EDA en `src/eda.py`. |
| ¿Cómo lo corro? | `python src/eda.py` y `python src/train_models.py`. |

Más largo: `docs/DEFENSE_QA.md`.  
Papers: `docs/latex/paper_en.pdf` (principal), `docs/latex/paper_es.pdf`.

---

## Cómo ensayar

1. Tarjeta de números en voz alta hasta que salga sola.  
2. Bloque **F1 + ecuaciones** dos veces.  
3. Bloque **§6 matemática del paper** (6a→6g, incluye qué es RF) una vez con timer.  
4. Guion completo con timer (~10 min).  
5. Autochequeo oral: sección **Preguntas de comprensión** (sin mirar respuestas).  
6. Que alguien dispare el Q&A al azar.  
7. Si te trabás: decí **trampa del dummy** → **ecuación F1** → **matriz FP=2, FN=10, TP=77** → **\(w^\top x\) + hiperplano**.

---

## Preguntas de comprensión (ensayo oral — sin clave)

Respondé en voz alta. Si te trabás, volvé al guion o a la tarjeta de números. **No** hay respuestas acá a propósito.

### Dominio

1. ¿Esto es radio FM de música? ¿Qué son DSRH y DARA en este trabajo?
2. ¿Qué es una fila de `train.csv`? ¿Qué significa `anomaly = 1`?
3. ¿Tenés espectrogramas u onda cruda? ¿Qué tenés realmente por fila?

### Problema y métrica

4. ¿Por qué ~80% de accuracy es una trampa acá?
5. Definí precision, recall y F1 en una frase cada una (y las fórmulas).
6. ¿Por qué media armónica y no aritmética?
7. Con la matriz RF (TP=77, FP=2, FN=10), calculá P, R y F1 sin mirar la tarjeta.
8. ¿Por qué elegís \(t^\star\) maximizando F1 en vez de usar 0,5?

### Datos y método

9. ¿Tamaño de train, tamaño de test, tasa de anomalías, cantidad de canales?
10. ¿Por qué sacamos `id`?
11. ¿Qué hace el preprocesado dentro del pipeline (`build_preprocessor`)?
12. ¿Cuáles modelos son supervisados? ¿En qué se diferencia Isolation Forest (ajuste solo en normales)?
13. ¿Qué hace `score_from_scores` con el barrido de umbral?

### Resultados (números que tenés que poseer)

14. RF holdout: \(t^\star\), F1, P, R, matriz de confusión.
15. ¿F1 del dummy? ¿de logística? ¿de Isolation Forest? ¿Qué demuestra el gap del IF?
16. Nombrá 2–3 features útiles (familia de picos).

### Matemática del paper

17. ¿Qué es \(x\in\mathbb{R}^{d}\) y qué es \(w^\top x\)?
18. ¿Por qué Pearson es un coseno? ¿Implica causa?
19. ¿Para qué estandarizás antes de la logística?
20. ¿Por qué un solo hiperplano no alcanza y el bosque sí?

### Mapa de código (si preguntan “¿dónde?”)

21. ¿Dónde está el entrenamiento, la búsqueda de umbral, el fit del IF, las métricas congeladas, y cómo se reproduce?
