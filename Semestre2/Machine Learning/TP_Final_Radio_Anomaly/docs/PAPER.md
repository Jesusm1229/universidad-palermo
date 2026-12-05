# Detección de anomalías en segmentos de señales de radio mediante modelos de clasificación supervisada

Jesús Medina  
Universidad de Palermo  
Machine Learning (2026)

## Resumen

Este trabajo estudia la detección de anomalías en segmentos de señales de radio a partir de features estadísticas ya extraídas del segmento. El problema es relevante porque, en escenarios de monitoreo, la mayoría de los segmentos es normal y los eventos anómalos son minoritarios pero importantes. Se utiliza el dataset público `DSRH 2026 Selection Challenge Data`, con 1698 segmentos etiquetados y 425 segmentos sin etiqueta para predicción final. La evaluación se diseña para un escenario desbalanceado, por lo que la métrica principal es F1 sobre la clase anómala, complementada con precision, recall, PR-AUC y ROC-AUC. Se comparan un baseline trivial, una regresión logística balanceada, un Random Forest balanceado y un HistGradientBoosting. El mejor resultado en holdout lo obtiene Random Forest con **F1 = 0.9277**, **precision = 0.9747** y **recall = 0.8851**. La validación cruzada confirma resultados altos y estables, con F1 promedio cercano a 0.90. El análisis muestra que las features más importantes están asociadas a conteos de picos y variaciones derivadas de la señal. Como limitación, el dataset ya provee features agregadas y no la señal cruda completa, por lo que el trabajo se centra en clasificación supervisada sobre atributos precomputados y no en extracción directa de representación desde la forma de onda.

## 1. Introducción

La detección de anomalías busca identificar observaciones infrecuentes o inesperadas que pueden representar fallas, eventos raros o comportamientos de interés. En señales de radio, perder un segmento anómalo puede significar descartar información valiosa o no priorizar a tiempo una revisión humana. El desafío práctico es que los datos suelen estar desbalanceados: si la mayoría de los casos es normal, un clasificador ingenuo puede lograr alta accuracy sin detectar casi ninguna anomalía.

En este contexto, el objetivo del trabajo es construir un detector de anomalías sobre segmentos de radio y responder la siguiente pregunta: **¿se puede detectar de forma confiable cuándo un segmento de señal de radio es anómalo, usando variables estadísticas del segmento, y superar un baseline simple sin perder demasiados casos raros?**

## 2. Dataset

Se utilizó el dataset público `DSRH 2026 Selection Challenge Data` disponible en Kaggle. Cada fila representa un segmento de señal capturado en un canal de radio. El conjunto de entrenamiento contiene **1698** filas y el conjunto de prueba **425**. La variable objetivo es `anomaly`, donde `1` indica segmento anómalo y `0` segmento normal.

El dataset incluye nueve canales distintos y un conjunto de features estadísticas: media, varianza, desvío estándar, curtosis, sesgo, cantidad de picos, cantidad de picos sobre versiones suavizadas o diferenciadas, variables derivadas de gaps y relaciones entre varianza, duración y longitud. La clase positiva representa **20.44%** del entrenamiento, por lo que el problema es claramente desbalanceado.

![Distribución de clases en el conjunto de entrenamiento](../figures/class_distribution.png)

![Tasa de anomalías por canal](../figures/anomaly_rate_by_channel.png)

![Principales correlaciones absolutas con anomaly](../figures/top_correlations.png)

## 3. Materiales y métodos

### 3.1 Preprocesamiento

Se eliminaron del modelado:

- `anomaly`, por ser la variable objetivo.
- `id`, por ser un identificador y no una feature válida.

El campo `channel` se trató como variable categórica y se codificó mediante one-hot encoding. Las variables numéricas se imputaron con la mediana y se estandarizaron cuando el modelo lo requería. No se detectaron faltantes en `train.csv`, pero se mantuvo el pipeline de imputación para dejar el proceso robusto y reproducible.

### 3.2 Modelos evaluados

Se compararon cuatro configuraciones:

1. **DummyClassifier** con estrategia `most_frequent`
2. **LogisticRegression** con `class_weight='balanced'`
3. **RandomForestClassifier** con balanceo por submuestreo y `min_samples_leaf=2`
4. **HistGradientBoostingClassifier**

### 3.3 Protocolo de evaluación

Se utilizó un split holdout estratificado de 75/25 para comparación inicial y una validación cruzada estratificada de 5 folds para comprobar estabilidad. En los modelos probabilísticos se ajustó el umbral de decisión buscando maximizar F1 sobre el conjunto de validación.

Las métricas reportadas fueron:

- **F1-score** sobre la clase anómala (principal)
- precision
- recall
- accuracy
- PR-AUC
- ROC-AUC

La accuracy se reporta solo como contexto, no como criterio principal, porque en un dataset desbalanceado puede resultar engañosa.

## 4. Resultados

### 4.1 Resultados holdout

| Modelo | Threshold | F1 | Precision | Recall | Accuracy | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random Forest balanceado | 0.49 | **0.9277** | **0.9747** | 0.8851 | **0.9718** | 0.9709 | 0.9886 |
| HistGradientBoosting | 0.47 | 0.9167 | 0.9506 | 0.8851 | 0.9671 | 0.9705 | **0.9906** |
| Logistic Regression balanceada | 0.53 | 0.8786 | 0.8837 | 0.8736 | 0.9506 | 0.9224 | 0.9502 |
| Dummy most frequent | 0.05 | 0.0000 | 0.0000 | 0.0000 | 0.7953 | 0.2047 | 0.5000 |

El baseline trivial confirma el problema del desbalance: obtiene casi 80% de accuracy pero no detecta ninguna anomalía. Los modelos supervisados superan claramente ese baseline, y Random Forest logra el mejor equilibrio global.

### 4.2 Validación cruzada

| Modelo | F1 medio | F1 std | Precision media | Recall medio | PR-AUC media | ROC-AUC media |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest balanceado | **0.8930** | 0.0146 | **0.9505** | 0.8443 | **0.9624** | **0.9871** |
| HistGradientBoosting | 0.8839 | 0.0143 | 0.9275 | 0.8472 | 0.9585 | 0.9838 |
| Logistic Regression balanceada | 0.8321 | 0.0182 | 0.7964 | **0.8791** | 0.9224 | 0.9600 |

La validación cruzada muestra que los resultados no dependen de un único split favorable. Random Forest ofrece el mejor F1 promedio, mientras que Logistic Regression conserva el recall más alto, aunque con menor precision.

### 4.3 Interpretación

Las features más importantes del Random Forest fueron:

1. `n_peaks`
2. `diff2_peaks`
3. `smooth10_n_peaks`
4. `diff_peaks`
5. `len`
6. `kurtosis`

Esto sugiere que la estructura de picos y las variaciones locales de la señal son claves para distinguir anomalías. Aunque el campo `channel` presenta tasas de anomalía distintas según el canal, el rendimiento se mantuvo alto incluso sin usarlo, lo que indica que el modelo aprende patrones más allá de esa variable.

## 5. Discusión

Los resultados apoyan la hipótesis inicial: modelos basados en árboles y un ajuste de umbral razonable superan ampliamente a un baseline trivial en un problema desbalanceado. Además, el uso de F1 como métrica principal fue correcto, ya que accuracy por sí sola habría ocultado el fracaso del baseline.

Desde una perspectiva operativa, el sistema puede funcionar como filtro inicial para revisión humana. No reemplaza un experto ni afirma detectar todas las anomalías posibles, pero sí reduce el espacio de búsqueda y prioriza casos sospechosos.

También hubo una decisión metodológica importante: excluir `id` del modelado. En una primera pasada, ese identificador aparecía con importancia artificialmente alta, lo que habría contaminado la interpretación. Este ajuste fue necesario para mantener validez experimental.

## 6. Limitaciones

El trabajo tiene varias limitaciones:

1. El dataset ya viene resumido en features estadísticas; no se trabajó con la señal cruda.
2. No se realizaron búsquedas extensivas de hiperparámetros.
3. El conjunto de prueba no tiene etiquetas públicas, por lo que la evaluación formal se apoyó en holdout y validación cruzada sobre entrenamiento.
4. El problema se abordó como clasificación supervisada, no como anomaly detection puramente no supervisado.

## 7. Conclusiones

Se logró construir un detector de anomalías confiable sobre segmentos de señales de radio usando clasificación supervisada. El mejor modelo fue Random Forest balanceado, con F1 de 0.9277 en holdout y F1 promedio de 0.8930 en validación cruzada. El trabajo muestra que, aun con features estadísticas simples, es posible detectar una proporción alta de anomalías con muy pocos falsos positivos.

Como trabajo futuro, sería valioso explorar:

- modelos no supervisados o semi-supervisados,
- ajuste sistemático de hiperparámetros,
- extracción de features sobre señal cruda,
- y análisis específico por canal o por familia de canales.

## Referencias

1. Kevin Obote. *DSRH 2026 Selection Challenge Data*. Kaggle. <https://www.kaggle.com/datasets/kevinobot3/dsrh-2026-selection-challenge>
2. Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research.
