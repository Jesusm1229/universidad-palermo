---
marp: true
paginate: true
size: 16:9
theme: default
headingDivider: false
style: |
  section { font-size: 28px; }
  h1 { font-size: 40px; }
  h2 { font-size: 34px; }
  table { font-size: 22px; }
  code { font-size: 22px; }
  footer { font-size: 14px; color: #555; }
footer: TP Final · Machine Learning · Jesús Medina · Universidad de Palermo
---

<!-- _paginate: false -->
<!-- _footer: "" -->

# Detección de anomalías en segmentos de radio

**Machine Learning** · Universidad de Palermo  
Prof. Ing. Marcelo Bozunovsky · Jesús Medina

Dataset: DSRH 2026 (Kaggle) · DARA — radioastronomía  
Código: `src/train_models.py`

---

## 1. Dominio — no es radio FM

- Telescopio de **radioastronomía**: escucha el cielo en longitudes de onda de radio
- A veces entra **interferencia (RFI)** o un evento raro
- En observatorio se ve en **espectrogramas** (tiempo × frecuencia)

**Nuestro dato:** ventana 1D → estadísticas (media, picos, …) → **una fila**  
**No** tenemos espectrogramas ni onda cruda

Ejemplos visuales (NRAO, no son el CSV):  
https://www.vla.nrao.edu/astro/RFI/rfi_plots/

---

## 2. Segmento normal vs anómalo

| | Normal `anomaly=0` | Anómalo `anomaly=1` |
|---|---|---|
| Idea | Cielo + instrumento “en calma” | Ventana etiquetada como rara |
| En espectrograma | Ruido suave, sin rayas duras | RFI: rayas horiz. / vert. |
| En el CSV | Pocos picos extremos | Más picos / forma rara |

**Objetivo:** cola corta de revisión humana — no “encontrar galaxias”

~**80%** normal · \(\pi \approx 0{,}204\)

---

## 3. Trampa de accuracy

\[
\mathrm{Acc}=\frac{\mathrm{TP}+\mathrm{TN}}{N}
\]

Regla **“siempre normal”** \(\hat y \equiv 0\):

- Acc ≈ **0,80**
- Recall = **0** · F1 = **0**

Accuracy **miente**. Hay que mirar la clase rara.

---

## 4. Pregunta de investigación

¿Se puede detectar un segmento anómalo a partir **solo** de estadísticas del segmento  
(sin espectrograma ni onda), superar el baseline “siempre normal” / lineal,  
y no perder demasiados casos raros?

→ **¿El resumen tabular alcanza para priorizar mejor que la regla tonta?**

---

## 5. Métricas — P, R, F1

\[
P=\frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FP}}
\quad
R=\frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FN}}
\quad
\mathrm{F1}=\frac{2PR}{P+R}
\]

- **P** = confiabilidad de la alarma  
- **R** = cobertura de anomalías reales  
- **F1** = media armónica (estándar IR/ML; no inventada)

Dummy siempre-normal: Acc≈0,80 y **F1=0** → rankeamos por **F1**

\[
t^\star=\arg\max_t \mathrm{F1}(t)
\]

---

## 6. Álgebra del detector

Cada segmento: \(x\in\mathbb{R}^{d}\)

- Score lineal: \(w^\top x\) (producto interno · CS229)
- Logística: \(p=\sigma(w^\top x)\)
- Pearson: coseno de columnas centradas (**≠ causa**)
- Hiperplano \(w^\top x=t\): **un** corte plano → solo dos lados

Picos **interactúan** → hacen falta **cajas** → **Random Forest**

---

## 7. Random Forest + decisiones

**RF (Breiman):** muchos árboles · bootstrap · subsample de features · voto / \(p\)

| Decisión | Por qué |
|---|---|
| Drop `id` | Leakage (identificador, no física) |
| Pesos de clase | Desbalance \(\pi\approx 0{,}20\) |
| \(t^\star\) por F1 | \(t=0{,}5\) es arbitrario |

Modelos: dummy · logística · RF · HistGB · Isolation Forest (solo normales)

---

## 8. Código vivo

Abrir en pantalla: **`src/train_models.py`**

1. `build_preprocessor` — impute + scale + one-hot  
2. `supervised_registry` / `fit_isolation_forest`  
3. `score_from_scores` — barrido de \(t\), max F1  
4. `main` — split, JSON, submission

Reproducir: `python src/eda.py` · `python src/train_models.py`

---

## 9. Resultados (holdout)

**Random Forest** · \(t^\star=0{,}49\)

| F1 | Precision | Recall |
|---:|---:|---:|
| **0,9277** | **0,9747** | **0,8851** |

Matriz: **TN 336 · FP 2 · FN 10 · TP 77**

CV F1 medio **0,893** · Logística F1 **0,8786**

---

## 10. Isolation Forest como contraste

| Modelo | Rol | F1 (orden) |
|---|---|---|
| Dummy | Trampa de Acc | 0 |
| Logística | Baseline lineal | 0,8786 |
| **RF** | Mejor supervisado | **0,9277** |
| Isolation Forest | Sin usar \(y\) al fit | ≈ **0,47** |

Las etiquetas **sí** aportan. IF bajo no es fracaso: es evidencia.

---

## 11. Conclusión

**Sí:** con features tabulares se priorizan anomalías de forma útil.

Cadena: métrica F1 → higiene `id` → baseline lineal → bosque → contraste IF → \(t^\star\)

**Límites:** features preagregadas · \(N\) modesto · poco tuning · test sin etiqueta

---

<!-- _paginate: false -->
<!-- _footer: "" -->

# Preguntas

Gracias

`docs/PRESENTATION_SCRIPT.md` · `src/train_models.py`  
Papers: `docs/latex/paper_en.pdf` / `paper_es.pdf`
