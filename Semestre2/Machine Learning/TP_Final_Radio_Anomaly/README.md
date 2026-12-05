# TP Final — Detección de anomalías en señales de radio

Machine Learning · Prof. Ing. Marcelo Bozunovsky · Universidad de Palermo

**Problema:** detectar segmentos anómalos en señales de radio para priorizar revisión humana.  
**Dataset:** [DSRH 2026 Selection Challenge Data](https://www.kaggle.com/datasets/kevinobot3/dsrh-2026-selection-challenge)

## Estructura

```text
TP_Final_Radio_Anomaly/
├── data/          # raw / processed
├── docs/          # PLAN.md + paper
├── figures/       # plots for the paper
├── notebooks/     # EDA and experiments
└── src/           # reusable code
```

Plan de trabajo: [`docs/PLAN.md`](docs/PLAN.md)

## Estado actual

- Dataset descargado en `data/raw/`
- EDA resumido en `docs/DATASET_SUMMARY.md`
- Scripts reproducibles en `src/eda.py` y `src/train_models.py`
- Figuras generadas en `figures/`
- Resultados de modelos en `data/processed/`
- Paper en `docs/PAPER.md` y PDF final en `docs/PAPER.pdf`
- Predicción de prueba en `data/predictions/submission_rf_threshold_049_no_id.csv`

## Ejecución rápida

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python src/eda.py
.venv/bin/python src/train_models.py
.venv/bin/python src/export_paper_pdf.py
```

`export_paper_pdf.py` usa `pandoc` + `wkhtmltopdf` instalados en `~/.local/bin`.
