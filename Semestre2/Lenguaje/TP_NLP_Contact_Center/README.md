# TP NLP — Motivo de contacto + dashboard de KPI

Universidad de Palermo · Procesamiento del Lenguaje Natural (2026)

**Línea temática:** 1 · Chatbots de voz / contact center y dashboard de KPI  
**Modalidad:** A · Implementación  
**Pregunta:** ¿Podemos clasificar el motivo de contacto en transcripciones de soporte en español y usarlo en un tablero gerencial, mejorando un baseline de reglas?

## Fechas

| Hito | Fecha |
|---|---|
| Propuesta (formulario) | 17/11/2026 23:59 AR |
| Entrega final | 8/12/2026 |
| Defensa | A comunicar por la cátedra |

Formulario: https://forms.gle/2qvU3mEoU7vo8Jvx6

## Estructura

```
TP_NLP_Contact_Center/
├── README.md
├── docs/
│   ├── PROPUESTA.md          # Texto listo para el formulario
│   ├── CRONOGRAMA.md
│   └── ALTERNATIVAS.md       # Otras líneas descartadas / plan B
├── data/
│   ├── raw/                  # Transcripciones crudas
│   ├── processed/            # Features / splits
│   └── annotations/          # Gold labels
├── src/                      # Pipeline (limpieza, baseline, modelo, KPI)
├── notebooks/                # Exploración y evaluación
├── dashboard/                # Tablero (≥4 KPI)
├── results/                  # Métricas, matrices, predicciones
└── reports/                  # Informe final
```

## Producto mínimo (Modalidad A)

1. Corpus documentado (sintético y/o público) + muestra anotada.
2. Baseline de reglas vs clasificador.
3. Macro-F1 + matriz de confusión + ≥5 errores comentados.
4. Dashboard con ≥4 KPI (fórmula, denominador, fuente, faltantes).
5. README reproducible + informe + declaración de uso de IA.

## Cómo arrancar (próximos pasos)

1. Completar identificación en `docs/PROPUESTA.md` y enviar el formulario.
2. Esperar aceptación por correo de la cátedra.
3. Generar / reunir corpus y anotar la muestra gold.
4. Implementar baseline → alternativa → evaluación → dashboard.

## Material de la cátedra (Clase 3)

- Presentación del TP y líneas temáticas
- Enunciado completo TP NLP 2026
- Contact Center · métricas gerenciales y performance del agente
