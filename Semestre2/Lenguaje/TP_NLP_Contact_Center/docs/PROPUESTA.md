# Propuesta de tema — TP NLP (UP 2026)

**Formulario:** https://forms.gle/2qvU3mEoU7vo8Jvx6  
**Fecha límite de propuesta:** 17/11/2026 · 23:59 (AR)  
**Entrega final:** 8/12/2026

> Completar en el formulario: nombre, legajo y correo de cada integrante.
> Una respuesta por trabajo.

---

## Identificación

| Campo | Valor |
|---|---|
| Integrante(s) | *(completar)* |
| Legajo(s) | *(completar)* |
| Correo(s) | *(completar)* |
| Individual / dúo | *(completar)* |

---

## Problema

| Campo | Valor |
|---|---|
| **Línea temática** | **1. Conversaciones de chatbots de voz y dashboard de KPI** |
| **Modalidad** | **A. Implementación** (código + métricas reproducibles) |
| **Pregunta verificable** | ¿Podemos clasificar el **motivo de contacto** en transcripciones de soporte en español (taxonomía acotada) con calidad suficiente para un tablero gerencial, y qué aporta un clasificador frente a un baseline de reglas? |
| **Usuarios** | Supervisor de contact center / producto del agente conversacional |
| **Entradas** | Transcripciones anonimizadas (turnos de cliente + agente), metadatos de contacto (fecha, canal, versión, resultado) |
| **Salidas** | Motivo predicho + confianza; KPI del dashboard; ejemplos auditables |
| **Criterio de éxito** | Macro-F1 ≥ baseline en test reservado **y** al menos 4 KPI con fórmula, denominador, fuente y faltantes documentados |

### Alcance (delimitado)

- Un dominio ficticio pero realista: **operadora de servicios** (facturación, cambios de plan, soporte técnico, otros).
- Idioma: **español** (variedad rioplatense / neutro latinoamericano).
- Unidad de análisis: **conversación** (agregando turnos del cliente).
- **No** medimos WER de ASR ni latencia de tools (no hay audio/trazas reales); si faltan, se declara en el diccionario de KPI.
- Resolución / FCR solo como KPI **con evidencia simulada explícita** (campo de resultado de negocio), no como “lo que dijo el bot”.

---

## Datos y método

### Corpus previsto

| Aspecto | Plan |
|---|---|
| Origen | Corpus **sintético** etiquetado + (opcional) muestra pública de chats de soporte en español si se encuentra con licencia usable |
| Tamaño objetivo | ~400–800 conversaciones; ≥80 anotadas a mano para evaluación |
| Unidad | Conversación / contacto |
| Licencia | Datos sintéticos propios; documentar cualquier fuente externa |
| Anonimización | Sin PII real; IDs sintéticos (`c-014`, etc.) |

Taxonomía inicial (ajustable tras muestreo):

1. `facturacion`
2. `cambios_de_plan`
3. `soporte_tecnico`
4. `otros`

### Baseline

Reglas / palabras clave + heurísticas por taxonomía (patrones tipo “factura”, “débito”, “cambiar plan”, “no anda el wifi”).

### Alternativa

Clasificador de texto: **TF-IDF + Logistic Regression** o **modelo preentrenado en español** (p. ej. `dccuchile/bert-base-spanish-wwm-cased` / equivalente liviano), según recursos.

### Recursos

Python, scikit-learn, (opcional) Hugging Face Transformers, Streamlit o HTML/Plotly para el dashboard. Sin costo de API obligatorio.

---

## Evaluación

| Elemento | Definición |
|---|---|
| Referencia | Muestra anotada (motivo principal por conversación) |
| Métricas NLP | Macro-F1, F1 por clase, matriz de confusión |
| Partición | Por `conversation_id` (evitar filtración de turnos del mismo contacto) |
| Análisis | ≥5 errores / casos límite comentados |
| KPI dashboard (≥4) | Ver diccionario abajo |

### Diccionario de KPI (borrador)

| KPI | Fórmula | Unidad | Fuente | Faltantes |
|---|---|---|---|---|
| Volumen por motivo | contactos con motivo *m* / contactos iniciados | contacto | predicción + gold en muestra | conversaciones vacías / sin texto |
| Cobertura de clasificación | contactos con label ≠ `desconocido` / iniciados | contacto | modelo | baja confianza |
| Resolución autónoma (simulada) | resueltos_autonomos / iniciados | contacto | campo `outcome` | sin evidencia → “no confirmada” |
| Derivación a humano | derivados / iniciados | contacto | campo `outcome` | — |
| (Extra) Sentimiento cliente | % negativo en muestra analizable | conversación | léxico / modelo liviano | turnos sin habla de cliente |

Comparar siempre **mismo test** baseline vs alternativa.

---

## Dudas pendientes (para la cátedra)

1. ¿El corpus 100 % sintético (con taxonomía y resultado de negocio inventados pero consistentes) es aceptable si documentamos el generador y la rúbrica de anotación?
2. ¿El dashboard puede ser Streamlit local / HTML estático, o se espera despliegue en la nube?
3. ¿Conviene acotar a **solo clasificación de motivo + 4 KPI**, o sumar extracción de entidades (monto, nº de cuenta) como extensión?

---

## Por qué esta línea (y no otra)

La Clase 3 dedica un PDF completo a métricas gerenciales vs técnicas de contact center. El ejemplo oficial de propuesta delimitada es exactamente clasificación de motivo en soporte en español. Encaja con Modalidad A, tiene baseline/alternativa claros y producto obligatorio (dashboard ≥4 KPI).
