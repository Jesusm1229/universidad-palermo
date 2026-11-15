# Diccionario de KPI (≥4) — borrador

Cada KPI declara: fórmula, unidad, cohorte, ventana, exclusiones, fuente y faltantes
(contrato mínimo del PDF de Contact Center).

## 1. Volumen por motivo

- **Pregunta:** ¿Por qué nos contactan?
- **Fórmula:** `N(topic = m) / N(contactos iniciados)`
- **Unidad:** contacto
- **Cohorte / ventana:** semana; canal voz+chat; todas las versiones
- **Fuente:** `gold_topic` (evaluación) o predicción del modelo (tablero operativo)
- **Faltantes:** sin texto utilizable → excluidos del numerador; reportar cobertura

## 2. Cobertura de clasificación

- **Pregunta:** ¿Sobre qué % del tráfico tenemos un motivo usable?
- **Fórmula:** `N(label ≠ desconocido ∧ confianza ≥ umbral) / N(iniciados)`
- **Unidad:** contacto
- **Fuente:** salida del clasificador
- **Faltantes:** baja confianza → `desconocido`

## 3. Resolución autónoma

- **Pregunta:** ¿Se resolvió sin humano?
- **Fórmula:** `N(outcome = resolved_autonomous) / N(iniciados)`
- **Unidad:** contacto
- **Evidencia:** campo `outcome` (en producción vendría del CRM; aquí es simulado y declarado)
- **Faltantes:** `unconfirmed` no cuenta como resuelto

## 4. Derivación a humano

- **Pregunta:** ¿Cuánto se escala?
- **Fórmula:** `N(outcome = derived_human) / N(iniciados)`
- **Unidad:** contacto
- **Fuente:** `outcome`

## 5. (Opcional) FCR simulado

- **Fórmula:** `N(resolved ∧ recontact_7d = false) / N(elegibles para FCR)`
- **Ventana de madurez:** 7 días
- **Nota:** no usar la auto-declaración del bot como evidencia
