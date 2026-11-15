# Comparación de líneas (por qué elegimos la 1)

| # | Línea | Encaje con Clase 3 | Riesgo principal | Veredicto |
|---|---|---|---|---|
| **1** | **Chatbots / contact center + KPI** | PDF completo de métricas; ejemplo oficial de propuesta | Inventar/conseguir corpus de chats | **Elegida** |
| 2 | Redes sociales | Menos material de cátedra | Acceso API, bots, sesgo de muestreo | Descartada por ahora |
| 3 | Corpus periodístico / encuestas | Continuación natural de Clase 1 (Plan Sombra) | Escala: hace falta más de 1 noticia | **Plan B** |
| 4 | Fine-tuning | Solo si hay experiencia previa | Cómputo / sobreajuste | No |
| 5 | Educación / evaluación automática | Datos sensibles | Autorización o sintéticos + rúbrica docente | Posible dúo futuro |
| 6 | Corrector académico | Claro baseline reglas | Scope de tipos de error | Viable pero menos “producto KPI” |
| 7 | RAG + IR | Clase 7 del cronograma | Corpus + juicios de relevancia | Bueno si preferís retrieval |

## Plan B (si la cátedra rechaza el sintético)

**Línea 3 — Corpus periodístico:** ampliar el análisis de Clase 1 a un corpus de notas (p. ej. noticias locales / scrapes con licencia) y una tarea central: **extracción de posturas/actores** o **clasificación de tipo de demanda** (compromiso / demanda / hecho), con baseline regex vs clasificador y salidas estructuradas trazables.
