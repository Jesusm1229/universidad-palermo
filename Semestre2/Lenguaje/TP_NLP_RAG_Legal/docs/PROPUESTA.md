# Propuesta de tema — TP NLP (UP 2026)

**Formulario:** https://forms.gle/2qvU3mEoU7vo8Jvx6  
**Fecha límite de propuesta:** 17/11/2026 · 23:59 (AR)  
**Entrega final:** 8/12/2026

> Jesús completa legajo y envía el formulario. Este archivo es el texto de respaldo.

---

## Identificación

| Campo | Valor |
|---|---|
| Integrante | Jesús Medina |
| Correo | jesusmedina1229@gmail.com |
| Legajo | *(completar en el formulario)* |
| Modalidad de equipo | Individual |

---

## Problema

| Campo | Valor |
|---|---|
| **Línea temática** | **7. Sistema RAG y evaluación de recuperación** |
| **Modalidad** | **A. Implementación** |
| **Pregunta verificable** | ¿BM25 o recuperación densa recupera mejor artículos relevantes para preguntas ciudadanas en español sobre un corpus legal acotado (Ley 24.240 y su reglamentación)? |
| **Usuarios** | Ciudadanos / estudiantes que buscan el artículo aplicable, no un abogado sustituto |
| **Entradas** | Pregunta en lenguaje natural |
| **Salidas** | Top-k artículos con score, norma, número de artículo y enlace a fuente oficial |
| **Criterio de éxito** | Tabla Recall@k y MRR (k∈{1,3,5,10}) comparando BM25 vs dense sobre el mismo set de consultas anotadas; buscador local reproducible |

### Alcance

- Corpus indexado para evaluación: **Ley 24.240** (texto actualizado InfoLEG) + **Decreto 1798/94**.
- **Glosario propio:** ayuda para **reformular consultas** (variante aparte `BM25 + glosario`); **no** forma parte del índice de evaluación principal.
- Unidad recuperada / de evaluación: **artículo**.
- Idioma: español (Argentina).
- Hosting: **local** (Streamlit). Sin cloud obligatorio.
- Disclaimer: no es asesoramiento jurídico.

---

## Datos y método

| Aspecto | Plan |
|---|---|
| Origen | InfoLEG / argentina.gob.ar (público) |
| Baseline | BM25 sobre artículos |
| Alternativa | Embeddings densos (`sentence-transformers`) + similitud coseno |
| Plus (si hay tiempo) | Fusión RRF (inspirada en NirDiamant/RAG_Techniques · fusion_retrieval) |
| Técnicas de referencia | [NirDiamant/RAG_Techniques](https://github.com/NirDiamant/RAG_Techniques): simple_rag, contextual headers, fusion_retrieval, reliable_rag |

---

## Evaluación

- ~30 consultas **con respuesta** en español + ~5 **sin respuesta** (análisis aparte).
- Tipos de consulta: lenguaje cotidiano, búsqueda por número de artículo, multi-artículo relevante, definicionales.
- Qrels: relevancia binaria **artículo–consulta** + **rationale** (por qué ese/esos artículos).
- Métricas: **Recall@k** y **MRR@10** (mismo corte k∈{1,3,5,10}).
- Métodos: BM25 · dense · RRF (tercera variante) · BM25+glosario (variante de reformulación).
- Mismo set de prueba para todos los métodos sobre el índice de artículos.
- ≥5 errores / casos límite comentados.
- Partición: consultas fijas de evaluación (no filtración).

---

## Producto

App Streamlit local: buscar · comparar BM25 vs dense · (opcional) respuesta extractiva con citas · pestaña de métricas.

---

## Recursos

Python 3, `rank_bm25`, `sentence-transformers` (CPU), Streamlit. Sin API de pago obligatoria.

---

## Feedback cátedra (Hernán, 2026-11)

Tema y alcance **aprobados**. Ley 24.240 + Decreto 1798/94 bastan; RRF como tercera variante OK.
Punto principal: diseño de preguntas y juicios de relevancia (cotidiano / nº de artículo / multi-relevante / unanswered aparte + rationale).
Artículo como unidad; glosario = reformulación o índice (si solo un método, variante aparte) — **decisión del TP: reformulación**.
Producto suficiente: buscador con scores y enlaces (sin generación obligatoria).
