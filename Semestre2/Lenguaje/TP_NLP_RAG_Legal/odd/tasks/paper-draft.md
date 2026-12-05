# paper-draft

Objective: Redactar un paper condensado en Markdown para el TP_NLP_RAG_Legal, alineado con la consigna, el feedback de Hernán y la evidencia real del repo.
Branch: main · Delivery: single document · Runner: revisión documental

## Specs

S1. Human: "puede ser más o menos como el que hicimos para big data en esa proporción" — mantener una estructura académica breve: resumen, introducción, metodología, resultados, discusión y conclusiones.
S2. Human: "Lo ideal es que sea lo mas condensado posible sin extender innecesariamente" — priorizar brevedad y densidad informativa; no agregar relleno.
S3. Human: "la mejor aproximación que ayudae a un agente ... creo que es markdown" — redactar el borrador principal en Markdown editable.
S4. Evidence: usar solo evidencia verificable del repo actual; no afirmar DeepEval implementado ni dense real si el resultado actual sigue en tfidf-fallback.

## Tasks

- T1 [done] S1 — inspeccionar proporción del paper de Big Data como referencia de tono/estructura — route: inline
- T2 [done] S1-S4 — redactar `docs/PAPER.md` condensado y basado en evidencia — route: inline
- T3 [done] S2-S4 — revisar consistencia con consigna, resultados y limitaciones — route: inline
- T4 [done] S2 — pasada de pulido académico sobre `docs/PAPER.md` — route: inline

## Log

L1. Human: "@Semestre 1/Big Data/Clase 8/entregables puede ser más o menos como el que hicimos para big data en esa proporción. Lo ideal es que sea lo mas condensado posible sin extender innecesariamente."
L2. Human: "Vamos a seguir tu recomendación. Para la edición lo ideal es seguir la mejor aproximación que ayude a un agente ... markdown."
L3. Human: "me parece muy bueno, haz la pasada de pulido académico"
L4. 2026-11-29 — Pulido aplicado: tono más formal, menos meta-comentarios, referencias más completas; sin inflar longitud ni claims.
L5. Human: prompt de Claude para verificar paper_mejorado.md contra el repo.
L6. 2026-11-29 — paper_mejorado.md no estaba en disco. Verificación contra código/JSON; PAPER.md actualizado; EVIDENCIA_VERIFICACION.md. Tests 7 OK. Dense = tfidf-fallback (HF 403).
L7. Human: fusionar lenguaje de Claude + datos verificados; incluir gráficos si posible.
L8. 2026-11-29 — PAPER.md reescrito con prosa de Claude + evidencia; figuras fig1/fig2 en docs/figures/.
