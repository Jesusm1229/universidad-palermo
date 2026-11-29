#!/usr/bin/env python3
"""Asistente local: búsqueda legal BM25 vs dense (+ RRF)."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if not SRC.is_dir():
    st.error(f"No se encontró src/ en {ROOT}. Revisá el Main file path del deploy.")
    st.stop()
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

try:
    from retrieve import build_indexes, reformulate_with_glossary, rrf_fuse  # noqa: E402
except Exception as exc:  # pragma: no cover - surface Cloud import failures
    st.error("No se pudo importar retrieve (deps o path).")
    st.code(f"{type(exc).__name__}: {exc}")
    st.code(f"ROOT={ROOT}\nSRC={SRC}\nsys.path[0]={sys.path[0]}")
    st.stop()

st.set_page_config(page_title="RAG Legal · Defensa del Consumidor", layout="wide")

st.title("Asistente legal acotado — Ley 24.240")
st.caption(
    "TP NLP · Universidad de Palermo · Uso educativo. "
    "No es asesoramiento jurídico. Verificá siempre la fuente oficial (InfoLEG)."
)


@st.cache_resource
def get_indexes():
    return build_indexes(include_glossary=False)


bm25, dense, chunks = get_indexes()

with st.sidebar:
    st.header("Opciones")
    method = st.radio(
        "Motor",
        ["BM25", "Dense", "Comparar", "RRF (fusión)", "BM25 + glosario (reformulación)"],
        index=2,
    )
    k = st.selectbox("Top-k", [1, 3, 5, 10], index=2)
    st.write(f"Chunks indexados (artículos): **{len(chunks)}**")
    st.write(f"Backend dense: `{dense.backend}`")
    st.caption(
        "Índice de evaluación = solo artículos (Ley + Decreto). "
        "El glosario se usa solo en la variante de reformulación de consulta."
    )
    st.markdown(
        "Fuentes: [Ley 24.240](https://servicios.infoleg.gob.ar/infolegInternet/anexos/0-4999/638/texact.htm) · "
        "[Decreto 1798/94](https://servicios.infoleg.gob.ar/infolegInternet/anexos/10000-14999/13734/texact.htm)"
    )

q = st.text_input(
    "Pregunta",
    placeholder="Ej.: ¿Quién se considera consumidor según la ley?",
)

EXAMPLES = [
    "¿Quién se considera consumidor según la ley?",
    "artículo 40 de la ley de defensa del consumidor",
    "Compré por internet y me arrepentí, ¿puedo devolverlo?",
]
cols = st.columns(len(EXAMPLES))
for col, ex in zip(cols, EXAMPLES):
    if col.button(ex[:42] + ("…" if len(ex) > 42 else ""), use_container_width=True):
        q = ex


def render_hits(title: str, hits: list[dict]):
    st.subheader(title)
    if not hits:
        st.info("Sin resultados.")
        return
    for h in hits:
        with st.expander(f"#{h['rank']} · {h['header']} · score={h['score']:.4f}"):
            st.write(h["text"][:2000] + ("…" if len(h["text"]) > 2000 else ""))
            st.markdown(f"Fuente: [{h['source_url']}]({h['source_url']})")


if q:
    if method == "BM25":
        render_hits("BM25", bm25.search(q, k))
    elif method == "Dense":
        render_hits(f"Dense ({dense.backend})", dense.search(q, k))
    elif method == "RRF (fusión)":
        fused = rrf_fuse([bm25.search(q, 20), dense.search(q, 20)], k=k)
        render_hits("RRF", fused)
    elif method == "BM25 + glosario (reformulación)":
        q_ref = reformulate_with_glossary(q)
        if q_ref != q:
            st.info(f"Consulta reformulada con glosario:\n\n{q_ref}")
        else:
            st.caption("Sin expansión de glosario para esta consulta.")
        render_hits("BM25 + glosario", bm25.search(q_ref, k))
    else:
        left, right = st.columns(2)
        with left:
            render_hits("BM25", bm25.search(q, k))
        with right:
            render_hits(f"Dense ({dense.backend})", dense.search(q, k))

st.divider()
st.markdown(
    "**Referencias técnicas:** técnicas inspiradas en "
    "[NirDiamant/RAG_Techniques](https://github.com/NirDiamant/RAG_Techniques) "
    "(simple RAG, contextual headers, fusion retrieval)."
)
