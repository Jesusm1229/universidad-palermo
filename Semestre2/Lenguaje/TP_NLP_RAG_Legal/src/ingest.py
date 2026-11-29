#!/usr/bin/env python3
"""Ingestión: HTML InfoLEG / glosario → chunks por artículo (JSONL)."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from datetime import date
from html import unescape
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "chunks.jsonl"

SOURCES = [
    {
        "path": RAW / "ley_24240_texact.html",
        "norma_id": "ley_24240",
        "title": "Ley 24.240 — Defensa del Consumidor (texto actualizado)",
        "source_url": "https://servicios.infoleg.gob.ar/infolegInternet/anexos/0-4999/638/texact.htm",
    },
    {
        "path": RAW / "decreto_1798_94_texact.html",
        "norma_id": "decreto_1798_94",
        "title": "Decreto 1798/94 — Reglamentación Ley 24.240",
        "source_url": "https://servicios.infoleg.gob.ar/infolegInternet/anexos/10000-14999/13734/texact.htm",
    },
]


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.skip += 1

    def handle_endtag(self, tag):
        if tag in {"script", "style"} and self.skip:
            self.skip -= 1
        if tag in {"p", "br", "div", "tr", "li", "h1", "h2", "h3", "td"}:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def html_to_text(raw: str) -> str:
    parser = _TextExtractor()
    parser.feed(raw)
    text = unescape("".join(parser.parts))
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\xa0", " ").replace("\u0097", "—").replace("\x97", "—")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


_ART_SPLIT = re.compile(
    r"(?=ART[IÍ]CULO\s+\d+[º°]?(?:\s*(?:bis|ter|quater|quáter))?\b)",
    flags=re.IGNORECASE,
)
_ART_HEAD = re.compile(
    r"^ART[IÍ]CULO\s+(\d+)[º°]?(?:\s*(bis|ter|quater|quáter))?\s*[—\-–:]?\s*(.*)$",
    flags=re.IGNORECASE | re.DOTALL,
)


def split_articles(text: str, norma_id: str, title: str, source_url: str) -> list[dict]:
    chunks = []
    for part in _ART_SPLIT.split(text):
        part = part.strip()
        if not part:
            continue
        m = _ART_HEAD.match(part)
        if not m:
            continue
        num = m.group(1)
        suffix = (m.group(2) or "").lower().replace("á", "a")
        body = m.group(3).strip()
        if norma_id == "decreto_1798_94" and num == "99":
            continue
        # Header largo solo para UI. El texto indexable NO debe repetir
        # "Ley … Defensa del Consumidor" en cada artículo (ensucia BM25/TF-IDF).
        art_label = f"{num} {suffix}".strip() if suffix else num
        art_slug = f"{num}_{suffix}" if suffix else num
        header = f"{title} · Art. {art_label}"
        short_header = f"Art. {art_label}"
        first_line = body.split("\n", 1)[0].strip()
        short = first_line[:120]
        display = f"{header} — {short}" if short else header
        search_text = f"{short_header}\n{body}".strip()
        text_chunk = f"{header}\n{body}".strip()
        chunk_id = f"{norma_id}_art_{art_slug}"
        chunks.append(
            {
                "chunk_id": chunk_id,
                "norma_id": norma_id,
                "title": title,
                "articulo": art_label,
                "header": header,
                "body": body,
                "search_text": search_text,
                "text": text_chunk,
                "display": display,
                "source_url": source_url,
                "downloaded": date.today().isoformat(),
                "sha1": hashlib.sha1(search_text.encode("utf-8")).hexdigest()[:12],
            }
        )
    best: dict[str, dict] = {}
    for c in chunks:
        prev = best.get(c["chunk_id"])
        if prev is None or len(c["text"]) > len(prev["text"]):
            best[c["chunk_id"]] = c
    def sort_key(c: dict):
        raw = str(c["articulo"]).split()[0]
        try:
            return (int(raw), str(c["articulo"]))
        except ValueError:
            return (10**9, str(c["articulo"]))

    return sorted(best.values(), key=sort_key)


def ingest_glossary() -> list[dict]:
    path = RAW / "glosario.md"
    if not path.exists():
        return []
    raw = path.read_text(encoding="utf-8")
    sections = re.split(r"\n##\s+", raw)
    out = []
    for i, sec in enumerate(sections):
        sec = sec.strip()
        if not sec or sec.startswith("# "):
            continue
        lines = sec.split("\n", 1)
        term = lines[0].strip()
        body = lines[1].strip() if len(lines) > 1 else ""
        chunk_id = f"glosario_{i:02d}"
        header = f"Glosario · {term}"
        search_text = f"{term}\n{body}".strip()
        text_chunk = f"{header}\n{body}".strip()
        out.append(
            {
                "chunk_id": chunk_id,
                "norma_id": "glosario",
                "title": "Glosario TP — Defensa del Consumidor",
                "articulo": term,
                "header": header,
                "body": body,
                "search_text": search_text,
                "text": text_chunk,
                "display": header,
                "source_url": "local:data/raw/glosario.md",
                "downloaded": date.today().isoformat(),
                "sha1": hashlib.sha1(search_text.encode("utf-8")).hexdigest()[:12],
            }
        )
    return out


def load_chunks(
    path: Path | None = None,
    *,
    include_glossary: bool = True,
) -> list[dict]:
    path = path or OUT
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not include_glossary:
        rows = [r for r in rows if r.get("norma_id") != "glosario"]
    return rows


def load_glossary_chunks(path: Path | None = None) -> list[dict]:
    return [r for r in load_chunks(path, include_glossary=True) if r.get("norma_id") == "glosario"]


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    all_chunks: list[dict] = []
    for src in SOURCES:
        path: Path = src["path"]
        if not path.exists():
            raise SystemExit(f"Falta archivo: {path}")
        raw_bytes = path.read_bytes()
        raw = None
        for enc in ("utf-8", "latin-1", "cp1252"):
            try:
                raw = raw_bytes.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        if raw is None:
            raw = raw_bytes.decode("latin-1", errors="replace")
        text = html_to_text(raw)
        (RAW / f"{src['norma_id']}.txt").write_text(text, encoding="utf-8")
        arts = split_articles(text, src["norma_id"], src["title"], src["source_url"])
        print(f"{src['norma_id']}: {len(arts)} artículos")
        all_chunks.extend(arts)

    gloss = ingest_glossary()
    print(f"glosario: {len(gloss)} entradas")
    all_chunks.extend(gloss)

    with OUT.open("w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"Escrito {OUT} ({len(all_chunks)} chunks)")


if __name__ == "__main__":
    main()
