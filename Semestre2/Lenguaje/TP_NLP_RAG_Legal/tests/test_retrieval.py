#!/usr/bin/env python3
"""Pruebas de humo + calidad mínima del ranking (artículo como unidad)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ingest import load_glossary_chunks, main as ingest_main  # noqa: E402
from retrieve import build_indexes, reformulate_with_glossary  # noqa: E402


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ingest_main()
        cls.bm25, cls.dense, cls.chunks = build_indexes(include_glossary=False)
        cls.ids = {c["chunk_id"] for c in cls.chunks}
        cls.glossary = load_glossary_chunks()

    def test_article_only_index(self):
        self.assertGreaterEqual(len(self.chunks), 100)
        self.assertTrue(all(c["norma_id"] != "glosario" for c in self.chunks))
        self.assertIn("ley_24240_art_1", self.ids)
        self.assertIn("decreto_1798_94_art_1", self.ids)
        self.assertNotIn("glosario_01", self.ids)
        self.assertGreaterEqual(len(self.glossary), 5)

    def test_art40_not_overwritten_by_bis(self):
        self.assertIn("ley_24240_art_40", self.ids)
        self.assertIn("ley_24240_art_40_bis", self.ids)
        art40 = next(c for c in self.chunks if c["chunk_id"] == "ley_24240_art_40")
        self.assertIn("solidaria", art40["search_text"].lower())
        self.assertNotIn("daño directo", art40["search_text"].lower()[:80])

    def test_search_text_does_not_repeat_full_title(self):
        art = next(c for c in self.chunks if c["chunk_id"] == "ley_24240_art_40")
        self.assertTrue(art["search_text"].startswith("Art. 40"))
        self.assertNotIn("texto actualizado", art["search_text"])

    def test_consumer_definition_ranks_art1(self):
        q = "¿Qué es un consumidor según la ley?"
        bm25_ids = [h["chunk_id"] for h in self.bm25.search(q, 5)]
        dense_ids = [h["chunk_id"] for h in self.dense.search(q, 5)]
        self.assertIn("ley_24240_art_1", bm25_ids[:3], msg=f"BM25 top={bm25_ids}")
        self.assertIn(
            "ley_24240_art_1",
            dense_ids[:5],
            msg=f"Dense top={dense_ids}",
        )

    def test_solidarity_ranks_art40(self):
        q = "responsabilidad solidaria"
        bm25_ids = [h["chunk_id"] for h in self.bm25.search(q, 5)]
        self.assertIn("ley_24240_art_40", bm25_ids[:5], msg=f"BM25 top={bm25_ids}")

    def test_glossary_reformulation_expands_consumer_query(self):
        q = "¿Quién es el consumidor?"
        expanded = reformulate_with_glossary(q, self.glossary)
        self.assertNotEqual(expanded, q)
        self.assertIn("Consumidor", expanded)

    def test_qrels_article_ids_only_and_exist(self):
        path = ROOT / "data" / "annotations" / "qrels.jsonl"
        article_ids = self.ids
        missing = []
        glossary_refs = []
        answered = 0
        unanswered = 0
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("has_answer", True) and row.get("relevant_ids"):
                answered += 1
                for cid in row["relevant_ids"]:
                    if cid.startswith("glosario_"):
                        glossary_refs.append(cid)
                    elif cid not in article_ids:
                        missing.append(cid)
            else:
                unanswered += 1
                self.assertEqual(row.get("relevant_ids"), [])
            self.assertIn("rationale", row)
            self.assertIn("type", row)
        self.assertEqual(glossary_refs, [])
        self.assertEqual(missing, [])
        self.assertGreaterEqual(answered, 25)
        self.assertGreaterEqual(unanswered, 3)


if __name__ == "__main__":
    unittest.main()
