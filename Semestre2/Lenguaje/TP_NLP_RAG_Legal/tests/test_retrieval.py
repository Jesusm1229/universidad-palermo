#!/usr/bin/env python3
"""Pruebas de humo + calidad mínima del ranking."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ingest import main as ingest_main  # noqa: E402
from retrieve import build_indexes  # noqa: E402


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ingest_main()
        cls.bm25, cls.dense, cls.chunks = build_indexes()
        cls.ids = {c["chunk_id"] for c in cls.chunks}

    def test_chunk_count(self):
        self.assertGreaterEqual(len(self.chunks), 100)
        self.assertIn("ley_24240_art_1", self.ids)
        self.assertIn("decreto_1798_94_art_1", self.ids)
        self.assertIn("glosario_01", self.ids)
        # 40 bis no debe pisar el art. 40
        self.assertIn("ley_24240_art_40", self.ids)
        art40 = next(c for c in self.chunks if c["chunk_id"] == "ley_24240_art_40")
        self.assertIn("solidaria", art40["search_text"].lower())
        self.assertNotIn("daño directo", art40["search_text"].lower()[:80])

    def test_search_text_does_not_repeat_full_title(self):
        art = next(c for c in self.chunks if c["chunk_id"] == "ley_24240_art_40")
        # indexable text should be short-header + body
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

    def test_solidarity_ranks_art40_or_glossary(self):
        # Caso límite: sin stemming, "solidariamente" ≠ "solidaria".
        # Con léxico de la norma, el glosario o el art. 40 deben aparecer.
        q = "responsabilidad solidaria"
        bm25_ids = [h["chunk_id"] for h in self.bm25.search(q, 5)]
        self.assertTrue(
            set(bm25_ids[:5]) & {"ley_24240_art_40", "glosario_07"},
            msg=f"BM25 top={bm25_ids}",
        )

    def test_qrels_file_ids_exist(self):
        path = ROOT / "data" / "annotations" / "qrels.jsonl"
        missing = []
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            for cid in row["relevant_ids"]:
                if cid not in self.ids:
                    missing.append(cid)
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
