"""Exercise the Python registration callback without loading the native engine."""

import copy
import hashlib
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

from babeldoc.format.pdf import translation_config
from babeldoc.format.pdf.translation_config import TranslationConfig


class InlineFormulaIdsTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cache = self.root / "cache"
        self.enterContext(patch.object(translation_config, "CACHE_FOLDER", self.cache))
        self.pdf = self.root / "original.pdf"
        self.pdf.write_bytes(b"%PDF-1.7\nSensitive source text must stay private.")

    def config(self, path=None):
        return TranslationConfig(
            None,
            path or self.pdf,
            "en",
            "zh-CN",
            object(),
            working_dir=self.root / "work",
            output_dir=self.root / "out",
        )

    def test_retries_distinct_occurrences_and_split_parts(self):
        config = self.config()
        config.bind_inline_formula_source(self.pdf)
        part = copy.copy(config)
        part.input_file = self.root / "temporary-part.pdf"
        part.input_file.write_bytes(b"different bytes")
        a, b, c, d = (0, 1, 0, 1), (0, 1, 1, 2), (0, 1, 2, 4), (21, 1, 0, 1)
        ids = config.register_inline_formulas([a, b, c, d, a], [1, 3, 3])
        self.assertEqual(ids[0], ids[4])
        self.assertEqual(len(set(ids)), 4)
        self.assertTrue(all(0 < i < 2**63 and i not in (1, 3) for i in ids))
        self.assertEqual(part.register_inline_formulas([d, c], []), [ids[3], ids[2]])
        self.assertEqual(
            self.config().register_inline_formulas([b, a], []), [ids[1], ids[0]]
        )
        self.assertNotIn(
            self.config(part.input_file).register_inline_formulas([a], [])[0], ids
        )

    def test_digest_identity_and_original_version_stay_bound(self):
        key = (0, 0, 0, 1)
        config = self.config()
        config.bind_inline_formula_source(self.pdf)
        alias = self.root / "same-content.pdf"
        alias.write_bytes(self.pdf.read_bytes())
        self.pdf.write_bytes(b"%PDF-1.7\nNew version")
        original = config.register_inline_formulas([key], [])
        self.assertEqual(
            self.config(alias).register_inline_formulas([key], []), original
        )
        config.bind_inline_formula_source(self.pdf)
        self.assertNotEqual(config.register_inline_formulas([key], []), original)
        (database,) = self.cache.iterdir()
        self.assertNotIn(b"Sensitive source text", database.read_bytes())
        self.assertNotIn(self.pdf.name.encode(), database.read_bytes())

    def test_split_algorithm_step_does_not_reuse_a_layout_v2_id(self):
        # Splitting two Sample instructions moved Normalize down one paragraph.
        # The old position of its g now holds the second Sample distribution.
        key = (12, 9, 1, 2)
        (old_id,) = self.config().register_inline_formulas([key], [])
        (database,) = self.cache.iterdir()
        old_version = hashlib.sha256(self.pdf.read_bytes()).digest() + b"\x00layout-v2"
        with closing(sqlite3.connect(database)) as db, db:
            db.execute(
                "UPDATE occurrences SET version = ? WHERE id = ?", (old_version, old_id)
            )

        (new_id,) = self.config().register_inline_formulas([key], [])
        self.assertNotEqual(new_id, old_id)
        self.assertEqual(self.config().register_inline_formulas([key], []), [new_id])
        with closing(sqlite3.connect(database)) as db:
            self.assertEqual(
                db.execute(
                    "SELECT id FROM occurrences WHERE version = ?", (old_version,)
                ).fetchall(),
                [(old_id,)],
            )

    def test_reserved_and_conflicting_batches_are_transactional(self):
        config = self.config()
        self.assertEqual(config.register_inline_formulas([], []), [])
        self.assertFalse(self.cache.exists())
        self.assertEqual(config.register_inline_formulas([], [1, 2, 4]), [])
        a, b = (0, 0, 0, 1), (0, 1, 0, 1)
        self.assertEqual(self.config().register_inline_formulas([a], []), [3])
        with self.assertRaisesRegex(ValueError, "conflicts"):
            config.register_inline_formulas([b, a], [3, 5])
        self.assertEqual(self.config().register_inline_formulas([a, b], []), [3, 5])

    def test_no_fixed_decimal_slots_or_invalid_ranges(self):
        config = self.config()
        keys = [(0, 1, i, i + 1) for i in range(1002)]
        keys += [(0, 2, 0, 1), (0, 1001, 0, 1), (1, 1, 0, 1)]
        ids = config.register_inline_formulas(keys, [])
        self.assertEqual(len(set(ids)), len(keys))
        for bad in [(-1, 0, 0, 1), (0, 0, 1, 1), (0, 0, 2, 1), (0, 0, 0, 2**63)]:
            with self.subTest(key=bad), self.assertRaises(ValueError):
                config.register_inline_formulas([bad], [])

    def test_concurrent_tasks_share_ids_and_cannot_claim_the_same_new_id(self):
        start = Barrier(8)
        common = (0, 0, 0, 2)

        def register(n):
            config = self.config()
            start.wait(timeout=10)
            return config.register_inline_formulas([common, (n + 1, 1, 0, 1)], [1])

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(register, range(8)))
        self.assertEqual(len({ids[0] for ids in results}), 1)
        all_ids = {i for ids in results for i in ids}
        self.assertEqual(len(all_ids), 9)
        self.assertNotIn(1, all_ids)

    def test_id_exhaustion_rolls_back_earlier_writes(self):
        config = self.config()
        self.assertEqual(config.register_inline_formulas([(0, 0, 0, 1)], []), [1])
        (database,) = self.cache.iterdir()
        with closing(sqlite3.connect(database)) as db, db:
            db.execute(
                "UPDATE sqlite_sequence SET seq = ? WHERE name = 'occurrences'",
                (2**63 - 2,),
            )
        with self.assertRaises(OverflowError):
            config.register_inline_formulas([(0, 0, 1, 2), (0, 0, 2, 3)], [])
        with closing(sqlite3.connect(database)) as db:
            self.assertEqual(
                db.execute("SELECT count(*) FROM occurrences").fetchone(), (1,)
            )
