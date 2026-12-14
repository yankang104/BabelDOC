import unittest

import pymupdf
from babeldoc.format.pdf.high_level import fix_null_xref


class FreeXrefTest(unittest.TestCase):
    def test_free_slot_does_not_dirty_a_clean_document(self):
        with pymupdf.open() as source:
            page = source.new_page()
            free = source.get_new_xref()
            source.update_object(free, "null")
            page.insert_text((30, 40), "Page content")
            data = source.tobytes()

        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            self.assertFalse(pdf.is_dirty)
            self.assertEqual(pdf.xref_object(free), "null")
            fix_null_xref(pdf)
            self.assertFalse(pdf.is_dirty)
            self.assertEqual(pdf.xref_object(free), "null")
            self.assertEqual(pdf[0].get_text().strip(), "Page content")

    def test_free_slot_stays_free_when_an_explicit_null_is_repaired(self):
        with pymupdf.open() as source:
            page = source.new_page()
            free = source.get_new_xref()
            source.update_object(free, "null")
            explicit = source.get_new_xref()
            # A same-length replacement keeps the in-use xref entry and offsets.
            source.update_object(explicit, "1234")
            source.xref_set_key(page.xref, "Annots", f"{explicit} 0 R")
            data = source.tobytes().replace(b"\n1234\nendobj", b"\nnull\nendobj")

        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            self.assertEqual(pdf.xref_object(free), "null")
            self.assertEqual(pdf.xref_object(explicit), "null")
            fix_null_xref(pdf)
            self.assertEqual(pdf.xref_object(explicit, compressed=True), "[]")
            self.assertEqual(pdf.xref_object(free), "null")
            saved = pdf.tobytes()

        with pymupdf.open(stream=saved, filetype="pdf") as pdf:
            self.assertEqual(pdf.xref_object(explicit, compressed=True), "[]")
            self.assertEqual(pdf.xref_object(free), "null")
            fix_null_xref(pdf)
            self.assertFalse(pdf.is_dirty)
