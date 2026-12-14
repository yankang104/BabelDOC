import base64
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pymupdf
from babeldoc.format.pdf.document_il.backend.pdf_assembler import PdfAssembler
from babeldoc.format.pdf.high_level import fix_media_box
from babeldoc.format.pdf.high_level import fix_null_xref
from babeldoc.rust_writer_service import WriterFileService


class PdfRepairTest(unittest.TestCase):
    def test_fix_media_box_skips_xref_slots_without_objects(self):
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=240, height=200)
            page.set_cropbox(pymupdf.Rect(50, 50, 200, 190))
            missing_xref = pdf.get_new_xref()
            pdf.update_object(missing_xref, "null")
            self.assertFalse(
                pymupdf.mupdf.pdf_document_from_fz_document(
                    pdf.this
                ).pdf_object_exists(missing_xref)
            )
            original_xref_get_key = pymupdf.Document.xref_get_key

            def reject_missing_xref(doc, xref, key):
                if xref == missing_xref:
                    raise RuntimeError(f"cannot find object in xref ({xref} 0 R)")
                return original_xref_get_key(doc, xref, key)

            with patch.object(
                pymupdf.Document, "xref_get_key", reject_missing_xref
            ):
                boxes = fix_media_box(pdf)

            self.assertIn(page.xref, boxes)
            self.assertIn("CropBox", boxes[page.xref])

    def test_fix_null_xref_preserves_valid_page_annotations(self):
        with pymupdf.open() as pdf:
            page = pdf.new_page()
            page.insert_link(
                {
                    "kind": pymupdf.LINK_URI,
                    "from": pymupdf.Rect(20, 20, 80, 40),
                    "uri": "https://example.test/annotation",
                }
            )
            page.add_text_annot((40, 70), "Annotation text")

            fix_null_xref(pdf)

            with pymupdf.open(stream=pdf.tobytes(), filetype="pdf") as saved:
                page = saved[0]
                self.assertEqual(
                    [link["uri"] for link in page.get_links()],
                    ["https://example.test/annotation"],
                )
                self.assertEqual(
                    [a.info["content"] for a in page.annots()], ["Annotation text"]
                )

    def test_xref_repair_leaves_encoded_streams_intact_even_when_decoding_is_lossy(
        self,
    ):
        for encoding, content in (
            ("/ASCII85Decode", b"!!!!x"),
            ("/LZWDecode", b"\xff\xff\xff"),
            ("[/ASCII85Decode]", base64.a85encode(b"q Q") + b"~>"),
        ):
            with self.subTest(encoding=encoding), pymupdf.open() as pdf:
                page = pdf.new_page()
                note = page.add_text_annot((40, 70), "/ASCII85Decode /LZWDecode")
                page.insert_text((30, 40), "Original data")
                stream = page.get_contents()[0]
                pdf.update_stream(stream, content, compress=False)
                pdf.xref_set_key(stream, "Filter", encoding)
                dictionary = pdf.xref_object(stream)
                fix_null_xref(pdf)
                self.assertEqual(pdf.xref_stream_raw(stream), content)
                self.assertEqual(pdf.xref_object(stream), dictionary)
                self.assertEqual(note.info["content"], "/ASCII85Decode /LZWDecode")

    def test_xref_read_failure_does_not_replace_the_object(self):
        with pymupdf.open() as pdf:
            pdf.new_page()
            original = pdf.xref_object(1)
            with patch.object(
                pymupdf.Document, "xref_object", side_effect=RuntimeError("read failed")
            ):
                with self.assertRaisesRegex(RuntimeError, "read failed"):
                    fix_null_xref(pdf)
            self.assertEqual(pdf.xref_object(1), original)

    def test_only_an_explicit_null_object_is_replaced_with_an_empty_array(self):
        with pymupdf.open() as pdf:
            page = pdf.new_page()
            ref = pdf.get_new_xref()
            # update_object(..., 'null') frees the entry. Write a same-length
            # placeholder to keep the serialized xref table intact instead.
            pdf.update_object(ref, "1234")
            pdf.xref_set_key(page.xref, "Annots", f"{ref} 0 R")
            data = pdf.tobytes().replace(b"\n1234\nendobj", b"\nnull\nendobj")
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            self.assertEqual(pdf.xref_object(ref), "null")
            fix_null_xref(pdf)
            self.assertEqual(pdf.xref_object(ref, compressed=True), "[]")


class SideBySideAssemblyTest(unittest.TestCase):
    def setUp(self):
        self.assembler = PdfAssembler()

    def assemble(self, original, translated, *, first=False):
        return self.assembler.create_side_by_side_dual_pdf(
            original,
            translated,
            "dual.pdf",
            SimpleNamespace(dual_translate_first=first, input_file="translated.pdf"),
        )

    def test_side_by_side_assembly_keeps_unmatched_pages(self):
        for longer in ("original", "translated"):
            for first in (False, True):
                with (
                    self.subTest(longer=longer, first=first),
                    pymupdf.open() as original,
                    pymupdf.open() as translated,
                ):
                    for label, doc in (
                        ("original", original),
                        ("translated", translated),
                    ):
                        doc.new_page(width=120, height=160).insert_text((10, 30), label)
                        if label == longer:
                            doc.new_page(width=140, height=180).insert_text(
                                (10, 40), "tail"
                            )
                    with self.assemble(original, translated, first=first) as dual:
                        self.assertEqual(dual.page_count, 2)
                        self.assertIn("original", dual[0].get_text())
                        self.assertIn("translated", dual[0].get_text())
                        (marker,) = dual[1].search_for("tail")
                        self.assertEqual(
                            marker.x0 < dual[1].rect.width / 2,
                            (longer == "translated") == first,
                        )

    def test_each_panel_uses_its_own_rotation_without_changing_the_input(self):
        with pymupdf.open() as original, pymupdf.open() as translated:
            for doc, angle, label in ((original, 90, "left"), (translated, 0, "right")):
                page = doc.new_page(width=140, height=180)
                page.insert_text((10, 30), label)
                page.set_rotation(angle)
            with self.assemble(original, translated) as dual:
                self.assertEqual(dual[0].rect, pymupdf.Rect(0, 0, 320, 180))
                directions = [
                    line["dir"]
                    for block in dual[0].get_text("dict")["blocks"]
                    for line in block["lines"]
                ]
                self.assertEqual(directions, [(0, 1), (1, 0)])
            self.assertEqual(original[0].rotation, 90)

    def test_spread_keeps_visible_annotation_appearances_and_original_annotations(self):
        with pymupdf.open() as original, pymupdf.open() as translated:
            for doc, label, angle in ((original, "Left", 0), (translated, "Right", 90)):
                page = doc.new_page(width=240, height=160)
                page.insert_text((20, 30), "Body")
                page.add_freetext_annot((25, 55, 150, 90), f"{label} note")
                hidden = page.add_freetext_annot((25, 100, 150, 130), "Hidden")
                hidden.set_flags(pymupdf.PDF_ANNOT_IS_HIDDEN)
                no_view = page.add_freetext_annot((25, 90, 150, 110), "NoView")
                no_view.set_flags(pymupdf.PDF_ANNOT_IS_NO_VIEW)
                off_layer = page.add_freetext_annot((25, 32, 150, 52), "LayerOff")
                off_layer.set_oc(doc.add_ocg("Hidden notes", on=False))
                field = pymupdf.Widget()
                field.field_type = pymupdf.PDF_WIDGET_TYPE_TEXT
                field.field_name = label
                field.field_value = "PrintOnly"
                field.field_display = 3
                field.rect = pymupdf.Rect(25, 130, 150, 150)
                page.add_widget(field)
                visible = pymupdf.Widget()
                visible.field_type = pymupdf.PDF_WIDGET_TYPE_TEXT
                visible.field_name = f"{label}-visible"
                visible.field_value = "Screen"
                visible.rect = pymupdf.Rect(155, 130, 220, 150)
                page.add_widget(visible)
                page.set_rotation(angle)
            expected = [doc[0].get_pixmap().samples for doc in (original, translated)]
            with self.assemble(original, translated) as dual:
                data = dual.tobytes()
            with pymupdf.open(stream=data, filetype="pdf") as saved:
                text = saved[0].get_text()
                self.assertIn("Left note", text)
                self.assertIn("Right note", text)
                self.assertNotIn("Hidden", text)
                self.assertNotIn("NoView", text)
                self.assertNotIn("LayerOff", text)
                self.assertNotIn("PrintOnly", text)
                self.assertEqual(text.count("Screen"), 2)
                x = 0
                for doc, pixels in zip((original, translated), expected, strict=True):
                    clip = doc[0].rect + (x, 0, x, 0)
                    self.assertTrue(saved[0].get_pixmap(clip=clip).samples == pixels)
                    x += doc[0].rect.width
            self.assertEqual(len(original[0].annot_xrefs()), 6)
            self.assertEqual(len(translated[0].annot_xrefs()), 6)
            self.assertEqual(translated[0].rotation, 90)

    def test_no_rotate_note_matches_the_original_screen_position_on_cropped_pages(self):
        for rotation in (0, 90, 180, 270):
            with (
                self.subTest(rotation=rotation),
                pymupdf.open() as original,
                pymupdf.open() as translated,
            ):
                page = original.new_page(width=260, height=200)
                page.insert_text((20, 30), "Body")
                note = page.add_text_annot((30, 55), "Note")
                self.assertTrue(note.flags & pymupdf.PDF_ANNOT_IS_NO_ROTATE)
                page.set_cropbox(pymupdf.Rect(5, 8, 245, 168))
                page.set_rotation(rotation)
                translated.new_page(width=110, height=180)
                expected = page.get_pixmap(dpi=144).samples
                original_note = original.xref_object(note.xref)
                with self.assemble(original, translated, first=True) as dual:
                    data = dual.tobytes()
                with pymupdf.open(stream=data, filetype="pdf") as saved:
                    clip = page.rect + (110, 0, 110, 0)
                    actual = saved[0].get_pixmap(dpi=144, clip=clip).samples
                    self.assertTrue(
                        actual == expected, f"Note moved at {rotation} degrees"
                    )
                    self.assertIn("Body", saved[0].get_text())
                self.assertEqual(original.xref_object(note.xref), original_note)
                self.assertEqual(page.rotation, rotation)

    def test_writer_restores_visible_area_on_both_panels(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "prepared.pdf"
            with pymupdf.open() as doc:
                page = doc.new_page(width=240, height=200)
                page.insert_text((10, 25), "outside")
                page.insert_text((55, 75), "inside")
                page.set_cropbox(pymupdf.Rect(50, 50, 200, 190))
                boxes = fix_media_box(doc)
                doc.save(source)
            writer = WriterFileService(SimpleNamespace(input_file=source), boxes)
            try:
                writer.open_original(source)
                writer.open_translated(source)
                writer.restore_media_box()
                writer.make_side_by_side(False, "dual.pdf")
                page = writer.dual[0]
                self.assertEqual(page.rect, pymupdf.Rect(0, 0, 300, 140))
                self.assertEqual(len(page.search_for("inside")), 2)
                self.assertNotIn("outside", page.get_text())
            finally:
                writer.close()

    def test_side_by_side_assembly_propagates_page_embedding_errors(self):
        with pymupdf.open() as original, pymupdf.open() as translated:
            original.new_page(width=120, height=160).set_rotation(90)
            translated.new_page(width=110, height=150).set_rotation(270)
            with patch.object(
                pymupdf.Page,
                "show_pdf_page",
                autospec=True,
                side_effect=[1, RuntimeError("page embedding failed")],
            ):
                with self.assertRaisesRegex(RuntimeError, "page embedding failed"):
                    self.assemble(original, translated)
            self.assertEqual(original[0].rotation, 90)
            self.assertEqual(translated[0].rotation, 270)


if __name__ == "__main__":
    unittest.main()
