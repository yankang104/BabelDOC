import tempfile
import unittest
from pathlib import Path

import pymupdf as pdf
from manual_pdf_layout_audit import audit


class LayoutAuditTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def paper(
        self,
        name,
        *,
        joined=False,
        wrong=False,
        heading=True,
        link=True,
        labels=("[8]", "[12]"),
        reverse=False,
        dual=False,
        cross=False,
    ):
        path = self.root / name
        with pdf.open() as doc:
            page = doc.new_page(width=640 if dual else 320, height=240)
            for offset in [0, 320] if dual else [0]:
                x = offset + 30
                page.insert_text((x, 40), "Tides [8].", fontsize=10)
                if heading:
                    page.insert_text((x, 80), "Bibliography", fontsize=12)
                first, second = labels
                if joined:
                    page.insert_text(
                        (x, 100), f"{first} Waves. {second} Dunes.", fontsize=10
                    )
                else:
                    entries = [(100, f"{first} Waves."), (112, f"{second} Dunes.")]
                    for y, text in reversed(entries) if reverse else entries:
                        page.insert_text((x, y), text, fontsize=10)
                page.insert_text((x + 20, 126), "127. doi", fontsize=10)
                if link:
                    area = page.search_for(
                        "[8]", clip=pdf.Rect(offset, 0, x + 245, 60)
                    )[0]
                    target_x = 350 - offset if cross else x
                    page.insert_link(
                        {
                            "kind": pdf.LINK_GOTO,
                            "from": area,
                            "page": 0,
                            "to": pdf.Point(target_x, 101 if wrong else 89),
                        }
                    )
            doc.save(path)
        return path

    def test_gaps_reversed_paint_order_and_indented_volume(self):
        for first, second in [
            ("[8]", "[12]"),
            ("8.", "12."),
            ("8)", "12)"),
            ("(8)", "(12)"),
        ]:
            with self.subTest(first=first):
                labels = first, second
                result = audit(
                    self.paper("original.pdf", labels=labels, reverse=True),
                    self.paper("translated.pdf", labels=labels),
                )
                self.assertEqual(result["references"], 2)
                self.assertEqual(result["mono_citations_checked"], 1)

    def test_reject_two_entries_on_one_line(self):
        with self.assertRaisesRegex(ValueError, "reference labels"):
            audit(self.paper("source.pdf"), self.paper("joined.pdf", joined=True))

    def test_reject_adjacent_destination_even_on_correct_page(self):
        with self.assertRaisesRegex(ValueError, r"citation 8.*12"):
            audit(self.paper("source.pdf"), self.paper("wrong.pdf", wrong=True))

    def test_no_bibliography(self):
        result = audit(
            self.paper("source.pdf", heading=False),
            self.paper("body.pdf", heading=False, joined=True),
        )
        self.assertEqual(result["references"], 0)
        self.assertEqual(result["mono_citations_checked"], 0)

    def test_reject_lost_link(self):
        with self.assertRaisesRegex(ValueError, "missing internal"):
            audit(self.paper("source.pdf"), self.paper("missing.pdf", link=False))

    def test_dual_panels(self):
        original, mono = self.paper("source.pdf"), self.paper("mono.pdf")
        result = audit(original, mono, self.paper("dual.pdf", dual=True))
        self.assertEqual(result["dual_citations_checked"], 2)
        with self.assertRaisesRegex(ValueError, "opposite panel"):
            audit(original, mono, self.paper("cross.pdf", dual=True, cross=True))
