import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import pymupdf
from babeldoc.format.pdf.pdf_links import PdfLinks
from babeldoc.format.pdf.pdf_links import _hotspots


class PdfLinkTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)
        self.source = self.directory / "source.pdf"
        with pymupdf.open() as doc:
            for _ in range(3):
                doc.new_page(width=180, height=200)
            doc[0].insert_text((18, 40), "Citation [12]")
            doc[1].insert_text((20, 55), "Skipped")
            doc[2].insert_text((18, 100), "[12] Reference")
            self.marker = doc[0].search_for("[12]")[0]
            self.target = doc[2].search_for("[12]")[0].tl - pymupdf.Point(0, 2)
            target_pdf = self.target * ~doc[2].transformation_matrix
            doc.xref_set_key(
                doc.pdf_catalog(),
                "Names",
                (
                    f"<</Dests <</Names [(ref12) [{doc[2].xref} 0 R "
                    f"/XYZ {target_pdf.x} {target_pdf.y} 1.5]]>>>>"
                ),
            )
            doc[0].insert_link(
                {
                    "kind": pymupdf.LINK_GOTO,
                    "from": self.marker,
                    "page": -1,
                    "to": "ref12",
                }
            )
            self.graphic = pymupdf.Rect(110, 70, 150, 90)
            doc[0].draw_rect(self.graphic)
            doc[0].insert_link(
                {
                    "kind": pymupdf.LINK_URI,
                    "from": self.graphic,
                    "uri": "https://example.org/figure",
                }
            )
            doc[1].insert_link(
                {
                    "kind": pymupdf.LINK_URI,
                    "from": doc[1].search_for("Skipped")[0],
                    "uri": "https://example.org/skipped",
                }
            )
            doc[2].insert_link(
                {
                    "kind": pymupdf.LINK_GOTO,
                    "from": doc[2].search_for("Reference")[0],
                    "page": 1,
                    "to": pymupdf.Point(20, 55),
                }
            )
            doc.save(self.source)

    def state(self):
        return PdfLinks.capture(self.source)

    def output(self, name, pages):
        file = self.directory / name
        with pymupdf.open(self.source) as source, pymupdf.open() as out:
            for i in pages:
                out.insert_pdf(source, from_page=i, to_page=i, links=False)
            out.save(file)
        return file

    def report(self, links):
        citation = next(
            row[1] for row in links.anchors(0, 1) if row[1] > 0 and row[2] < 100
        )
        dest = next(row for row in links.anchors(2, 1) if row[1] < 0)
        # First line is split into two adjacent characters. An unrelated word occupies
        # the horizontal gap before the third character. The last character wrapped.
        links.record_boxes(
            0,
            [
                [0, citation, 45, 128, 51, 138],
                [0, citation, 51, 128, 56, 138],
                [0, citation, 80, 128, 84, 138],
                [0, citation, 45, 110, 50, 120],
                [0, citation, 45, 128, 51, 138],
            ],
        )
        links.record_boxes(
            2,
            [
                [0, dest[1], dest[2] + 11, dest[3] - 24, dest[4] + 11, dest[5] - 24],
                *[row for row in links.anchors(2, 1) if row[1] > 0],
            ],
        )

    def test_moved_named_link_targets_and_untouched_graphic(self):
        links = self.state()
        self.report(links)
        out = self.output("mono.pdf", range(3))
        for _ in range(2):
            links.write(out, mode="mono", pages=[0, 1, 2], translated_pages={0, 2})
        with pymupdf.open(out) as doc:
            goto = [l for l in doc[0].get_links() if l["kind"] == pymupdf.LINK_GOTO]
            self.assertEqual(len(goto), 3)
            self.assertEqual(
                {tuple(l["from"]) for l in goto},
                {(45, 62, 56, 72), (80, 62, 84, 72), (45, 80, 50, 90)},
            )
            self.assertTrue(all(l["page"] == 2 for l in goto))
            self.assertLess(
                abs(goto[0]["to"] - (self.target + pymupdf.Point(11, 24))), 0.02
            )
            # Some PyMuPDF versions default get_links()["zoom"] to zero for
            # explicit /XYZ destinations. Check the reader's actual PDF action.
            self.assertTrue(
                doc.xref_get_key(goto[0]["xref"], "A/D")[1].endswith(" 1.5]")
            )
            uri = [l for l in doc[0].get_links() if l["kind"] == pymupdf.LINK_URI]
            self.assertEqual((len(uri), uri[0]["from"]), (1, self.graphic))
            self.assertEqual(
                doc[1].get_links()[0]["uri"], "https://example.org/skipped"
            )
            self.assertEqual(doc[2].get_links()[0]["page"], 1)

    def test_alternating_target_first_and_omitted_destinations(self):
        links = self.state()
        self.report(links)
        out = self.output("alternating.pdf", [0, 0, 2, 2])
        links.write(
            out,
            mode="alternating",
            pages=[0, 2],
            translated_pages={0, 2},
            translated_first=True,
        )
        with pymupdf.open(out) as doc:
            self.assertEqual(
                {l["page"] for l in doc[0].get_links() if "page" in l}, {2}
            )
            source = next(l for l in doc[1].get_links() if "page" in l)
            self.assertEqual(source["page"], 3)
            self.assertLess(abs(source["to"] - self.target), 0.02)
            self.assertEqual(doc[2].get_links(), [])
            self.assertEqual(doc[3].get_links(), [])

    def test_named_fit_view_and_uri_escaping_survive(self):
        source = self.directory / "views.pdf"
        url = "https://example.org/a)b\\c"
        with pymupdf.open(self.source) as doc:
            doc.xref_set_key(
                doc.pdf_catalog(),
                "Names",
                (f"<</Dests<</Names[(ref12)<</D[{doc[2].xref} 0 R/FitH 170]>>]>>>>"),
            )
            uri_ref = next(
                l["xref"] for l in doc[0].get_links() if l["kind"] == pymupdf.LINK_URI
            )
            doc.xref_set_key(uri_ref, "A/URI", pymupdf.get_pdf_str(url))
            doc.save(source)
        links = PdfLinks.capture(source)
        out = self.output("views-mono.pdf", range(3))
        links.write(out, mode="mono", pages=range(3), translated_pages=set())
        with pymupdf.open(out) as doc:
            actions = [
                doc.xref_get_key(ref, "A/D")[1] for ref, _, _ in doc[0].annot_xrefs()
            ]
            self.assertIn(f"[{doc[2].xref} 0 R/FitH 170]", actions)
            self.assertIn(url, [l.get("uri") for l in doc[0].get_links()])

    def test_relative_uri_keeps_its_document_base_after_assembly(self):
        source = self.directory / "relative.pdf"
        with pymupdf.open(self.source) as doc:
            doc.xref_set_key(
                doc.pdf_catalog(), "URI", "<</Base(https://example.org/papers/)>>"
            )
            ref = next(
                l["xref"] for l in doc[0].get_links() if l["kind"] == pymupdf.LINK_URI
            )
            doc.xref_set_key(ref, "A/URI", "(../figures/figure-2.pdf)")
            doc.save(source)
        out = self.output("relative-mono.pdf", range(3))
        PdfLinks.capture(source).write(
            out, mode="mono", pages=range(3), translated_pages=set()
        )
        with pymupdf.open(out) as doc:
            self.assertIn(
                "https://example.org/figures/figure-2.pdf",
                [l.get("uri") for l in doc[0].get_links()],
            )

    def test_writer_retry_discards_stale_glyph_boxes(self):
        links = self.state()
        row = next(r for r in links.anchors(0, 1) if r[1] > 0)
        links.record_boxes(0, [row])
        new = [0, row[1], 90, 20, 95, 27]
        links.record_boxes(0, [new])
        out = self.output("retried.pdf", range(3))
        links.write(out, mode="mono", pages=range(3), translated_pages={0})
        with pymupdf.open(out) as doc:
            self.assertEqual(
                [list(l["from"]) for l in doc[0].get_links() if "page" in l],
                [[90, 173, 95, 180]],
            )

    def test_vector_badge_grazing_author_name_is_not_a_text_link(self):
        source = self.directory / "byline.pdf"
        profile = "https://orcid.org/0000-0002-3234-7469"
        citation = "https://example.org/paper"
        with pymupdf.open() as doc:
            page = doc.new_page(width=180, height=200)
            page.insert_text((20, 48), "S. Lee", fontsize=11)
            last = page.search_for("e")[-1]
            # A superscript icon's annotation clips the last letter. A small
            # text-only link below it has the same fractional glyph coverage.
            badge = pymupdf.Rect(last.x1 - 2, last.y0 - 3, last.x1 + 10, last.y0 + 10)
            page.draw_circle((badge.tl + badge.br) / 2, 4, fill=(0, 1, 0))
            page.insert_text((20, 98), "S. Lee", fontsize=11)
            for area, uri in ((badge, profile), (badge + (0, 50, 0, 50), citation)):
                page.insert_link({"kind": pymupdf.LINK_URI, "from": area, "uri": uri})
            doc.save(source)
        links = PdfLinks.capture(source)
        anchors = links.anchors(0, 1)
        self.assertEqual(len(anchors), 1)
        self.assertEqual(links.links[0][anchors[0][1]].action, citation)
        links.record_boxes(0, [[0, anchors[0][1], 90, 100, 96, 110]])
        links.write(source, mode="mono", pages=[0], translated_pages={0})
        with pymupdf.open(source) as doc:
            areas = {link["uri"]: link["from"] for link in doc[0].get_links()}
            self.assertLess(abs(areas[profile] - badge), 0.01)
            self.assertEqual(areas[citation], pymupdf.Rect(90, 90, 96, 100))

    def test_hotspots_stay_inside_the_final_visible_crop(self):
        links = self.state()
        row = next(r for r in links.anchors(0, 1) if r[1] > 0)
        links.record_boxes(0, [[0, row[1], 90, 128, 110, 138]])
        out = self.directory / "cropped.pdf"
        with pymupdf.open(self.source) as doc:
            doc[0].set_cropbox(pymupdf.Rect(7, 8, 100, 190))
            doc.save(out)
        links.write(out, mode="mono", pages=range(3), translated_pages={0})
        with pymupdf.open(out) as doc:
            active = doc[0].get_links()
            self.assertEqual(len(active), 1)
            self.assertEqual(active[0]["from"], pymupdf.Rect(83, 54, 93, 64))

    def test_digit_and_email_spacing_joins_without_capturing_another_glyph(self):
        # Xu's two blue digits have 0.69 pt of unpainted side bearing at 5 pt.
        digits = [(123.04, 90.0, 126.78, 95.5), (127.47, 89.9, 131.32, 95.5)]
        self.assertEqual(len(_hotspots(digits)), 1)
        # The low stop arrives after both full-height letters when sorted by top.
        email = [(10, 90, 13, 96), (13.8, 90.1, 14.7, 91.2), (15.5, 90, 19, 96)]
        self.assertEqual(len(_hotspots(email, [])), 1)
        # An unlinked punctuation mark in the very same gap stays outside the link.
        self.assertEqual(len(_hotspots(digits, [(127.1, 93)])), 2)
        self.assertEqual(len(_hotspots([(10, 90, 13, 96), (18, 90, 21, 96)], [])), 2)

    def test_rotated_and_cropped_page_uses_pdf_coordinates_on_both_panels(self):
        from babeldoc.format.pdf.document_il.backend.pdf_assembler import PdfAssembler

        rotated = self.directory / "rotated.pdf"
        with pymupdf.open(self.source) as doc:
            for pg in doc:
                pg.set_cropbox(pymupdf.Rect(7, 9, 166, 184))
                pg.set_rotation(90)
            doc.save(rotated)
        links = PdfLinks.capture(rotated)
        self.report(links)
        out = self.directory / "lr.pdf"
        with pymupdf.open(rotated) as orig, pymupdf.open(rotated) as trans:
            dual = PdfAssembler().create_side_by_side_dual_pdf(
                orig,
                trans,
                str(out),
                SimpleNamespace(dual_translate_first=True, input_file=rotated),
            )
            with dual:
                links.record_spreads(dual, [0, 1, 2], translated_first=True)
                dual.save(out)
        links.write(
            out,
            mode="side_by_side",
            pages=[0, 1, 2],
            translated_pages={0, 2},
            translated_first=True,
        )
        with pymupdf.open(out) as doc:
            original_marker = max(doc[0].search_for("[12]"), key=lambda box: box.x0)
            goto = [l for l in doc[0].get_links() if l["kind"] == pymupdf.LINK_GOTO]
            original = next(
                l
                for l in goto
                if original_marker.contains(
                    l["from"].tl + (l["from"].br - l["from"].tl) / 2
                )
            )
            self.assertEqual(len(goto), 4)
            self.assertGreater(original["to"].x, doc[2].rect.width / 2)
            self.assertTrue(
                all(l["to"].x < doc[2].rect.width / 2 for l in goto if l != original)
            )
