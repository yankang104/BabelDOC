import tempfile
import unittest
from pathlib import Path

import numpy as np
import pymupdf
from babeldoc.docvision.base_doclayout import YoloBox
from babeldoc.docvision.base_doclayout import YoloResult
from babeldoc.format.pdf.pdf_links import Destination
from babeldoc.format.pdf.pdf_links import PdfLinks
from test_translation_layout import LocalTranslator
from test_translation_layout import TranslationConfig
from test_translation_layout import WatermarkOutputMode
from test_translation_layout import translate


class AutomaticCrossReferenceTest(unittest.TestCase):
    def test_large_label_and_wrapped_number_need_layout_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "currents.pdf"
            with pymupdf.open() as doc:
                page = doc.new_page(width=440, height=340)
                page.insert_text((28, 44), "For the tidal range see Table", fontsize=10)
                page.insert_text((28, 57), "XIV in the supplement.", fontsize=10)
                page.insert_text((28, 80), "See Table 14 and Figure 7.", fontsize=10)
                # Adjacent text objects may belong to separate columns.
                page.insert_text((28, 110), "Also see Table", fontsize=10)
                page.insert_text((245, 123), "XIV unrelated heading", fontsize=10)
                page.insert_text((28, 165), "Figure 7 shows a comparison.", fontsize=10)
                label = "TABLE XIV"
                page.insert_text((28, 215), label, fontsize=12)
                page.insert_text(
                    (28 + pymupdf.get_text_length(label, fontsize=12), 215),
                    " Seasonal ranges",
                    fontsize=9,
                )
                doc.save(source)
            state = PdfLinks.capture(source)
            with pymupdf.open(source) as doc:
                page = doc[0]
                links = list(state.links[0].values())
                self.assertEqual(len(links), 2)
                self.assertEqual(links[0].action, links[1].action)
                self.assertAlmostEqual(links[0].action.point[0], 28, delta=1)
                # Full font boxes can touch the preceding row. Check all four
                # coordinates against the intended glyphs, including the width.
                for link, expected in zip(links, ["XIV", "Table 14"], strict=True):
                    rect = link.area * page.transformation_matrix
                    found = page.search_for(expected)[0]
                    for actual, wanted in zip(rect, found, strict=True):
                        self.assertAlmostEqual(actual, wanted, delta=0.01)

    def test_separate_label_and_caption_share_a_baseline(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "coast.pdf"
            with pymupdf.open() as doc:
                page = doc.new_page()
                page.insert_text((50, 60), "See Fig. 27 and Fig. 36.")
                label = "Fig. 27."
                page.insert_text((50, 150), label)
                page.insert_text(
                    (50 + pymupdf.get_text_length(label) + 12, 150), "Tidal changes"
                )
                page.insert_text((50, 210), "Fig. 36.")
                page.insert_text((50, 230), "A separate paragraph.")
                doc.save(source)
            state = PdfLinks.capture(source)
            self.assertEqual(len(state.links[0]), 1)
            target = next(iter(state.links[0].values())).action
            self.assertEqual(target.page, 0)
            self.assertAlmostEqual(target.point[0], 50, delta=1)

    def test_translated_figure_citation_remains_clickable(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "translated-cross-reference.pdf"
            translation_inputs = []
            with pymupdf.open() as doc:
                body = doc.new_page(width=360, height=240)
                body.insert_text((28, 45), "See Fig. 1.")
                caption = doc.new_page(width=360, height=240)
                caption.insert_text((28, 45), "Fig. 1. Fiber layout")
                doc.save(source)

            class Layout:
                def handle_document(self, pages, *_):
                    for page_index, page in enumerate(pages):
                        label = "plain text" if page_index == 0 else "figure_caption"
                        yield (
                            page,
                            YoloResult(
                                {0: label},
                                boxes=[
                                    YoloBox(
                                        xyxy=np.array([20.0, 20.0, 320.0, 65.0]),
                                        conf=np.float64(1),
                                        cls=0,
                                    )
                                ],
                            ),
                        )

            class Translator(LocalTranslator):
                def translate(self, text, **kwargs):
                    translation_inputs.append(text)
                    return (
                        text.replace("See ", "见")
                        .replace("Fig", "图")
                        .replace("Fiber layout", "光纤结构")
                    )

            result = translate(
                TranslationConfig(
                    Translator(),
                    source,
                    "en",
                    "zh-CN",
                    Layout(),
                    no_dual=True,
                    output_dir=directory,
                    working_dir=Path(directory) / "work",
                    pool_max_workers=1,
                    watermark_output_mode=WatermarkOutputMode.NoWatermark,
                    disable_same_text_fallback=True,
                    auto_extract_glossary=False,
                    use_rich_pbar=False,
                    skip_scanned_detection=True,
                    skip_clean=True,
                )
            )

            with pymupdf.open(result.mono_pdf_path) as translated:
                links = [
                    link
                    for link in translated[0].get_links()
                    if link["kind"] == pymupdf.LINK_GOTO
                ]
                self.assertEqual(len(links), 1)
                self.assertEqual(links[0]["page"], 1)
                translated_marker = translated[0].search_for("图")
                self.assertTrue(
                    translated_marker,
                    f"quality={result.quality}, inputs={translation_inputs!r}, text={translated[0].get_text()!r}",
                )
                self.assertTrue(links[0]["from"].intersects(translated_marker[0]))
                number = translated[0].search_for("1")[0]
                self.assertIn((number.tl + number.br) / 2, links[0]["from"])
                preceding = translated[0].search_for("见")[0]
                self.assertNotIn((preceding.tl + preceding.br) / 2, links[0]["from"])
                self.assertFalse(translated[1].get_links())

    def test_zero_endpoint_interval_does_not_link_to_the_first_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "intervals.pdf"
            with pymupdf.open() as doc:
                page = doc.new_page()
                page.insert_text((28, 45), "Normalised to the range [0,1] using its minimum.")
                page.insert_text((28, 65), "Compare [0, 2] with the sources [1,2].")
                page.insert_text((28, 85), "Original link [0,1].")
                page.insert_link(
                    {
                        "kind": pymupdf.LINK_URI,
                        "from": page.search_for("[0,1]")[-1],
                        "uri": "https://example.org/interval",
                    }
                )
                references = doc.new_page()
                references.insert_text((28, 45), "References")
                references.insert_text((28, 65), "[1] First source")
                references.insert_text((28, 85), "[2] Second source")
                doc.save(source)
            links = PdfLinks.capture(source)
            self.assertEqual(len(links.links[0]), 3)
            publisher, first, second = links.links[0].values()
            self.assertEqual(publisher.action, "https://example.org/interval")
            with pymupdf.open(source) as doc:
                citation = doc[0].search_for("[1,2]")[0]
                citation_with_transform_tolerance = pymupdf.Rect(
                    citation.x0 - 0.001,
                    citation.y0 - 0.001,
                    citation.x1 + 0.001,
                    citation.y1 + 0.001,
                )
                for link in (first, second):
                    self.assertEqual(link.action.page, 1)
                    self.assertIn(
                        link.area * doc[0].transformation_matrix,
                        citation_with_transform_tolerance,
                    )
                self.assertNotEqual(first.action, second.action)

    def test_wrapped_figure_at_sentence_end_keeps_both_mentions(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "wrapped-figure.pdf"
            with pymupdf.open() as doc:
                page = doc.new_page()
                page.insert_text((28, 45), "The profiles are presented in", fontsize=10)
                page.insert_text((28, 57), "Fig. 2. In these calculations, ...", fontsize=10)
                page = doc.new_page()
                page.insert_text((40, 90), "Fig. 2. Calculated spectra", fontsize=9)
                page = doc.new_page()
                page.insert_text((28, 45), "Results as shown in Fig. 2. As before, ...")
                doc.save(source)
            links = PdfLinks.capture(source)
            self.assertFalse(links.links.get(1))
            with pymupdf.open(source) as doc:
                for index in [0, 2]:
                    (link,) = links.links[index].values()
                    self.assertEqual(link.action.page, 1)
                    self.assertAlmostEqual(link.action.point[0], 40, delta=0.01)
                    actual = link.area * doc[index].transformation_matrix
                    self.assertLess(abs(actual - doc[index].search_for("Fig. 2")[0]), 0.01)

    def test_reordered_abbreviation_stop_does_not_link_a_later_citation(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "figure.pdf"
            output = Path(directory) / "reflowed.pdf"
            with pymupdf.open() as doc:
                page = doc.new_page()
                page.insert_text((28, 45), "See Fig. 1(d) [36,37].")
                doc.new_page().insert_text((28, 90), "Fig. 1. Designs")
                doc.save(source)
            links = PdfLinks.capture(source)
            (anchor,) = links.links[0]
            with pymupdf.open() as doc:
                page = doc.new_page()
                page.insert_text((200, 45), "Figure 1(d)", fontsize=10)
                page.insert_text((28, 60), "[36,37]. Next", fontsize=10)
                label = page.search_for("Figure 1(d)")[0]
                # A translated abbreviation can move its stop and trailing space
                # past another citation with the original figure anchor intact.
                stop = page.search_for(". ")[0]
                to_pdf = ~page.transformation_matrix
                doc.new_page().insert_text((28, 90), "Fig. 1. Designs")
                doc.save(output)
            links.record_boxes(
                0, [[0, anchor, *(box * to_pdf)] for box in (label, stop)]
            )
            links.write(output, mode="mono", pages=[0, 1], translated_pages={0})
            with pymupdf.open(output) as doc:
                (jump,) = doc[0].get_links()
                self.assertEqual(jump["page"], 1)
                self.assertLess(abs(jump["from"] - label), 0.01)

    def test_only_visible_glyphs_split_adjacent_citation_boxes(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "citation-gaps.pdf"
            with pymupdf.open() as doc:
                page = doc.new_page()
                page.insert_text((28, 45), "See Fig. 1 and Fig.1.", fontsize=10)
                page.insert_text((28, 95), "Fig. 1. Example", fontsize=10)
                doc.save(source)
                # The space and the period have the same width in Helvetica.
                # Neither gap is part of the writer's reported link boxes.
                to_pdf = ~page.transformation_matrix
                first_label = page.search_for("Fig.")[0]
                second_label = page.search_for("Fig")[1]
                first_digit, second_digit = page.search_for("1")[:2]
            links = PdfLinks.capture(source)
            first, second = links.links[0]
            links.record_boxes(
                0,
                [
                    [0, first, *(first_label * to_pdf)],
                    [0, first, *(first_digit * to_pdf)],
                    [0, second, *(second_label * to_pdf)],
                    [0, second, *(second_digit * to_pdf)],
                ],
            )
            links.write(source, mode="mono", pages=[0], translated_pages={0})
            with pymupdf.open(source) as doc:
                areas = sorted(
                    (link["from"] for link in doc[0].get_links()), key=lambda r: r.x0
                )
                self.assertEqual(len(areas), 3)
                expected = [first_label | first_digit, second_label, second_digit]
                for actual, wanted in zip(areas, expected, strict=True):
                    self.assertLess(abs(actual - wanted), 0.01)

    def test_repeated_sources_share_a_target_and_publisher_links_win(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "repeated.pdf"
            with pymupdf.open() as doc:
                page = doc.new_page()
                page.insert_text((28, 45), "See Fig. 1, Fig. 1, Fig. 1 and [2].")
                page.insert_link(
                    {
                        "kind": pymupdf.LINK_URI,
                        "from": page.search_for("1")[0],
                        "uri": "https://example.org/one",
                    }
                )
                page.insert_text((28, 85), "Fig. 1. Caption")
                page.insert_text((28, 110), "References")
                page.insert_text((28, 130), "2. Example citation")
                page.set_rotation(90)
                doc.save(source)
            state = PdfLinks.capture(source)
            self.assertEqual(len(state.links[0]), 4)
            self.assertEqual(len(state.destination_anchors[0]), 2)
            uri, first, second, citation = state.links[0].values()
            self.assertEqual(uri.action, "https://example.org/one")
            self.assertEqual(first.action, second.action)
            self.assertNotEqual(first.action, citation.action)
            self.assertLess(first.area.x1, second.area.x0)

    def test_figures_tables_equations_and_references_become_internal_links(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "cross-references.pdf"
            output = Path(directory) / "output.pdf"
            with pymupdf.open() as doc:
                body = doc.new_page(width=360, height=240)
                body.insert_text((28, 45), "See Fig. 1, Table 1, Eq. (1), and [1].")
                caption = doc.new_page(width=360, height=240)
                caption.insert_text((28, 45), "Fig. 1. Fiber layout")
                caption.insert_text((28, 90), "TABLE I")
                caption.insert_text((28, 140), "(1)")
                references = doc.new_page(width=360, height=240)
                references.insert_text((28, 45), "References")
                references.insert_text((28, 75), "[1] A. Author, Example title, 2023.")
                doc.save(source)

            links = PdfLinks.capture(source)
            body_links = links.links[0]
            self.assertEqual(len(body_links), 4)
            self.assertFalse(links.links.get(1))
            self.assertFalse(links.links.get(2))
            self.assertEqual(
                {
                    link.action.page
                    for link in body_links.values()
                    if isinstance(link.action, Destination)
                },
                {1, 2},
            )

            with pymupdf.open(source) as original, pymupdf.open() as translated:
                translated.insert_pdf(original)
                translated.save(output)
            links.write(output, mode="mono", pages=[0, 1, 2], translated_pages=set())

            with pymupdf.open(output) as result:
                jumps = [
                    link
                    for link in result[0].get_links()
                    if link["kind"] == pymupdf.LINK_GOTO
                ]
                self.assertEqual(len(jumps), 4)
                self.assertEqual(sorted(link["page"] for link in jumps), [1, 1, 1, 2])
                self.assertTrue(all(link["from"].is_valid for link in jumps))

    def test_body_mentions_without_matching_targets_stay_unlinked(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "missing-targets.pdf"
            with pymupdf.open() as doc:
                page = doc.new_page(width=360, height=240)
                page.insert_text((28, 45), "See Fig. 9, Table 8, Eq. (7), and [99].")
                doc.save(source)

            links = PdfLinks.capture(source)

            self.assertFalse(links.links)


if __name__ == "__main__":
    unittest.main()
