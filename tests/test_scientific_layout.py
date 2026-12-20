"""Exercise PDF glyph geometry through the native paragraph and rendering stages."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pymupdf
from test_translation_layout import LocalTranslator
from test_translation_layout import TranslationConfig
from test_translation_layout import WatermarkOutputMode
from test_translation_layout import YoloBox
from test_translation_layout import YoloResult
from test_translation_layout import translate


class ScientificLayoutTest(unittest.TestCase):
    def render(self, label, spans, replacements=()):
        class Layout:
            def handle_document(self, pages, *_):
                for page in pages:
                    yield (
                        page,
                        YoloResult(
                            {0: label},
                            boxes=[
                                YoloBox(
                                    xyxy=np.array([12.0, 14.0, 370.0, 78.0]),
                                    conf=np.float64(1),
                                    cls=0,
                                )
                            ],
                        ),
                    )

        inputs = []

        class Translator(LocalTranslator):
            def translate(self, text, **kwargs):
                inputs.append(text)
                for original, localized in replacements:
                    text = text.replace(original, localized)
                return (
                    text.replace(
                        "MACHINE learning is widely used in a plethora of fields.",
                        "机器学习用途广泛。",
                    )
                    .replace("Measured indices", "实测折射率")
                    .replace("Optical fibers", "光纤")
                )

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            source = Path(directory) / "paper.pdf"
            with pymupdf.open() as pdf:
                page = pdf.new_page(width=390, height=100)
                for x, y, size, text in spans:
                    page.insert_text((x, y), text, fontsize=size, fontname="tiro")
                pdf.save(source)
            result = translate(
                TranslationConfig(
                    Translator(),
                    source,
                    "en",
                    "zh-CN",
                    Layout(),
                    no_dual=True,
                    translate_references=True,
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
            with pymupdf.open(result.mono_pdf_path) as pdf:
                glyphs = [
                    ch
                    for block in pdf[0].get_text("rawdict")["blocks"]
                    for line in block.get("lines", [])
                    for span in line["spans"]
                    for ch in span["chars"]
                ]
                return inputs, pdf[0].get_text(), glyphs

    def test_drop_cap_varies_with_type_size_and_position(self):
        for x, size, scale in [(22, 8, 2.4), (46, 11, 2.8), (31, 12, 2.2)]:
            with self.subTest(size=size, scale=scale):
                left = (
                    x
                    + pymupdf.get_text_length(
                        "R", fontname="tiro", fontsize=size * scale
                    )
                    + 0.15 * size
                )
                sentence = "Rivers carry sediment across plains."
                inputs, text, _ = self.render(
                    "plain text",
                    [
                        (left, 38, size, "ivers carry sediment"),
                        (left, 38 + 1.15 * size, size, "across plains."),
                        (x, 38 + 1.15 * size, size * scale, "R"),
                    ],
                    [(sentence, "河流携带泥沙流经平原。")],
                )
                self.assertIn(sentence, inputs)
                self.assertIn("河流携带泥沙", text)
                self.assertNotIn("R", text)

    def test_acronym_and_standalone_variable_remain_in_the_body(self):
        inputs, text, _ = self.render(
            "plain text",
            [
                (30, 40, 11, "DNA samples vary with T and pH."),
            ],
            [("samples vary with", "样本随"), (" and ", "和")],
        )
        self.assertTrue(inputs)
        self.assertIn("样本随", text)
        for symbol in ("DNA", "T", "pH"):
            self.assertIn(symbol, text)

    def test_panel_markers_survive_translation_of_indefinite_articles(self):
        inputs, text, _ = self.render(
            "figure_caption",
            [
                (20, 40, 10, "Coastlines: (a) a beach; (b) a cliff."),
            ],
            [("(a)", "(一种)"), ("a beach", "海滩"), ("a cliff", "悬崖")],
        )
        self.assertNotIn("(a)", " ".join(inputs))
        self.assertRegex("".join(text.split()), r"\(a\)海滩.*\(b\)悬崖")

    def test_subfigure_with_numeric_scripts_keeps_both_baselines(self):
        inputs, text, glyphs = self.render(
            "figure_caption",
            [
                (34, 47, 11, "Charge state (b)"),
                (111, 47, 11, "Q"),
                (119, 51, 7, "1"),
                (119, 42, 7, "2"),
                (136, 47, 11, "in plasma"),
            ],
            [("Charge state", "电荷态"), ("in plasma", "在等离子体中")],
        )
        self.assertIn("电荷态", text)
        self.assertIn("等离子体", text)
        self.assertNotIn("Q12", " ".join(inputs))
        points = {ch["c"]: ch["origin"] for ch in glyphs}
        self.assertLess(points["2"][1], points["Q"][1])
        self.assertGreater(points["1"][1], points["Q"][1])
        self.assertAlmostEqual(points["1"][0], points["2"][0], delta=1)

    def test_initial_belongs_to_first_word_with_or_without_drop_cap(self):
        for initial in (
            [(25, 52, 28, "M"), (51.2, 40, 10, "ACHINE")],
            [(51.2, 40, 10, "MACHINE")],
        ):
            with self.subTest(initial=initial):
                inputs, text, _ = self.render(
                    "plain text",
                    initial
                    + [
                        (102, 40, 10, "learning is widely used in a"),
                        (51.2, 52, 10, "plethora of fields."),
                    ],
                )
                self.assertIn(
                    "MACHINE learning is widely used in a plethora of fields.", inputs
                )
                self.assertIn("机器学习用途广泛", text)
                self.assertNotIn("M", text)
                self.assertNotIn("plethora", text)

    def test_caption_keeps_overlapping_scripts_above_and_below_base(self):
        inputs, text, glyphs = self.render(
            "figure_caption",
            [
                (25, 40, 8, "Measured indices (a)"),
                (97, 40, 8, "n"),
                (101.2, 36, 6.8, "y"),
                (101, 43, 6.8, "odd"),
            ],
        )
        self.assertIn("实测折射率", text)
        self.assertNotRegex(" ".join(inputs), r"odd|noy|dd")
        points = {ch["c"]: ch["origin"] for ch in glyphs}
        self.assertLess(points["y"][1], points["n"][1])
        self.assertGreater(points["o"][1], points["n"][1])
        self.assertAlmostEqual(points["y"][0], points["o"][0], delta=1)
        self.assertEqual(text.count("d"), 2)

    def test_reference_numeric_continuation_stays_after_the_title(self):
        inputs, text, _ = self.render(
            "reference_entry:2:0",
            [
                (25, 40, 8, "[2] Y. Author, Optical fibers, Journal, vol. 4,"),
                (38, 48.5, 8, "no. 21, p. 3673, 2010."),
            ],
        )
        self.assertIn("Optical fibers", " ".join(inputs))
        self.assertRegex(
            " ".join(text.split()),
            r"\[2\]\s*Y\. Author.*光纤.*no\. 21, p\. 3673, 2010\.",
        )

    def test_inline_formula_does_not_reuse_overlapping_source_space_after_translation(self):
        prefix = "Measured indices "
        space_start = 25 + pymupdf.get_text_length(prefix, fontname="tiro", fontsize=10)
        space_width = pymupdf.get_text_length(" ", fontname="tiro", fontsize=10)
        base_width = pymupdf.get_text_length("x", fontname="tiro", fontsize=10)
        overlap = -space_width + 0.01
        for translated, gap, expected in [
            ("实测折射率", overlap, 0),
            ("实测折射率", 1.25, 1.25),
            ("实测折射率，", overlap, overlap),
        ]:
            with self.subTest(translated=translated, gap=gap):
                base_start = space_start + space_width + gap
                inputs, text, glyphs = self.render(
                    "plain text",
                    [
                        (25, 40, 10, prefix),
                        (space_start, 40, 10, " "),
                        (base_start, 40, 10, "x"),
                        (base_start + base_width, 42.5, 7, "1"),
                        (base_start + 13, 40, 10, "in plasma."),
                    ],
                    [(prefix, translated), ("in plasma.", "的数值。")],
                )
                self.assertNotIn("x1", " ".join(inputs))
                self.assertEqual("".join(text.split()), translated + "x1的数值。")
                by_text = {glyph["c"]: glyph for glyph in glyphs}
                base = by_text["x"]["origin"]
                subscript = by_text["1"]["origin"]
                self.assertAlmostEqual(base[0] - by_text[translated[-1]]["bbox"][2], expected, delta=0.05)
                self.assertAlmostEqual(subscript[0] - base[0], base_width, delta=0.05)
                self.assertAlmostEqual(subscript[1] - base[1], 2.5, delta=0.05)
