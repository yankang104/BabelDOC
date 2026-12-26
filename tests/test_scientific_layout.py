"""Exercise PDF glyph geometry through the native paragraph and rendering stages."""

import re
import tempfile
import unittest
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pymupdf
from test_translation_layout import LocalTranslator
from test_translation_layout import TranslationConfig
from test_translation_layout import WatermarkOutputMode
from test_translation_layout import YoloBox
from test_translation_layout import YoloResult
from test_translation_layout import translate


class ScientificLayoutTest(unittest.TestCase):
    def assert_formula_input(self, inputs, expected):
        # Only the allocated IDs may vary. Even identical formulas need distinct IDs.
        self.assertEqual(len(inputs), 1, inputs)
        opening = r'<f id="([1-9][0-9]*)">'
        ids = re.findall(opening, inputs[0])
        self.assertEqual(len(set(ids)), expected.count("<f>"), inputs)
        self.assertEqual(re.sub(opening, "<f>", inputs[0]), expected)

    def render(self, label, spans, replacements=(), *, regions=((12, 14, 370, 78),), math_font=False, fraction_bars=()):
        class Layout:
            def handle_document(self, pages, *_):
                for page in pages:
                    yield (
                        page,
                        YoloResult(
                            {0: label},
                            boxes=[
                                YoloBox(
                                    xyxy=np.array(region, dtype=float),
                                    conf=np.float64(1),
                                    cls=0,
                                )
                                for region in regions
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
                if math_font:
                    page.insert_font(fontname="Math", fontbuffer=pymupdf.Font("tiro").buffer)
                for x, y, size, text in spans:
                    page.insert_text((x, y), text, fontsize=size, fontname="Math" if math_font else "tiro")
                for start, end in fraction_bars:
                    page.draw_line(start, end, width=0.4)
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
                if fraction_bars:
                    self.assertEqual(len(pdf[0].get_drawings()), len(fraction_bars))
                glyphs = [
                    ch
                    for block in pdf[0].get_text("rawdict")["blocks"]
                    for line in block.get("lines", [])
                    for span in line["spans"]
                    for ch in span["chars"]
                ]
                text = pdf[0].get_text()
                self.assertNotIn("<f id=", text)
                self.assertNotIn("</f>", text)
                return inputs, text, glyphs

    def test_subscript_comma_at_body_boundary_preserves_sentence_and_next_line(self):
        lead = "Measured indices n"
        indices = "eff,min"
        start = 25 + pymupdf.get_text_length(lead, fontname="tiro", fontsize=10)
        end = start + pymupdf.get_text_length(indices, fontname="tiro", fontsize=7)
        inputs, text, glyphs = self.render(
            "plain text",
            [
                (25, 40, 10, lead),
                (start, 42.5, 7, indices),
                (end, 40, 10, " in plasma."),
                (25, 51.5, 10, "Optical fibers transmit light."),
            ],
            [("in plasma.", "在等离子体中。"), ("transmit light.", "传输光。")],
            regions=((12, 14, 370, 41), (12, 42, 370, 78)),
        )
        self.assertEqual(len(inputs), 2, inputs)
        self.assert_formula_input(inputs[:1], "Measured indices <f>n_(eff,min)</f> in plasma.")
        self.assertIn("neff,min在等离子体中。光纤传输光。", "".join(text.split()))
        points = {glyph["c"]: glyph["origin"] for glyph in glyphs}
        for character in "efmi":
            self.assertAlmostEqual(points[character][1], points[","][1], delta=0.1)
        self.assertGreater(points["光"][1] - points["在"][1], 10)

    def test_interleaved_script_glyphs_are_grouped_by_baseline(self):
        lead = "Measured indices n"
        start = 25 + pymupdf.get_text_length(lead, fontname="tiro", fontsize=10)
        inputs, text, glyphs = self.render(
            "plain text",
            [
                (25, 40, 10, lead),
                (start, 42.5, 7, "even"),
                (start + 0.1, 36.5, 7, "x"),
                (start + 17, 40, 10, "in plasma."),
            ],
            [("in plasma.", "在等离子体中。")],
        )
        self.assert_formula_input(inputs, "Measured indices <f>n_(even)^(x)</f> in plasma.")
        self.assertNotIn("_", text)
        origins = {glyph["c"]: glyph["origin"] for glyph in glyphs}
        self.assertAlmostEqual(origins["e"][1] - origins["x"][1], 6, delta=0.1)

    def test_formula_and_variables_keep_their_meaning_inside_one_marker(self):
        for sentence, expected in [
            ("x > 0 and x < 0", "x > <f>0</f> and x < <f>0</f>"),
            ("f(x) > 0 and f(x) < 0", "<f>f(x) &gt; 0</f> and <f>f(x) &lt; 0</f>"),
            ("U and i in a fiber", "<f>U</f> and <f>i</f> in a fiber"),
            ("E=mc²", "<f>E=mc²</f>"),
            ("y = (x + 2)/3", "<f>y = (x + 2)/3</f>"),
            ("h = f(g(x, y), z + 1)", "<f>h = f(g(x, y), z + 1)</f>"),
        ]:
            with self.subTest(sentence=sentence):
                inputs, text, _ = self.render("plain text", [(25, 40, 10, f"Measured indices for {sentence}.")])
                self.assert_formula_input(inputs, f"Measured indices for {expected}.")
                self.assertEqual("".join(text.split()), f"实测折射率for{sentence.replace(' ', '')}.")

    def test_nested_formulas_keep_all_operands_and_unicode_powers(self):
        for expression in ["y = ((x + 2)/(x - 1))²", "σ = √(x² + y²)", "S = ∑(x_i - y_i)²", "0 ≤ i < n"]:
            with self.subTest(expression=expression):
                inputs, text, _ = self.render(
                    "plain text", [(25, 40, 10, f"Measured indices for {expression}.")], math_font=True,
                )
                self.assert_formula_input(inputs, f"Measured indices for <f>{escape(expression)}</f>.")
                self.assertIn(expression.replace(" ", ""), "".join(text.split()))

    def test_set_braces_remain_source_glyphs_inside_one_marker(self):
        for expression in ["S = {1, 2, 3}", "{x : x > 0}", "{h(z)(x)}"]:
            with self.subTest(expression=expression):
                inputs, text, _ = self.render("plain text", [(25, 40, 10, f"Measured indices for {expression}.")])
                self.assert_formula_input(inputs, f"Measured indices for <f>{escape(expression)}</f>.")
                self.assertIn(expression.replace(" ", ""), "".join(text.split()))

    def test_stacked_fraction_keeps_the_bar_and_superscript_in_the_numerator(self):
        lead = "Measured indices for f(x) +"
        start = 26 + pymupdf.get_text_length(lead, fontname="tiro", fontsize=10)
        for heights in [(37.5,), (37.5, 37.5), (37.5, 37.7)]:
            with self.subTest(heights=heights):
                inputs, text, glyphs = self.render(
                    "plain text",
                    [(25, 40, 10, lead), (start, 35.5, 7, "log"), (start + 9, 33, 5, "2"),
                     (start + 12, 35.5, 7, "(x+1)"), (start + 12, 44.5, 7, "5")],
                    fraction_bars=[((start, height), (start + 28, height)) for height in heights],
                )
                self.assert_formula_input(inputs, "Measured indices for <f>f(x) +(log^(2)(x+1))/(5)</f>")
                self.assertEqual("".join(inputs).count("log"), 1)
                self.assertIn("实测折射率", text)
                origins = {glyph["c"]: glyph["origin"] for glyph in glyphs}
                self.assertLess(origins["2"][1], origins["g"][1])
                self.assertLess(origins["g"][1], origins["5"][1])

    def test_reference_title_shows_identifier_but_preserves_metadata(self):
        inputs, text, _ = self.render(
            "reference_entry:1:0", [(25, 40, 10, 'Chen, A. "Fiber9set: Measured indices" 2024')],
        )
        self.assert_formula_input(inputs, "<ref-part-0><ref-0/><f>Fiber9set</f>: Measured indices<ref-1/></ref-part-0>")
        self.assertEqual("".join(text.split()), 'Chen,A."Fiber9set:实测折射率"2024')

    def test_scientific_threshold_and_subscript_are_one_object(self):
        lead = "Measured indices for ∆n"
        subscript = "eff,min"
        relation = " > 1.0 × 10"
        font = pymupdf.Font("tiro")
        subscript_start = 25 + font.text_length(lead, fontsize=10)
        relation_start = subscript_start + font.text_length(subscript, fontsize=7)
        power_start = relation_start + font.text_length(relation, fontsize=10)
        inputs, text, glyphs = self.render(
            "plain text",
            [(25, 40, 10, lead), (subscript_start, 42.5, 7, subscript),
             (relation_start, 40, 10, relation), (power_start, 36.5, 7, "−3")],
            math_font=True,
        )
        self.assert_formula_input(inputs, "Measured indices for <f>∆n_(eff,min) &gt; 1.0 × 10^(−3)</f>")
        self.assertIn("∆neff,min>1.0×10−3", "".join(text.split()))
        origins = {glyph["c"]: glyph["origin"] for glyph in glyphs}
        self.assertAlmostEqual(origins[","][1] - origins["3"][1], 6, delta=0.1)

    def test_function_unit_and_repeated_variable_remain_readable(self):
        sentence = "Measured indices for f(x) in g/L and U and U."
        inputs, text, _ = self.render("plain text", [(25, 40, 10, sentence)])
        self.assert_formula_input(inputs, "Measured indices for <f>f(x)</f> in <f>g/L</f> and <f>U</f> and <f>U</f>.")
        self.assertEqual(text.count("U"), 2)

    def test_matrix_separators_and_transpose_keep_their_roles(self):
        font = pymupdf.Font("tiro")
        position = 25
        spans = []
        for value, baseline, size in [
            ("Measured indices for X = [∆λ", 40, 10), ("1,", 42, 7),
            (" ∆λ", 40, 10), ("2,", 42, 7), (" ∆λ", 40, 10), ("3", 42, 7),
            ("]", 40, 10), ("T", 36, 7),
        ]:
            spans.append((position, baseline, size, value))
            position += font.text_length(value, fontsize=size)
        inputs, text, glyphs = self.render("plain text", spans, math_font=True)
        self.assert_formula_input(inputs, "Measured indices for <f>X = [∆λ₁, ∆λ₂, ∆λ₃]^(T)</f>")
        self.assertIn("X=[∆λ1,∆λ2,∆λ3]T", "".join(text.split()))
        origins = {glyph["c"]: glyph["origin"] for glyph in glyphs}
        self.assertAlmostEqual(origins[","][1] - origins["T"][1], 6, delta=0.1)

    def test_predicted_and_actual_values_differ_by_the_accent(self):
        font = pymupdf.Font("tiro")
        lead = "Measured indices for k"
        base = 25 + font.text_length(lead, fontsize=10)
        joining = " and k"
        prediction = base + 4 + font.text_length(joining, fontsize=10)
        inputs, text, glyphs = self.render("plain text", [
            (25, 40, 10, lead), (base, 42, 7, "i"), (base + 4, 40, 10, joining),
            (prediction - 4, 38, 10, "ˆ"), (prediction, 42, 7, "i"),
        ], math_font=True)
        self.assert_formula_input(inputs, "Measured indices for <f>k_(i)</f> and <f>k̂_(i)</f>")
        self.assertEqual(text.count("ˆ"), 1)
        letters = [glyph for glyph in glyphs if glyph["c"] == "k"]
        accent = next(glyph for glyph in glyphs if glyph["c"] == "ˆ")
        self.assertAlmostEqual(accent["origin"][0] - letters[-1]["origin"][0], 1, delta=0.2)

    def test_unit_exponent_survives_in_prose_and_protected_quantities(self):
        for relation in ("was", "="):
            with self.subTest(relation=relation):
                inputs, text, _ = self.render(
                    "plain text", [(25, 40, 10, f"The acceleration {relation} 1 m/s².")],
                    [("The acceleration", "加速度")],
                )
                self.assertEqual(len(inputs), 1)
                self.assertIn("m/s²", inputs[0])
                self.assertIn("加速度", text)
                self.assertIn("1m/s²", "".join(text.split()))

    def test_spaced_decimal_keeps_only_its_own_digits_before_a_comma(self):
        inputs, text, _ = self.render(
            "plain text",
            [(25, 40, 10, "Measured indices above 0. 950, 1 and 2.")],
            [("above", "高于"), ("and", "和")],
        )
        # The source contains a printed space. Neither serialization nor
        # typesetting should delete a glyph from the recognized object.
        self.assert_formula_input(inputs, "Measured indices above <f>0. 950</f>, <f>1</f> and <f>2</f>.")
        self.assertIn("0. 950", text.replace("\xa0", " "))
        self.assertEqual("".join(text.split()), "实测折射率高于0.950,1和2.")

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
        self.assert_formula_input(inputs, "DNA samples vary with <f>T</f> and pH.")
        self.assertIn("样本随", text)
        for symbol in ("DNA", "T", "pH"):
            self.assertIn(symbol, text)

    def test_panel_markers_survive_translation_of_indefinite_articles(self):
        inputs, text, _ = self.render(
            "figure_caption",
            [
                (20, 40, 10, "Coastlines: (a) a beach; (b) a cliff."),
            ],
            [("a beach", "海滩"), ("a cliff", "悬崖")],
        )
        self.assert_formula_input(inputs, "Coastlines: <f>(a)</f> a beach; <f>(b)</f> a cliff.")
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
        self.assert_formula_input(inputs, "Charge state <f>(b) Q₁^(2)</f> in plasma")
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
        self.assert_formula_input(inputs, "Measured indices <f>(a) n_(odd)^(y)</f>")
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
                self.assert_formula_input(inputs, "Measured indices <f>x₁</f> in plasma.")
                self.assertEqual("".join(text.split()), translated + "x1的数值。")
                by_text = {glyph["c"]: glyph for glyph in glyphs}
                base = by_text["x"]["origin"]
                subscript = by_text["1"]["origin"]
                self.assertAlmostEqual(base[0] - by_text[translated[-1]]["bbox"][2], expected, delta=0.05)
                self.assertAlmostEqual(subscript[0] - base[0], base_width, delta=0.05)
                self.assertAlmostEqual(subscript[1] - base[1], 2.5, delta=0.05)
