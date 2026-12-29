"""Exercise inline formula identities through the native pipeline and PDF writer."""

import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf
import test_translation_layout as layout
from babeldoc.format.pdf import high_level
from babeldoc.format.pdf import translation_config

ONE = re.compile(r'<f id="([1-9][0-9]*)">1</f>')
FIGURE = "https://example.test/figure"
TABLE = "https://example.test/table"
SOURCE = "See Figure 1, compare Figure 1, then check Figure 1."
TRANSLATED = "复核图1，比较图1，以图1为准。"


def write_source(path):
    # All three links point to the same figure. Colour is the independent
    # witness of which original glyph the writer actually moved to each slot.
    with pymupdf.open() as doc:
        page = doc.new_page(width=340, height=180)
        x = 25
        for text, color in [
            ("See Figure ", (0, 0, 0)),
            ("1", (1, 0, 0)),
            (", compare Figure ", (0, 0, 0)),
            ("1", (0, 1, 0)),
            (", then check Figure ", (0, 0, 0)),
            ("1", (0, 0, 1)),
            (".", (0, 0, 0)),
        ]:
            page.insert_text((x, 40), text, fontsize=10, color=color)
            x += pymupdf.get_text_length(text, fontsize=10)
        page.insert_text((25, 90), "Consult Table 1 for details.", fontsize=10)
        for area, uri in zip(page.search_for("1"), [FIGURE] * 3 + [TABLE], strict=True):
            page.insert_link({"kind": pymupdf.LINK_URI, "from": area, "uri": uri})
        doc.save(path)


class FormulaTranslator(layout.LocalTranslator):
    def __init__(self, damage=None, repair=False, table_tag=None):
        self.damage = damage
        self.repair = repair
        self.batches = []
        self.singles = []
        self.table_tag = table_tag

    def llm_translate(self, prompt, rate_limit_params=None, **kwargs):
        if "## Here is the input:" in prompt:
            rows = json.loads(prompt.rsplit("## Here is the input:", 1)[1])
            self.batches.append([row["input"] for row in rows])
            for row in rows:
                if "Consult Table" in row["input"] and (
                    tag := ONE.search(row["input"])
                ):
                    self.table_tag = tag[0]
        else:
            self.singles.append(
                prompt.rsplit("Now translate the following text:", 1)[1].strip()
            )
        return super().llm_translate(prompt, rate_limit_params, **kwargs)

    def translate(self, text, **kwargs):
        tags = [m[0] for m in ONE.finditer(text)]
        if "Consult Table" in text and len(tags) == 1:
            return f"详见表{tags[0]}。"
        if len(tags) != 3:
            return text  # Inspect a malformed outbound request in the test, outside the callback.
        first, second, third = tags
        if self.damage and not (self.repair and self.singles):
            first = self.damage(first, second, self.table_tag)
        return f"复核图{third}，比较图{second}，以图{first}为准。"


class IsolatedFormulaCacheTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for module in (translation_config, high_level):
            self.enterContext(patch.object(module, "CACHE_FOLDER", self.root / "cache"))


class InlineFormulaTagsTest(IsolatedFormulaCacheTest):
    def setUp(self):
        super().setUp()
        self.source = self.root / "figures.pdf"
        write_source(self.source)

    def run_translation(self, translator, *, batch=True, lang_in="en"):
        cache = layout.BodyCache()
        config = layout.TranslationConfig(
            translator,
            self.source,
            lang_in,
            "zh-CN",
            layout.FixedLayout(),
            body_cache=cache,
            output_dir=self.root,
            working_dir=self.root / "work",
            no_dual=True,
            auto_extract_glossary=False,
            use_rich_pbar=False,
            skip_scanned_detection=True,
            skip_clean=True,
            pool_max_workers=1,
        )
        with patch(
            "babeldoc.format.pdf.high_level.translator_supports_llm", return_value=batch
        ):
            result = layout.translate(config)
        if batch:
            sizes = [1, 1] if lang_in == "en" else [2]
            self.assertEqual([len(rows) for rows in translator.batches], sizes)
            inputs = [text for rows in translator.batches for text in rows]
        else:
            self.assertEqual(translator.batches, [])
            inputs = translator.singles
        self.assertEqual(len(inputs), 2)
        figures = next(text for text in inputs if "See Figure" in text)
        table = next(text for text in inputs if "Consult Table" in text)
        self.assertEqual(ONE.sub("1", figures), SOURCE)
        self.assertEqual(ONE.sub("1", table), "Consult Table 1 for details.")
        self.assertEqual(len(ONE.findall(figures)), 3, figures)
        self.assertEqual(len(ONE.findall(table)), 1, table)
        self.assertEqual(len(set(ONE.findall(figures + table))), 4)
        return result, cache, figures

    def assert_pdf(self, result, *, fallback=False):
        self.assertEqual(
            result.quality,
            {
                "outcome": "partial" if fallback else "complete",
                "translated": 1 if fallback else 2,
                "unresolved": int(fallback),
                "pages": [1] if fallback else [],
            },
        )
        with pymupdf.open(result.mono_pdf_path) as doc:
            page = doc[0]
            expected = (SOURCE if fallback else TRANSLATED) + "详见表1。"
            self.assertEqual(
                "".join(page.get_text().split()), expected.replace(" ", "")
            )
            original = [0xFF0000, 0x00FF00, 0x0000FF]
            colors = (original if fallback else original[::-1]) + [0]
            links = page.get_links()
            self.assertEqual(len(links), 4)
            for area, uri, color in zip(
                page.search_for("1"), [FIGURE] * 3 + [TABLE], colors, strict=True
            ):
                # Rasterize the actual output so an invisible text layer cannot pass.
                ink = page.get_pixmap(clip=area, matrix=pymupdf.Matrix(4, 4))
                self.assertIn(color.to_bytes(3, "big"), ink.color_count(colors=True))
                center = (area.tl + area.br) / 2
                self.assertEqual(
                    [link["uri"] for link in links if center in link["from"]], [uri]
                )

    def test_three_identical_figure_mentions_keep_their_original_glyphs(self):
        requests = []
        for batch, lang_in in ((True, "en"), (True, "auto"), (False, "en")):
            with self.subTest(batch=batch, lang_in=lang_in):
                translator = FormulaTranslator()
                result, _, figures = self.run_translation(translator, batch=batch, lang_in=lang_in)
                requests.append(figures)
                self.assertEqual(len(translator.singles), 0 if batch else 2)
                self.assert_pdf(result)
        self.assertEqual(requests, [requests[0]] * 3)

    def test_only_bad_row_retries_with_the_same_ids_and_can_recover(self):
        for lang_in in ("en", "auto"):
            with self.subTest(lang_in=lang_in):
                translator = FormulaTranslator(
                    lambda _first, second, _other: second, repair=True
                )
                result, _, figures = self.run_translation(translator, lang_in=lang_in)
                self.assertEqual(translator.singles, [figures])
                self.assert_pdf(result)

    def test_bad_reply_twice_replays_only_the_source_row_with_its_links(self):
        baseline = FormulaTranslator()
        self.run_translation(baseline)
        self.assertRegex(baseline.table_tag, ONE)
        for name, damage in {
            "missing": lambda _first, _second, _other: "",
            "bare_value": lambda _first, _second, _other: "1",
            "changed_value": lambda first, _second, _other: first.replace(">1<", ">2<"),
            "duplicate": lambda first, _second, _other: first * 2,
            "duplicate_same_count": lambda _first, second, _other: second,
            "id_from_another_row": lambda _first, _second, other: other,
            "leading_zero": lambda first, _second, _other: first.replace(
                'id="', 'id="0'
            ),
            "extra_attribute": lambda first, _second, _other: first.replace(
                "<f ", '<f x="y" '
            ),
            "unclosed": lambda first, _second, _other: first.removesuffix("</f>"),
        }.items():
            for lang_in in ("en", "auto"):
                with self.subTest(name=name, lang_in=lang_in):
                    translator = FormulaTranslator(damage, table_tag=baseline.table_tag)
                    result, cache, figures = self.run_translation(translator, lang_in=lang_in)
                    self.assertEqual(translator.table_tag, baseline.table_tag)
                    self.assertEqual(translator.singles, [figures])
                    self.assert_pdf(result, fallback=True)
                    self.assertNotIn("复核图", str(list(cache.values.values())))


class FormulaComparisonTest(IsolatedFormulaCacheTest):
    def test_escaped_comparisons_move_and_render_as_the_original_symbols(self):
        class Comparisons(layout.LocalTranslator):
            def __init__(self):
                self.inputs = []

            def translate(self, text, **kwargs):
                self.inputs.append(text)
                positive, negative = (
                    text.removeprefix("Increase if ")
                    .removesuffix(".")
                    .split(" and decrease if ")
                )
                return f"当{negative}时减小，当{positive}时增大。"

        translator = Comparisons()
        result, text = layout.BodyQualityTest().run_pdf(
            translator, [("Increase if f(x) > 0 and decrease if f(x) < 0.",)]
        )
        self.assertEqual(len(translator.inputs), 1)
        self.assertRegex(
            translator.inputs[0],
            r'^Increase if <f id="[1-9][0-9]*">f\(x\) &gt; 0</f> '
            r'and decrease if <f id="[1-9][0-9]*">f\(x\) &lt; 0</f>\.$',
        )
        self.assertEqual(result.quality["outcome"], "complete")
        self.assertEqual("".join(text.split()), "当f(x)<0时减小，当f(x)>0时增大。")
