import json
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pymupdf

from babeldoc.docvision.base_doclayout import YoloBox, YoloResult
from babeldoc.format.pdf.high_level import translate
from babeldoc.format.pdf.translation_config import TranslationConfig, WatermarkOutputMode


class FixedLayout:
    def handle_document(self, pages, pdf, config, save_debug_image):
        for page in pages:
            yield page, YoloResult({0: "plain text"}, boxes=[
                YoloBox(xyxy=np.array(area), conf=np.float64(1), cls=0)
                for area in ([20., 25., 300., 45.], [20., 75., 300., 100.])
            ])


class LocalTranslator:
    def do_llm_translate(self, text, rate_limit_params=None):
        return None if text is None else self.llm_translate(text, rate_limit_params)

    def llm_translate(self, prompt, rate_limit_params=None, **kwargs):
        if "## Here is the input:" in prompt:
            values = json.loads(prompt.rsplit("## Here is the input:", 1)[1].strip())
            return json.dumps([
                {"id": value["id"], "output": self.translate(value["input"])}
                for value in values
            ], ensure_ascii=False)
        return self.translate(prompt.rsplit("Now translate the following text:", 1)[1].strip())

    def translate(self, text, rate_limit_params=None, **kwargs):
        return text.replace("A clear body paragraph.", "清晰的正文段落。")

    def get_formular_placeholder(self, identifier):
        return f"{{v{identifier}}}", rf"\{{\s*v\s*{identifier}\s*\}}"

    def get_rich_text_left_placeholder(self, identifier):
        return f"<b{identifier}>", rf"<\s*b\s*{identifier}\s*>"

    def get_rich_text_right_placeholder(self, identifier):
        return f"</b{identifier}>", rf"<\s*/\s*b\s*{identifier}\s*>"


class TranslationLayoutTest(unittest.TestCase):
    def test_table_switch_preserves_cells_without_disabling_caption_or_body(self):
        class TableLayout:
            def handle_document(self, pages, pdf, config, save_debug_image):
                for page in pages:
                    yield page, YoloResult({0: "table", 1: "table_cell", 2: "table_caption", 3: "plain text"}, boxes=[
                        YoloBox(xyxy=np.array(box), conf=np.float64(1), cls=kind)
                        for kind, box in [(0, [15., 50., 310., 115.]), (1, [20., 55., 200., 78.]),
                                          (2, [20., 22., 300., 45.]), (3, [20., 125., 300., 155.])]
                    ])

        class TableTranslator(LocalTranslator):
            def translate(self, text, rate_limit_params=None, **kwargs):
                return (super().translate(text).replace("Annual profit", "年度利润")
                        .replace("Annual revenue", "年度营收").replace("Financial results", "财务结果"))

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            source = Path(directory) / "table.pdf"
            with pymupdf.open() as pdf:
                page = pdf.new_page(width=340, height=180)
                for y, text in [(40, "Financial results"), (70, "Annual profit"),
                                (100, "Annual revenue"), (140, "A clear body paragraph.")]:
                    page.insert_text((25, y), text, fontsize=10)
                pdf.save(source)
            for enabled in (False, True):
                with self.subTest(enabled=enabled):
                    config = TranslationConfig(
                        TableTranslator(), source, "en", "zh-CN", TableLayout(), no_dual=True,
                        output_dir=directory, working_dir=Path(directory) / "work", pool_max_workers=1,
                        auto_extract_glossary=False, use_rich_pbar=False, skip_scanned_detection=True,
                    )
                    config.translate_table_text = enabled
                    result = translate(config)
                    with pymupdf.open(result.mono_pdf_path) as pdf:
                        text = pdf[0].get_text()
                        self.assertIn("清晰的正文段落", text)
                        self.assertIn("财务结果", text)
                        self.assertIn("年度利润" if enabled else "Annual profit", text)
                        self.assertIn("年度营收" if enabled else "Annual revenue", text)

    def test_malformed_batches_are_retranslated_in_original_paragraph_order(self):
        class BatchTranslator(LocalTranslator):
            def __init__(self, mode):
                self.mode = mode
                self.retries = 0

            def llm_translate(self, prompt, rate_limit_params=None, **kwargs):
                if "## Here is the input:" in prompt:
                    batch = json.loads(prompt.rsplit("## Here is the input:", 1)[1].strip())
                    if self.mode == "missing":
                        return json.dumps(batch)
                    return json.dumps([{
                        "id": -1 - item["id"] if self.mode == "negative" else item["id"],
                        "output": self.translate(item["input"]) if self.mode == "negative" else item["input"],
                    } for item in batch], ensure_ascii=False)
                self.retries += 1
                return super().llm_translate(prompt, rate_limit_params, **kwargs)

            def translate(self, text, **kwargs):
                return text.replace("Apples are red.", "苹果是红色的。").replace("Oceans are blue.", "海洋是蓝色的。")

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            source = Path(directory) / "batch.pdf"
            with pymupdf.open() as pdf:
                page = pdf.new_page(width=340, height=180)
                page.insert_text((25, 40), "Apples are red.", fontsize=10)
                page.insert_text((25, 90), "Oceans are blue.", fontsize=10)
                pdf.save(source)
            for mode in ("negative", "missing", "echo", "opt-out"):
                with self.subTest(mode=mode):
                    translator = BatchTranslator(mode)
                    result = translate(TranslationConfig(
                        translator, source, "en", "zh-CN", FixedLayout(), no_dual=True,
                        output_dir=directory, working_dir=Path(directory) / "work", pool_max_workers=1,
                        auto_extract_glossary=False, use_rich_pbar=False, skip_scanned_detection=True,
                        disable_same_text_fallback=mode == "opt-out",
                    ))
                    self.assertEqual(translator.retries, 0 if mode == "opt-out" else 2)
                    with pymupdf.open(result.mono_pdf_path) as pdf:
                        first, second = ("Apples", "Oceans") if mode == "opt-out" else ("苹果", "海洋")
                        self.assertLess(pdf[0].search_for(first)[0].y0, pdf[0].search_for(second)[0].y0)

    def test_native_engine_advertises_entry_layout_to_the_server(self):
        from babeldoc import _rust_il

        self.assertIs(_rust_il.REFERENCE_ENTRY_LAYOUT, True)

    def test_linked_reference_title_can_translate_across_word_hyphens(self):
        class BibliographyLayout:
            def handle_document(self, pages, pdf, config, save_debug_image):
                for page in pages:
                    yield page, YoloResult({0: "reference_entry:1:0"}, boxes=[
                        YoloBox(xyxy=np.array([15., 20., 325., 50.]), conf=np.float64(1), cls=0)
                    ])

        class TitleTranslator(LocalTranslator):
            def translate(self, text, rate_limit_params=None, **kwargs):
                return text.replace("High-repetition-rate lasers", "高重复频率激光器")

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            source = Path(directory) / "references.pdf"
            uri = "https://example.test/paper"
            with pymupdf.open() as pdf:
                page = pdf.new_page(width=340, height=180)
                page.insert_text((20, 40), "[1] A. Chen, High-repetition-rate lasers, Optics 12 (2022).", fontsize=10)
                page.insert_link({"kind": pymupdf.LINK_URI, "from": page.search_for("A. Chen, High-repetition-rate lasers, Optics 12 (2022).")[0], "uri": uri})
                pdf.save(source)
            result = translate(TranslationConfig(
                TitleTranslator(), source, "en", "zh-CN", BibliographyLayout(),
                output_dir=directory, working_dir=Path(directory) / "work",
                no_dual=True, auto_extract_glossary=False, skip_scanned_detection=True,
                use_rich_pbar=False, pool_max_workers=1, disable_same_text_fallback=True,
            ))
            with pymupdf.open(result.mono_pdf_path) as pdf:
                page = pdf[0]
                title = page.search_for("高重复频率激光器")
                self.assertTrue(title, page.get_text())
                self.assertTrue(any(link.get("uri") == uri and link["from"].intersects(title[0])
                                    for link in page.get_links()))

    def test_translated_reference_keeps_each_linked_title_line_and_its_target(self):
        class BibliographyLayout:
            def handle_document(self, pages, pdf, config, save_debug_image):
                for page in pages:
                    yield page, YoloResult({0: "reference_entry:1:0"}, boxes=[
                        YoloBox(xyxy=np.array([15., 20., 310., 85.]), conf=np.float64(1), cls=0)
                    ])

        class TitleTranslator(LocalTranslator):
            def translate(self, text, rate_limit_params=None, **kwargs):
                for source, target in [("Optical fibers", "光纤"), ("image processing", "图像处理"),
                                       ("neural networks", "神经网络"), ("Dataset", "数据集")]:
                    text = text.replace(source, target)
                return text

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            source = Path(directory) / "references.pdf"
            article, data = "https://example.test/paper", "https://example.test/data"
            with pymupdf.open() as pdf:
                page = pdf.new_page(width=340, height=180)
                for y, line in [(39, "[1] A. Chen, Optical fibers"), (52, "image processing"),
                                (65, "neural networks, Dataset, Journal 9 (2022).")]:
                    page.insert_text((20, y), line, fontsize=10)
                for term, uri in [("Optical fibers", article), ("image processing", article),
                                  ("neural networks", article), ("Dataset", data)]:
                    page.insert_link({"kind": pymupdf.LINK_URI, "from": page.search_for(term)[0], "uri": uri})
                pdf.save(source)
            result = translate(TranslationConfig(
                TitleTranslator(), source, "en", "zh-CN", BibliographyLayout(),
                output_dir=directory, working_dir=Path(directory) / "work", no_dual=True,
                auto_extract_glossary=False, skip_scanned_detection=True, use_rich_pbar=False,
                pool_max_workers=1, disable_same_text_fallback=True,
            ))
            with pymupdf.open(result.mono_pdf_path) as pdf:
                page = pdf[0]
                links = page.get_links()
                for term, uri in [("光纤", article), ("图像处理", article), ("神经网络", article),
                                  ("数据集", data), ("Journal", None), ("Chen", None)]:
                    with self.subTest(term=term):
                        boxes = page.search_for(term)
                        self.assertTrue(boxes, page.get_text())
                        for box in boxes:
                            midpoint = (box.tl + box.br) / 2
                            self.assertEqual({link.get("uri") for link in links if midpoint in link["from"]},
                                             {uri} if uri else set())

    def test_unchanged_author_line_keeps_source_font_size_and_position(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            source = Path(directory) / "authors.pdf"
            with pymupdf.open() as pdf:
                page = pdf.new_page(width=340, height=180)
                page.insert_text((25, 40), "Author Name, Second Name", fontsize=10.5, fontname="tiro")
                page.insert_text((25, 90), "A clear body paragraph.", fontsize=10, fontname="helv")
                page.draw_rect(pymupdf.Rect(25, 120, 160, 145), color=(0.2, 0.4, 0.6), fill=(0.8, 0.9, 1))
                original = page.get_text("dict")["blocks"][0]["lines"][0]["spans"][0]
                pdf.save(source)
            result = translate(TranslationConfig(
                LocalTranslator(), source, "en", "zh-CN", FixedLayout(),
                output_dir=directory, working_dir=Path(directory) / "work",
                no_dual=False, no_mono=False, auto_extract_glossary=False,
                save_auto_extracted_glossary=False, skip_scanned_detection=True,
                use_rich_pbar=False, pool_max_workers=1, term_pool_max_workers=1,
                watermark_output_mode=WatermarkOutputMode.NoWatermark,
            ))
            with pymupdf.open(result.mono_pdf_path) as output:
                spans = [span for block in output[0].get_text("dict")["blocks"] if "lines" in block
                         for line in block["lines"] for span in line["spans"]]
                author = next(span for span in spans if "Author Name" in span["text"])
                self.assertEqual(author["font"], original["font"])
                self.assertAlmostEqual(author["size"], original["size"], places=3)
                for actual, expected in zip(author["bbox"], original["bbox"]):
                    self.assertAlmostEqual(actual, expected, places=2)
                self.assertIn("清晰的正文段落", output[0].get_text())
                with pymupdf.open(source) as original_pdf:
                    area = pymupdf.Rect(20, 115, 165, 150)
                    self.assertEqual(original_pdf[0].get_pixmap(clip=area).samples,
                                     output[0].get_pixmap(clip=area).samples)

    def test_invalid_marker_response_is_retried_before_a_valid_translation_is_written(self):
        class RetryTranslator(LocalTranslator):
            retries = 0

            def llm_translate(self, prompt, rate_limit_params=None, **kwargs):
                response = super().llm_translate(prompt, rate_limit_params, **kwargs)
                if "Now translate the following text:" in prompt:
                    self.retries += 1
                    if self.retries >= 2:
                        return response
                return re.sub(r"\{v\d+\}", "", response)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            source = Path(directory) / "markers.pdf"
            with pymupdf.open() as pdf:
                page = pdf.new_page(width=340, height=180)
                page.insert_text((25, 90), "A clear body paragraph. [12]", fontsize=10)
                page.insert_link({"kind": pymupdf.LINK_URI, "from": page.search_for("12")[0],
                                  "uri": "https://example.test/reference"})
                pdf.save(source)
            translator = RetryTranslator()
            result = translate(TranslationConfig(
                translator, source, "en", "zh-CN", FixedLayout(),
                output_dir=directory, working_dir=Path(directory) / "work",
                no_dual=True, auto_extract_glossary=False, save_auto_extracted_glossary=False,
                skip_scanned_detection=True, use_rich_pbar=False,
                pool_max_workers=1, term_pool_max_workers=1,
                watermark_output_mode=WatermarkOutputMode.NoWatermark,
            ))
            self.assertEqual(translator.retries, 2)
            with pymupdf.open(result.mono_pdf_path) as pdf:
                self.assertIn("清晰的正文段落", pdf[0].get_text())
                self.assertIn("12", pdf[0].get_text())
                links = pdf[0].get_links()
                self.assertTrue(links)
                number = pdf[0].search_for("12")[0]
                for link in links:
                    self.assertEqual(link["uri"], "https://example.test/reference")
                    self.assertTrue(link["from"].intersects(number))
