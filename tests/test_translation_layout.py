import asyncio
import json
import re
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np
import openai
import pymupdf
from babeldoc.babeldoc_exception.BabelDOCException import ExtractTextError
from babeldoc.docvision.base_doclayout import YoloBox
from babeldoc.docvision.base_doclayout import YoloResult
from babeldoc.format.pdf.high_level import translate
from babeldoc.format.pdf.split_manager import PageCountStrategy
from babeldoc.format.pdf.translation_config import TranslationConfig
from babeldoc.format.pdf.translation_config import WatermarkOutputMode
from babeldoc.glossary import Glossary
from babeldoc.glossary import GlossaryEntry


class FixedLayout:
    def handle_document(self, pages, pdf, config, save_debug_image):
        for page in pages:
            yield page, YoloResult({0: "plain text"}, boxes=[
                YoloBox(xyxy=np.array(area), conf=np.float64(1), cls=0)
                for area in ([20., 25., 300., 45.], [20., 75., 300., 100.])
            ])


class ReferenceEntries:
    @staticmethod
    def citation(sentence):
        return f'A. Li, "{sentence.removesuffix(".")}"'

    def handle_document(self, pages, pdf, config, save_debug_image):
        for page in pages:
            first = 2 * page.page_number + 1
            yield page, YoloResult(
                {0: f"reference_entry:{first}:0", 1: f"reference_entry:{first + 1}:0"},
                boxes=[YoloBox(xyxy=np.array(area), conf=np.float64(1), cls=kind)
                       for kind, area in enumerate(([20., 25., 300., 45.], [20., 75., 300., 100.]))],
            )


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


class BodyCache:
    def __init__(self):
        self.values = {}
        self.writes = []

    def get(self, kind, text):
        return self.values.get((kind, text))

    def set(self, kind, text, response):
        self.writes.append(kind)
        self.values[kind, text] = response


class PassageTranslator(LocalTranslator):
    def __init__(self, translate_item):
        self.translate_item = translate_item
        self.requests = []

    def llm_translate(self, prompt, **kwargs):
        rows = json.loads(prompt.rsplit("## Here is the input:", 1)[1])
        self.requests.append(rows)
        return json.dumps([
            {"id": row["id"], "output": self.translate_item(row, len(self.requests))}
            for row in rows
        ])


class BodyTranslator(LocalTranslator):
    def __init__(self, count, plain=False, bad_batch=None):
        self.count = count
        self.plain = plain
        self.bad_batch = bad_batch
        self.requests = []

    def do_llm_translate(self, text, rate_limit_params=None):
        if self.plain:
            raise NotImplementedError

    def llm_translate(self, prompt, rate_limit_params=None, **kwargs):
        batch = "## Here is the input:" in prompt
        self.requests.append(("batch" if batch else "llm-single", kwargs.get("ignore_cache")))
        if batch and self.bad_batch:
            return self.bad_batch
        return super().llm_translate(prompt, rate_limit_params)

    def translate(self, text, **kwargs):
        if self.plain:
            self.requests.append(("plain", kwargs.get("ignore_cache")))
        # The bibliography parser keeps terminal punctuation outside the title.
        stop = "" if "<ref-part-" in text else "."
        if self.count >= 1:
            text = text.replace("Apples are red" + stop, "苹果是红色的。")
        if self.count >= 2:
            text = text.replace("Oceans are blue" + stop, "海洋是蓝色的。")
        return text


class RejectingTranslator(BodyTranslator):
    def __init__(self, *, reject_batch=True, reject_single=None, code=None, param=None):
        super().__init__(2)
        self.reject_batch = reject_batch
        self.reject_single = reject_single
        self.batches = []
        self.singles = []
        message = "The request could not be processed. Please check the request parameters."
        if code == "context_length_exceeded":
            message = "The input exceeds the context window."
        body = {"message": message, "type": "invalid_request_error", "code": code, "param": param}
        response = httpx.Response(400, request=httpx.Request("POST", "https://translator.invalid"), json={"error": body})
        self.rejection = openai.BadRequestError(message, response=response, body=body)

    def llm_translate(self, prompt, **kwargs):
        if "## Here is the input:" in prompt:
            rows = json.loads(prompt.rsplit("## Here is the input:", 1)[1])
            inputs = [row["input"] for row in rows]
            self.batches.append(inputs)
            passage = any(row["layout_label"] in ("cross_page_sentence", "cross_column_sentence") for row in rows)
            if self.reject_batch and ("Apples are red." in inputs or passage):
                raise self.rejection
        else:
            source = prompt.rsplit("Now translate the following text:", 1)[1].strip()
            self.singles.append(source)
            if source == self.reject_single:
                raise self.rejection
        return super().llm_translate(prompt, **kwargs)


class BodyQualityTest(unittest.TestCase):
    def run_pdf(self, translator, sheets=(("Apples are red.", "Oceans are blue."),), *, layout=None,
                auto_extract_glossary=False, pool_max_workers=1, page_separator="", footers=(), **options):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            source = Path(directory) / "body.pdf"
            with pymupdf.open() as pdf:
                for index, lines in enumerate(sheets):
                    page = pdf.new_page(width=340, height=180)
                    for y, line in zip((40, 90, 140), lines, strict=False):
                        page.insert_text((25, y), line, fontsize=10)
                    if footers:
                        page.insert_text((25, 175), footers[index], fontsize=8)
                # Cache replays must use the same file digest, including the PDF trailer.
                pdf.save(source, no_new_id=True)
            result = translate(TranslationConfig(
                translator, source, "en", "zh-CN", layout or FixedLayout(), no_dual=True,
                output_dir=directory, working_dir=Path(directory) / "work", pool_max_workers=pool_max_workers,
                auto_extract_glossary=auto_extract_glossary, use_rich_pbar=False, skip_scanned_detection=True,
                skip_clean=True, **options,
            ))
            if result.mono_pdf_path is None:
                return result, None
            with pymupdf.open(result.mono_pdf_path) as pdf:
                text = page_separator.join(page.get_text() for page in pdf)
            return result, text

    def test_missing_source_font_keeps_decoded_text_and_counts_one_unresolved(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            source = Path(directory) / "missing-font.pdf"
            with pymupdf.open() as pdf:
                page = pdf.new_page(width=340, height=180)
                page.insert_text((25, 40), "Apples are red.", fontsize=10)
                page.insert_text((25, 90), "Oceans are blue.", fontsize=10, fontname="cour")
                stream = page.get_contents()[0]
                pdf.update_stream(stream, pdf.xref_stream(stream).replace(b"/helv ", b"/Missing "))
                pdf.save(source)
            for plain in (False, True):
                with self.subTest(plain=plain):
                    translator = BodyTranslator(2, plain)
                    result = translate(TranslationConfig(
                        translator, source, "en", "zh-CN", FixedLayout(), no_dual=True,
                        output_dir=directory, working_dir=Path(directory) / "work", pool_max_workers=1,
                        auto_extract_glossary=False, use_rich_pbar=False, skip_scanned_detection=True,
                        skip_clean=True,
                    ))
                    self.assertEqual(result.quality, {"outcome": "partial", "translated": 1, "unresolved": 1, "pages": [1]})
                    self.assertEqual(len(translator.requests), 1)
                    with pymupdf.open(result.mono_pdf_path) as pdf:
                        text = pdf[0].get_text()
                        self.assertIn("Apples are red.", text)
                        self.assertIn("海洋", text)

    def test_page_furniture_is_never_submitted_as_body(self):
        class PageFurniture:
            def handle_document(self, pages, pdf, config, save_debug_image):
                for page in pages:
                    yield page, YoloResult(
                        {0: "header", 1: "page_footer", 2: "abandon"},
                        boxes=[YoloBox(xyxy=np.array(area), conf=np.float64(1), cls=kind)
                               for kind, area in enumerate(([20., 25., 300., 45.], [20., 75., 300., 100.],
                                                           [20., 125., 300., 150.]))],
                    )

        for plain in (False, True):
            with self.subTest(plain=plain):
                translator = BodyTranslator(2, plain)
                result, _ = self.run_pdf(translator, [("Apples are red.", "Oceans are blue.", "Apples are red.")],
                                         layout=PageFurniture())
                self.assertEqual(result.quality["outcome"], "no_content")
                self.assertEqual(translator.requests, [])

    def test_equation_intro_at_page_turn_requires_unfinished_prose_and_a_nearby_display(self):
        class EquationLayout:
            def handle_document(self, pages, pdf, config, save_debug_image):
                for position, page in enumerate(pages):
                    if position == 0:
                        yield page, YoloResult({0: "plain text"}, boxes=[
                            YoloBox(xyxy=np.array([20., 25., 305., 45.]), conf=np.float64(1), cls=0)
                        ])
                        continue
                    yield page, YoloResult({0: role, 1: "isolate_formula"}, boxes=[
                        YoloBox(xyxy=np.array([20., 25., 170., 45.]), conf=np.float64(1), cls=0),
                        YoloBox(xyxy=np.array([45., top, 270., 101.]), conf=np.float64(1), cls=1),
                    ])

        for previous, role, top, joins in [
            ("The result follows", "abandon", 54., True),
            ("The result follows.", "abandon", 54., False),
            ("The result follows", "header", 54., False),
            ("The result follows", "abandon", 78., False),
        ]:
            with self.subTest(previous=previous, role=role, top=top):
                translator = PassageTranslator(lambda _row, _attempt: "由边界条件可得以下结果。")
                sheets = [(previous,), ("from the boundary conditions,", "x = y")]
                result, text = self.run_pdf(translator, sheets, layout=EquationLayout())
                item, = translator.requests[0]
                self.assertNotIn("<eq", item["input"])
                self.assertEqual(item["layout_label"] == "cross_page_sentence", joins)
                self.assertEqual("from the boundary conditions" in item["input"], joins)
                self.assertEqual("from the boundary conditions" in text, not joins)
                self.assertEqual(result.quality["translated"], 2 if joins else 1)

    def test_byline_and_bibliography_stay_local_by_default(self):
        class ArticleLayout:
            def handle_document(self, pages, pdf, config, save_debug_image):
                for page in pages:
                    yield page, YoloResult(
                        {0: "title", 1: "plain text", 2: "reference_entry:1:0"},
                        boxes=[YoloBox(xyxy=np.array([20., y - 15, 320., y + 5]), conf=np.float64(1), cls=i)
                               for i, y in enumerate((40, 90, 140))],
                    )

        class Recorder(BodyTranslator):
            def __init__(self, plain):
                super().__init__(2, plain=plain)
                self.prompts = []

            def llm_translate(self, prompt, rate_limit_params=None, **kwargs):
                self.prompts.append(prompt)
                if "Extraction Rules" in prompt:
                    return "[]"
                return super().llm_translate(prompt, rate_limit_params, **kwargs)

            def translate(self, text, **kwargs):
                if self.plain:
                    self.prompts.append(text)
                return super().translate(text, **kwargs)

        byline = "Nora Bell, Alex Finch"
        reference = "[1] A. Chen, Optical fibers, Journal 9 (2022)."
        for plain in (False, True):
            with self.subTest(plain=plain):
                translator = Recorder(plain)
                result, text = self.run_pdf(translator, [("Apples are red.", byline, reference)],
                                            layout=ArticleLayout(), auto_extract_glossary=not plain)
                self.assertEqual(result.quality, {"outcome": "complete", "translated": 1, "unresolved": 0, "pages": []})
                self.assertIn("苹果是红色的。", text)
                self.assertIn(byline, text)
                self.assertIn(reference, text)
                prompts = "\n".join(translator.prompts)
                self.assertIn("Apples are red.", prompts)
                if not plain:
                    self.assertIn("Extraction Rules", prompts)
                for excluded in ("author-names/v1", "Nora Bell", "Alex Finch", "Optical fibers", "A. Chen"):
                    self.assertNotIn(excluded, prompts)

    def test_clipped_form_text_cannot_compete_with_visible_body_text(self):
        class Capture(BodyTranslator):
            def __init__(self):
                super().__init__(2, plain=True)
                self.inputs = []

            def translate(self, text, **kwargs):
                self.inputs.append(text)
                return super().translate(text, **kwargs)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            source = Path(directory) / "form.pdf"
            with pymupdf.open() as doc, pymupdf.open() as artwork:
                panel = artwork.new_page(width=340, height=180)
                panel.insert_text((25, 40), "Apples are red. [34]", fontsize=10)
                panel.insert_text((25, 94), "Hidden duplicate paragraph.", fontsize=10)
                page = doc.new_page(width=340, height=180)
                # The nested form stores a whole page. Its outer form displays
                # only the upper strip, leaving the lower paragraph invisible.
                clip = pymupdf.Rect(10, 15, 310, 55)
                page.show_pdf_page(clip, artwork, 0, clip=clip)
                # Give the page its own font resource. Reusing the nested
                # /helv here can leave the main stream without a /Font entry.
                page.insert_text((25, 90), "Oceans are blue. [12]", fontsize=10, fontname="cour")
                for marker in ("12", "34"):
                    page.insert_link({"kind": pymupdf.LINK_URI, "from": page.search_for(marker)[0],
                                      "uri": f"https://example.test/{marker}"})
                doc.save(source)
            translator = Capture()
            result = translate(TranslationConfig(
                translator, source, "en", "zh-CN", FixedLayout(), no_dual=True,
                output_dir=directory, working_dir=Path(directory) / "work", pool_max_workers=1,
                auto_extract_glossary=False, use_rich_pbar=False, skip_scanned_detection=True,
                skip_clean=True,
            ))
            self.assertCountEqual(
                [re.sub(r"\s*\{v\d+\}$", "", value) for value in translator.inputs],
                ["Apples are red.", "Oceans are blue."],
            )
            self.assertEqual(result.quality, {
                "outcome": "complete", "translated": 2, "unresolved": 0, "pages": [],
            })
            with pymupdf.open(result.mono_pdf_path) as doc:
                text = doc[0].get_text()
                self.assertIn("苹果是红色的。", text)
                self.assertIn("海洋是蓝色的。", text)
                self.assertNotIn("Hidden", text)
                links = doc[0].get_links()
                self.assertCountEqual([link["uri"] for link in links],
                                      ["https://example.test/12", "https://example.test/34"])
                for link in links:
                    marker = link["uri"].rsplit("/", 1)[1]
                    self.assertTrue(link["from"].intersects(doc[0].search_for(marker)[0]))

    def test_main_stream_clipped_formula_stays_out_of_translation(self):
        class Capture(BodyTranslator):
            def __init__(self):
                super().__init__(1, plain=True)
                self.inputs = []

            def translate(self, text, **kwargs):
                self.inputs.append(text)
                return super().translate(text, **kwargs)

        class WholePageLayout:
            def handle_document(self, pages, pdf, config, save_debug_image):
                for page in pages:
                    yield page, YoloResult({0: "plain text"}, boxes=[
                        YoloBox(
                            xyxy=np.array([10., 10., 330., 170.]),
                            conf=np.float64(1),
                            cls=0,
                        )
                    ])

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            source = Path(directory) / "clipped-main.pdf"
            with pymupdf.open() as doc:
                page = doc.new_page(width=340, height=180)
                page.insert_text((25, 40), "Apples are red.", fontsize=10, fontname="helv")
                visible_stream = page.get_contents()[0]
                clipped_stream = doc.get_new_xref()
                doc.update_object(clipped_stream, "<<>>")
                doc.update_stream(
                    clipped_stream,
                    b"q 10 10 100 30 re W n BT /helv 10 Tf 1 0 0 1 25 100 Tm "
                    b"(Hidden formula L = x) Tj ET Q\n",
                )
                doc.xref_set_key(
                    page.xref,
                    "Contents",
                    f"[{visible_stream} 0 R {clipped_stream} 0 R]",
                )
                doc.save(source)
            translator = Capture()
            result = translate(TranslationConfig(
                translator,
                source,
                "en",
                "zh-CN",
                WholePageLayout(),
                no_dual=True,
                output_dir=directory,
                working_dir=Path(directory) / "work",
                pool_max_workers=1,
                auto_extract_glossary=False,
                use_rich_pbar=False,
                skip_scanned_detection=True,
                skip_clean=True,
            ))
            self.assertEqual(translator.inputs, ["Apples are red."])
            self.assertEqual(result.quality, {
                "outcome": "complete",
                "translated": 1,
                "unresolved": 0,
                "pages": [],
            })
            with pymupdf.open(result.mono_pdf_path) as doc:
                text = doc[0].get_text()
                self.assertIn("苹果是红色的。", text)
                hidden_area = doc[0].get_pixmap(
                    matrix=pymupdf.Matrix(2, 2),
                    clip=pymupdf.Rect(20, 70, 220, 100),
                    colorspace=pymupdf.csGRAY,
                )
                self.assertEqual(
                    sum(pixel < 128 for pixel in hidden_area.samples),
                    0,
                )

    def test_cropped_text_is_replayed_without_requests_or_coverage(self):
        class Capture(BodyTranslator):
            def __init__(self):
                super().__init__(2, plain=True)
                self.inputs = []

            def translate(self, text, **kwargs):
                self.inputs.append(text)
                return super().translate(text, **kwargs)

        for visible in (True, False):
            with self.subTest(visible=visible), tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
                source = Path(directory) / "cropped.pdf"
                lines = ["Apples are red.", "Oceans are blue."] if visible else []
                with pymupdf.open() as doc:
                    page = doc.new_page(width=340, height=180)
                    for y, line in zip((40, 90), lines, strict=False):
                        page.insert_text((25, y), line, fontsize=10)
                    page.insert_text((25, 170), "Outside the crop.", fontsize=10)
                    page.set_cropbox(pymupdf.Rect(15, 15, 315, 145))
                    doc.save(source)
                translator = Capture()
                result = translate(TranslationConfig(
                    translator, source, "en", "zh-CN", FixedLayout(), no_dual=False,
                    output_dir=directory, working_dir=Path(directory) / "work", pool_max_workers=1,
                    auto_extract_glossary=False, use_rich_pbar=False, skip_scanned_detection=True,
                    skip_clean=True,
                ))
                self.assertCountEqual(translator.inputs, lines)
                self.assertEqual(result.quality, {
                    "outcome": "complete" if visible else "no_content", "translated": len(lines),
                    "unresolved": 0, "pages": [],
                })
                with pymupdf.open(result.mono_pdf_path) as doc:
                    page = doc[0]
                    self.assertNotIn("Outside", page.get_text())
                    page.set_cropbox(page.mediabox)
                    self.assertIn("Outside the crop.", page.get_text())
                with pymupdf.open(result.dual_pdf_path) as doc:
                    self.assertNotIn("Outside", doc[0].get_text())
                    if visible:
                        self.assertIn("Apples are red.", doc[0].get_text())
                        self.assertIn("海洋是蓝色的。", doc[0].get_text())

    def translate_cropped_pages(self, translator, layout, crops, *, missing_font=False,
                                first_baselines=None, second_line="Oceans are blue."):
        temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(temp.cleanup)
        source = Path(temp.name) / "cropped.pdf"
        first_line = "Apples are red."
        if isinstance(layout, ReferenceEntries):
            first_line = layout.citation(first_line)
            second_line = layout.citation(second_line)
        with pymupdf.open() as doc:
            for index, crop in enumerate(crops):
                page = doc.new_page(width=340, height=180)
                first_y = first_baselines[index] if first_baselines else 40
                page.insert_text((25, first_y), first_line, fontsize=10)
                page.insert_text((25, 90), second_line, fontsize=10)
                if missing_font:
                    stream = page.get_contents()[0]
                    doc.update_stream(stream, doc.xref_stream(stream).replace(b"/helv ", b"/Missing "))
                if crop is not None:
                    page.set_cropbox(pymupdf.Rect(crop))
            doc.save(source)
        return translate(TranslationConfig(
            translator, source, "en", "zh-CN", layout, no_dual=False, translate_table_text=False,
            translate_references=isinstance(layout, ReferenceEntries),
            output_dir=temp.name, working_dir=Path(temp.name) / "work", pool_max_workers=1,
            auto_extract_glossary=False, use_rich_pbar=False, skip_scanned_detection=True,
            skip_clean=True, watermark_output_mode=WatermarkOutputMode.NoWatermark,
        ))

    def test_complete_translation_is_visible_within_the_original_crop(self):
        replies = {"Apples are red.": "苹果成熟以后，果皮会逐渐变成红色。",
                   "Oceans are blue.": "晴朗的日子里，远处的海面看上去是蓝色的。"}

        class Expanded(BodyTranslator):
            def translate(self, text, **kwargs):
                for source, target in replies.items():
                    if "<ref-part-" in text:
                        source = source.removesuffix(".")
                    text = text.replace(source, target)
                return text

        for layout, bottom in [(FixedLayout(), 95), (ReferenceEntries(), 115)]:
            with self.subTest(layout=type(layout).__name__):
                result = self.translate_cropped_pages(Expanded(2, plain=True), layout, [(15, 15, 160, bottom)])
                self.assertEqual(result.quality, {"outcome": "complete", "translated": 2, "unresolved": 0, "pages": []})
                for path in (result.mono_pdf_path, result.dual_pdf_path):
                    with pymupdf.open(path) as doc:
                        text = "".join(doc[0].get_text().split())
                        for reply in replies.values():
                            self.assertIn(reply, text)
                        if isinstance(layout, ReferenceEntries):
                            self.assertEqual(text.count("A.Li,"), 2 if path == result.mono_pdf_path else 4)

    def assert_bottom_ink_visible(self, page):
        def ink_pixels():
            image = page.get_pixmap(matrix=pymupdf.Matrix(10, 10), colorspace=pymupdf.csGRAY)
            return np.count_nonzero(np.frombuffer(image.samples, dtype=np.uint8) < 128)

        visible = ink_pixels()
        self.assertGreater(visible, 0)
        crop = page.cropbox
        crop.y1 += 10
        page.set_cropbox(crop)
        self.assertEqual(visible, ink_pixels())

    def test_crop_does_not_clip_glyphs_below_the_translation_baseline(self):
        for layout in (FixedLayout(), ReferenceEntries()):
            with self.subTest(layout=type(layout).__name__):
                result = self.translate_cropped_pages(
                    BodyTranslator(2, plain=True), layout, [(15, 15, 315, 92.4)],
                )
                self.assertEqual(result.quality["outcome"], "complete")
                with pymupdf.open(result.mono_pdf_path) as doc:
                    page = doc[0]
                    self.assertIn("海洋是蓝色的。", page.get_text())
                    self.assert_bottom_ink_visible(page)

    def test_wrapped_reference_does_not_clip_missing_glyph_source_below_it(self):
        source = "Puppies enjoy playing."
        translated = "果实在阳光下逐渐成熟" * 4 + "。"

        class MissingGlyph(BodyTranslator):
            def translate(self, text, **kwargs):
                return text.replace("Apples are red", translated).replace(source.removesuffix("."), "海洋\U00031350蓝。")

        result = self.translate_cropped_pages(
            MissingGlyph(2, plain=True), ReferenceEntries(), [(15, 15, 160, 92.3)] * 2,
            first_baselines=(39, 42), second_line=source,
        )
        self.assertEqual(result.quality, {"outcome": "partial", "translated": 2, "unresolved": 2, "pages": [1, 2]})
        with pymupdf.open(result.mono_pdf_path) as doc:
            for page in doc:
                text = page.get_text()
                self.assertIn(translated, "".join(text.split()))
                self.assertIn(ReferenceEntries.citation(source), text)
                self.assert_bottom_ink_visible(page)

    def test_reference_that_cannot_fit_the_crop_preserves_source_and_reports_unresolved(self):
        class Expanded(BodyTranslator):
            def translate(self, text, **kwargs):
                return text.replace("Apples are red", "苹果是红色的。").replace(
                    "Oceans are blue", "这是一段用于检查页底裁切的较长译文。" * 3,
                )

        result = self.translate_cropped_pages(Expanded(2, plain=True), ReferenceEntries(), [(15, 15, 160, 95)])
        self.assertEqual(result.quality, {"outcome": "partial", "translated": 1, "unresolved": 1, "pages": [1]})
        with pymupdf.open(result.mono_pdf_path) as doc:
            text = doc[0].get_text()
            self.assertIn("苹果是红色的。", text)
            self.assertIn(ReferenceEntries.citation("Oceans are blue."), text)
            self.assertNotIn("较长译文", text)

    def test_cropping_some_text_does_not_mask_visible_extraction_failures(self):
        class ProtectedTable:
            def handle_document(self, pages, pdf, config, save_debug_image):
                for page in pages:
                    yield page, YoloResult({0: "table"}, boxes=[
                        YoloBox(xyxy=np.array([0., 0., 340., 180.]), conf=np.float64(1), cls=0)
                    ])

        for crops in [[(15, 15, 315, 60)], [None, (0, 0, 12, 12)]]:
            with self.subTest(crops=crops), self.assertRaises(ExtractTextError):
                self.translate_cropped_pages(BodyTranslator(2), ProtectedTable(), crops)

    def test_cropped_missing_font_run_is_excluded_from_coverage(self):
        result = self.translate_cropped_pages(
            BodyTranslator(2, plain=True), FixedLayout(), [(15, 60, 315, 145)], missing_font=True,
        )
        self.assertEqual(result.quality, {"outcome": "complete", "translated": 1, "unresolved": 0, "pages": []})
        with pymupdf.open(result.mono_pdf_path) as doc:
            self.assertIn("海洋是蓝色的。", doc[0].get_text())

    def test_out_of_range_selection_returns_no_content_without_a_pdf(self):
        split = TranslationConfig.create_max_pages_per_part_split_strategy(1)
        for strategy in (None, split):
            for selected_only in (False, True):
                with self.subTest(split=bool(strategy), selected_only=selected_only):
                    translator = BodyTranslator(2)
                    result, _ = self.run_pdf(
                        translator, [("Apples are red.",), ("Oceans are blue.",)],
                        pages="3", split_strategy=strategy, only_include_translated_page=selected_only,
                    )
                    self.assertEqual(result.quality, {"outcome": "no_content", "translated": 0, "unresolved": 0, "pages": []})
                    self.assertIsNone(result.mono_pdf_path)
                    self.assertIsNone(result.dual_pdf_path)
                    self.assertEqual(translator.requests, [])
        for option in ("skip_translation", "only_parse_generate_pdf"):
            result, _ = self.run_pdf(BodyTranslator(0), pages="3", **{option: True})
            self.assertIsNone(result.quality)

    def test_unrendered_translation_is_unresolved_but_stays_cached(self):
        class FixedReply(BodyTranslator):
            def translate(self, text, **kwargs):
                return reply

        for reply, outcome in [
            ("\U00031350。", "untranslated"), ("苹果\U00031350红。", "untranslated"),
            ("苹果 \n是红色的。", "complete"), ("苹果\t是红色的。", "complete"),
            ("翻译" * 11000, "untranslated"),
        ]:
            with self.subTest(reply=reply[:10], size=len(reply)):
                cache = BodyCache()
                result, text = self.run_pdf(FixedReply(0, plain=True), [("Apples are red.",)], body_cache=cache)
                if len(reply) > 1000:
                    self.assertIn("Apples are red.", text)
                self.assertEqual(result.quality["outcome"], outcome, text[:40])
                self.assertEqual(result.quality["unresolved"], int(outcome == "untranslated"))
                self.assertEqual(cache.values, {("plain", "Apples are red."): reply})

    def test_missing_translated_glyph_restores_the_complete_source_paragraph(self):
        class MissingGlyphReply(BodyTranslator):
            def translate(self, text, **kwargs):
                return "苹果\U00031350红。"

        result, text = self.run_pdf(MissingGlyphReply(0, plain=True), [("Apples are red.",)])

        self.assertEqual(result.quality["outcome"], "untranslated")
        self.assertIn("Apples are red.", text)
        self.assertNotIn("苹果红", text)

    def test_missing_reference_glyph_preserves_the_entry_and_translates_its_neighbor(self):
        class MissingGlyphReply(BodyTranslator):
            def translate(self, text, **kwargs):
                return text.replace("Apples are red", "苹果\U00031350红。").replace("Oceans are blue", "海洋是蓝色的。")

        entries = (ReferenceEntries.citation("Apples are red."), ReferenceEntries.citation("Oceans are blue."))
        result, text = self.run_pdf(MissingGlyphReply(0, plain=True), [entries], layout=ReferenceEntries(),
                                    translate_references=True)
        self.assertEqual(result.quality, {"outcome": "partial", "translated": 1, "unresolved": 1, "pages": [1]})
        self.assertIn(entries[0], text)
        self.assertNotIn("苹果红", text)
        self.assertIn("海洋是蓝色的。", text)

    def test_bibliography_metadata_is_excluded_from_coverage_and_cache_acceptance(self):
        class ReferenceLayout:
            def handle_document(self, pages, pdf, config, save_debug_image):
                for page in pages:
                    yield page, YoloResult(
                        {0: "reference_entry:1:0", 1: "reference_entry:1:1"},
                        boxes=[YoloBox(xyxy=np.array(area), conf=np.float64(1), cls=kind)
                               for kind, area in enumerate(([20., 25., 300., 45.], [20., 75., 300., 100.]))],
                    )

        citation = ReferenceEntries.citation("Apples are red.")
        for plain in (False, True):
            for lines in [("Smith, A.",), ("Smith, A.", "Apples are red."),
                          ("Apples are red.", "vol. 12, pp. 23-46"), ("Apples are red.", "12345"),
                          ("Smith, A.", '"Apples are red"'), (citation, "vol. 12, pp. 23-46"), (citation, "12345")]:
                with self.subTest(plain=plain, lines=lines):
                    translator = BodyTranslator(2, plain)
                    cache = BodyCache()
                    result, text = self.run_pdf(translator, [lines], layout=ReferenceLayout(), body_cache=cache,
                                                translate_references=True)
                    if '"' not in "".join(lines):
                        self.assertEqual(result.quality, {"outcome": "no_content", "translated": 0, "unresolved": 0, "pages": []})
                        self.assertEqual(translator.requests, [])
                        self.assertEqual(cache.writes, [])
                        self.assertEqual("".join(text.split()), "".join("".join(lines).split()))
                    else:
                        self.assertEqual(result.quality, {"outcome": "complete", "translated": 1, "unresolved": 0, "pages": []})
                        self.assertEqual(cache.writes, ["plain" if plain else "batch"])
                        self.assertIn("苹果是红色的。", text)
                        self.assertIn("Apples are red", str(cache.values))
                        for field in ("Smith", "A. Li", "vol. 12", "12345"):
                            self.assertNotIn(field, str(cache.values))
                    metadata = next(line for line in lines if "Apples" not in line)
                    self.assertIn(metadata.replace(" ", ""), text.replace(" ", "").replace("\n", ""))

    def test_counts_each_final_paragraph_once_after_retrying_untranslated_prose(self):
        for plain in (False, True):
            for count, outcome in enumerate(("untranslated", "partial", "complete")):
                with self.subTest(plain=plain, outcome=outcome):
                    translator = BodyTranslator(count, plain)
                    result, text = self.run_pdf(translator, disable_same_text_fallback=False)
                    self.assertIn("苹果" if count else "Apples", text)
                    self.assertIn("海洋" if count == 2 else "Oceans", text)
                    self.assertEqual(len(translator.requests), 2 if plain else 1 + (2 - count))
                    self.assertEqual(result.quality, {
                        "outcome": outcome, "translated": count, "unresolved": 2 - count,
                        "pages": [] if count == 2 else [1],
                    })

    def test_cross_page_pair_counts_each_source_paragraph(self):
        result, _ = self.run_pdf(BodyTranslator(1), [("Apples are red.",), ("Oceans are blue.",)])
        self.assertEqual(result.quality, {"outcome": "partial", "translated": 1, "unresolved": 1, "pages": [2]})

    def test_only_continuation_is_joined_once_and_two_context_items_survive_damage(self):
        class Sentences(LocalTranslator):
            def __init__(self, broken):
                self.broken = broken
                self.calls = []

            def llm_translate(self, prompt, **kwargs):
                rows = json.loads(prompt.rsplit("## Here is the input:", 1)[1])
                self.calls.append([row["input"] for row in rows])
                outputs = {
                    "The cell is dry.": "电池干燥。",
                    "Light travels through a thin film.": "" if self.broken else "光穿过一层薄膜。",
                    "The sensor is ready.": "传感器已就绪。",
                }
                return json.dumps([{"id": row["id"], "output": outputs.get(row["input"], "")} for row in rows])

        sheets = [("The cell is dry. Light travels through",), ("a thin film. The sensor is ready.",)]
        for broken in (False, True):
            with self.subTest(broken=broken):
                translator, cache = Sentences(broken), BodyCache()
                result, text = self.run_pdf(translator, sheets, body_cache=cache, page_separator="\f")
                self.assertEqual(translator.calls[0], ["The cell is dry.", "Light travels through a thin film.", "The sensor is ready."])
                pages = ["".join(page.split()) for page in text.split("\f")]
                self.assertTrue(pages[0].startswith("电池干燥。"))
                self.assertTrue(pages[1].endswith("传感器已就绪。"))
                if broken:
                    self.assertEqual(result.quality, {"outcome": "partial", "translated": 0, "unresolved": 2, "pages": [1, 2]})
                    self.assertEqual(cache.writes, [])
                    self.assertEqual(pages, ["电池干燥。Lighttravelsthrough", "athinfilm.传感器已就绪。"])
                else:
                    self.assertEqual("".join(pages), "电池干燥。光穿过一层薄膜。传感器已就绪。")
                    self.assertEqual(result.quality["translated"], 2)
                    self.assertEqual(len(translator.calls), 1)
                    self.assertEqual(cache.writes, ["batch"])

    def test_damaged_context_retries_only_its_own_item_and_preserves_other_sentences(self):
        class Context(LocalTranslator):
            def __init__(self, damaged):
                self.damaged = damaged
                self.calls = []

            def llm_translate(self, prompt, **kwargs):
                rows = json.loads(prompt.rsplit("## Here is the input:", 1)[1])
                self.calls.append([(row["id"], row["layout_label"], row["input"]) for row in rows])
                return json.dumps([{"id": row["id"], "output": "" if row["input"] == self.damaged else translations[row["input"]]}
                                   for row in rows])

        sheets = [("The cell is dry. Light travels through",), ("a thin film. The sensor is ready.",)]
        translations = {
            "The cell is dry.": "电池干燥。",
            "Light travels through a thin film.": "光穿过一层薄膜。",
            "The sensor is ready.": "传感器已就绪。",
        }
        first, sentence, last = translations
        initial = [(0, "passage_context", first), (1, "cross_page_sentence", sentence), (2, "passage_context", last)]
        for damaged, page in [(first, 1), (last, 2)]:
            with self.subTest(damaged=damaged):
                translator, cache = Context(damaged), BodyCache()
                result, text = self.run_pdf(translator, sheets, body_cache=cache, page_separator="\f")
                self.assertEqual(translator.calls, [initial, [(0, "passage_context", damaged)]])
                self.assertEqual(result.quality, {"outcome": "partial", "translated": 1, "unresolved": 1, "pages": [page]})
                pages = ["".join(part.split()) for part in text.split("\f")]
                prefix = "Thecellisdry." if damaged == first else translations[first]
                suffix = "Thesensorisready." if damaged == last else translations[last]
                self.assertTrue(pages[0].startswith(prefix))
                self.assertTrue(pages[1].endswith(suffix))
                self.assertGreater(len(pages[0]), len(prefix))
                self.assertGreater(len(pages[1]), len(suffix))
                self.assertEqual("".join(pages), prefix + translations[sentence] + suffix)
                self.assertEqual(cache.writes, [])

    def test_oversized_passage_recovers_independent_items_and_caches_only_complete_batches(self):
        translations = {
            "The cell is dry.": "电池干燥。",
            "Light travels through a thin film.": "光穿过一层薄膜。",
            "The sensor is ready.": "传感器已就绪。",
        }
        sheets = [("The cell is dry. Light travels through",), ("a thin film. The sensor is ready.",)]
        rejection = RejectingTranslator(code="context_length_exceeded").rejection
        for reject_last in (False, True):
            with self.subTest(reject_last=reject_last):
                def translate_item(row, attempt, reject_last=reject_last):
                    if attempt == 1 or (reject_last and row["input"] == "The sensor is ready."):
                        raise rejection
                    return translations[row["input"]]

                translator, cache = PassageTranslator(translate_item), BodyCache()
                result, text = self.run_pdf(translator, sheets, body_cache=cache, page_separator="\f")
                initial, *singles = translator.requests
                self.assertEqual([row["input"] for row in initial], list(translations))
                self.assertEqual(singles, [[{**row, "id": 0}] for row in initial])
                pages = ["".join(page.split()) for page in text.split("\f")]
                self.assertTrue(pages[0].startswith("电池干燥。"))
                suffix = "Thesensorisready." if reject_last else "传感器已就绪。"
                self.assertEqual("".join(pages), "电池干燥。光穿过一层薄膜。" + suffix)
                if reject_last:
                    self.assertEqual(result.quality, {"outcome": "partial", "translated": 1, "unresolved": 1, "pages": [2]})
                    self.assertEqual(cache.writes, [])
                else:
                    self.assertEqual(result.quality["translated"], 2)
                    self.assertEqual(cache.writes, ["batch"])
                    cached, repeated = self.run_pdf(translator, sheets, body_cache=cache, page_separator="\f")
                    self.assertEqual((cached.quality, repeated), (result.quality, text))
                    self.assertEqual(len(translator.requests), 4)

    def test_context_that_drops_prose_but_keeps_its_formula_retries_only_that_item(self):
        def drop_prose(row, _attempt):
            if row["layout_label"] == "passage_context":
                return re.search(r'<f id="[1-9]\d*">500 nm</f>', row["input"])[0]
            return "光穿过一层薄膜。"

        sheets = [("We used 500 nm here. Light travels through",), ("a thin film.",)]
        translator, cache = PassageTranslator(drop_prose), BodyCache()
        result, text = self.run_pdf(translator, sheets, body_cache=cache, page_separator="\f")
        self.assertEqual(len(translator.requests), 2)
        context, sentence = translator.requests[0]
        self.assertEqual(sentence["input"], "Light travels through a thin film.")
        self.assertEqual(translator.requests[1], [context])
        self.assertEqual(result.quality, {"outcome": "partial", "translated": 1, "unresolved": 1, "pages": [1]})
        pages = ["".join(page.split()) for page in text.split("\f")]
        self.assertEqual("".join(pages), "Weused500nmhere.光穿过一层薄膜。")
        self.assertIn("500nm", pages[0])
        self.assertEqual(cache.writes, [])

    def test_context_with_invented_quantity_keeps_the_valid_cross_page_sentence(self):
        def invent_quantity(row, _attempt):
            if row["layout_label"] == "passage_context":
                return "电池在 3 h 后干燥。"
            first, second = re.findall(r'<f id="[1-9]\d*">[^<>]+</f>', row["input"])
            return f"波长从{first}变为{second}。"

        sheets = [("The cell is dry. We scan from 400 nm to",), ("900 nm in this experiment.",)]
        translator, cache = PassageTranslator(invent_quantity), BodyCache()
        result, text = self.run_pdf(translator, sheets, body_cache=cache, page_separator="\f")
        self.assertEqual(len(translator.requests), 2)
        context, sentence = translator.requests[0]
        self.assertEqual(context["input"], "The cell is dry.")
        self.assertEqual(sentence["layout_label"], "cross_page_sentence")
        self.assertEqual(translator.requests[1], [context])
        self.assertEqual(result.quality, {"outcome": "partial", "translated": 1, "unresolved": 1, "pages": [1]})
        first_page, second_page = ["".join(page.split()) for page in text.split("\f")]
        self.assertIn("400nm", first_page)
        self.assertIn("900nm", second_page)
        self.assertEqual(first_page + second_page, "Thecellisdry.波长从400nm变为900nm。")
        self.assertEqual(cache.writes, [])

    def test_formula_only_page_retries_joined_sentence_without_repeating_context(self):
        def isolate_formula(row, attempt):
            if row["layout_label"] == "passage_context":
                return "设备已就绪。"
            first, second = re.findall(r'<f id="[1-9]\d*">[^<>]+</f>', row["input"])
            if attempt == 1:
                return f"本次实验的测量范围为{first}{second}"
            return f"本次实验从{first}扫描至{second}。"

        sheets = [("The setup is ready. We scan from 400 nm to",), ("900 nm in this experiment.",)]
        translator, cache = PassageTranslator(isolate_formula), BodyCache()
        result, text = self.run_pdf(translator, sheets, body_cache=cache, page_separator="\f")
        self.assertEqual(len(translator.requests), 2)
        context, sentence = translator.requests[0]
        self.assertEqual(context["input"], "The setup is ready.")
        self.assertEqual(sentence["layout_label"], "cross_page_sentence")
        self.assertEqual(translator.requests[1], [{**sentence, "id": 0}])
        self.assertEqual(result.quality, {"outcome": "complete", "translated": 2, "unresolved": 0, "pages": []})
        first_page, second_page = ["".join(page.split()) for page in text.split("\f")]
        self.assertIn("400nm", first_page)
        self.assertIn("900nm", second_page)
        self.assertEqual(first_page + second_page, "设备已就绪。本次实验从400nm扫描至900nm。")
        self.assertEqual(cache.writes, ["batch"])
        self.assertEqual(self.run_pdf(translator, sheets, body_cache=cache, page_separator="\f")[1], text)
        self.assertEqual(len(translator.requests), 2)

    def test_selected_page_keeps_incomplete_edges_out_of_terms_and_translation(self):
        class Recorder(LocalTranslator):
            def __init__(self):
                self.terms = []
                self.inputs = []

            def llm_translate(self, prompt, **options):
                if "Input Text:" in prompt:
                    self.terms.append(prompt.split("Input Text:")[1].split("```")[1].strip())
                    return "[]"
                item, = json.loads(prompt.rsplit("## Here is the input:", 1)[1])
                self.inputs.append(item["input"])
                return json.dumps([{"id": item["id"], "output": "苹果是红色的。"}])

        sheets = [("We start",), ("with fruit. Apples are red. The result depends on",), ("the season.",)]
        for strategy in (None, TranslationConfig.create_max_pages_per_part_split_strategy(1)):
            translator = Recorder()
            result, text = self.run_pdf(translator, sheets, pages="2", split_strategy=strategy,
                                        auto_extract_glossary=True, only_include_translated_page=True)
            self.assertEqual(translator.terms, ["Apples are red."])
            self.assertEqual(translator.inputs, ["Apples are red."])
            self.assertEqual(result.quality["pages"], [2])
            self.assertEqual("".join(text.split()), "withfruit.苹果是红色的。Theresultdependson")

            # The first sentence is still a continuation, but the last line
            # cannot continue onto an omitted page when this is the physical EOF.
            translator = Recorder()
            result, text = self.run_pdf(
                translator, [("We start",), ("with fruit. Apples are red",)], pages="2",
                split_strategy=strategy, auto_extract_glossary=True, only_include_translated_page=True,
            )
            self.assertEqual(translator.terms, ["Apples are red"])
            self.assertEqual(translator.inputs, ["Apples are red"])
            self.assertEqual(result.quality["pages"], [2])
            self.assertEqual("".join(text.split()), "withfruit.苹果是红色的。")

    def test_selection_uses_previous_sentence_end_for_terms_and_body(self):
        class WithFooter(FixedLayout):
            def handle_document(self, *args, **kwargs):
                for page, result in super().handle_document(*args, **kwargs):
                    result.names[1] = "page_footer"
                    result.boxes.append(YoloBox(xyxy=np.array([20., 164., 300., 179.]), conf=np.float64(1), cls=1))
                    yield page, result

        class Recorder(LocalTranslator):
            def __init__(self):
                self.terms, self.inputs = [], []

            def llm_translate(self, prompt, **options):
                if "Input Text:" in prompt:
                    self.terms.append(prompt.split("Input Text:")[1].split("```")[1].strip())
                    return "[]"
                rows = json.loads(prompt.rsplit("## Here is the input:", 1)[1])
                self.inputs.extend(row["input"] for row in rows)
                return json.dumps([{
                    "id": row["id"],
                    "output": row["input"].replace("were measured.", "已测量。").replace("Apples are red.", "苹果是红色的。"),
                } for row in rows])

        for strategy in (None, TranslationConfig.create_max_pages_per_part_split_strategy(1)):
            for subject, footers in [("8 samples", ()), ("p values", ()), ("iPads", ()), ("Both signals", ()),
                                     ("p values", ("40 Review copy", "Review copy 41"))]:
                with self.subTest(split=bool(strategy), subject=subject, footers=footers):
                    recorder = Recorder()
                    sheets = [("Previous study ended.",), (subject + " were measured. Apples are red.",)]
                    _, text = self.run_pdf(recorder, sheets, pages="2", split_strategy=strategy,
                                           layout=WithFooter() if footers else None, footers=footers,
                                           auto_extract_glossary=True, only_include_translated_page=True)
                    for stream in (recorder.inputs, recorder.terms):
                        self.assertEqual(sum("were measured." in row for row in stream), 1, stream)
                        self.assertFalse(any("Previous study" in row for row in stream))
                    self.assertIn("已测量。", "".join(text.split()))

    def test_boundary_text_uses_column_order_and_skips_tables_and_running_margins(self):
        from babeldoc.format.pdf.split_manager import edge_text

        with pymupdf.open() as pdf:
            first = pdf.new_page(width=380, height=500)
            first.insert_text((24, 26), "Journal of testing", fontsize=9)
            first.insert_text((278, 26), "40 of 65", fontsize=9)
            first.insert_text((24, 335), "The left column ended.", fontsize=10)
            first.insert_text((210, 180), "The estimate depends on", fontsize=10)
            first.insert_text((24, 350), "Table 1. Results.", fontsize=9)
            for x in (24, 174, 324):
                first.draw_line((x, 360), (x, 440))
            for y in (360, 400, 440):
                first.draw_line((24, y), (324, y))
            for x, y, value in [(32, 380, "Item"), (185, 380, "Value"),
                                (32, 420, "Outcome"), (185, 420, "No change.")]:
                first.insert_text((x, y), value, fontsize=9)
            first.insert_text((24, 480), "Review copy 40", fontsize=9)
            second = pdf.new_page(width=380, height=500)
            second.insert_text((24, 26), "Journal of testing", fontsize=9)
            second.insert_text((278, 26), "41 of 65", fontsize=9)
            second.insert_text((24, 130), "the number of observations.", fontsize=10)
            second.insert_text((215, 85), "Another paragraph.", fontsize=10)
            second.insert_text((220, 480), "Review copy 41", fontsize=9)
            self.assertEqual(edge_text(pdf[0], last=True), "The estimate depends on")
            self.assertEqual(edge_text(pdf[1], last=False), "the number of observations.")

    def test_boundary_text_matches_folios_at_either_end(self):
        from babeldoc.format.pdf.split_manager import edge_text

        for first, second in [
            ("Review copy 40", "Review copy 41"),
            ("40 Review copy", "41 Review copy"),
            ("40 Review copy", "Review copy 41"),
            ("Review copy 40", "41 Review copy"),
        ]:
            with self.subTest(first=first, second=second), pymupdf.open() as pdf:
                for footer, body in [(first, "Measurements ended."), (second, "p values were recorded.")]:
                    page = pdf.new_page(width=380, height=500)
                    page.insert_text((24, 185), body, fontsize=10)
                    page.insert_text((24, 477), footer, fontsize=9)
                self.assertEqual(edge_text(pdf[0], last=True), "Measurements ended.")

    def test_near_margin_counts_are_not_running_page_numbers(self):
        from babeldoc.format.pdf.split_manager import edge_text

        for one, two in [("3 observations were excluded.", "4 observations were excluded."),
                         ("The sample size was 85", "The sample size was 230")]:
            with self.subTest(one=one, two=two), pymupdf.open() as pdf:
                for line in (one, two):
                    page = pdf.new_page(width=380, height=500)
                    page.insert_text((24, 477), line, fontsize=10)
                self.assertEqual(edge_text(pdf[0], last=True), one)

    def test_boundary_text_preserves_real_near_margin_prose_and_empty_page(self):
        from babeldoc.format.pdf.split_manager import edge_text

        with pymupdf.open() as pdf:
            pdf.new_page(width=380, height=500)
            page = pdf.new_page(width=380, height=500)
            page.insert_text((24, 26), "3 samples were excluded.", fontsize=9)
            self.assertEqual(edge_text(pdf[0], last=True), "")
            self.assertEqual(edge_text(pdf[1], last=False), "3 samples were excluded.")

    def test_split_boundary_uses_body_text_after_a_caption(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            source = Path(directory) / "split.pdf"
            with pymupdf.open() as pdf:
                first_page = pdf.new_page(width=340, height=180)
                first_page.insert_text((25, 140), "The result", fontsize=10)
                second_page = pdf.new_page(width=340, height=180)
                second_page.insert_text((25, 40), "Figure 1. Results.", fontsize=10)
                second_page.insert_text((25, 80), "is calculated using equation (1).", fontsize=10)
                pdf.save(source)
            config = TranslationConfig(
                LocalTranslator(), source, "en", "zh-CN", FixedLayout(),
                output_dir=directory, working_dir=Path(directory) / "work",
            )
            split_points = PageCountStrategy(1).determine_split_points(config)
            self.assertEqual([(point.start_page, point.end_page) for point in split_points], [(0, 1)])

    def test_terms_and_missing_reply_both_receive_the_whole_sentence(self):
        class Recorder(LocalTranslator):
            def __init__(self):
                self.terms = []
                self.inputs = []

            def llm_translate(self, prompt, **options):
                if "Input Text:" in prompt:
                    self.terms.append(prompt.split("Input Text:")[1].split("```")[1].strip())
                    return "[]"
                item, = json.loads(prompt.rsplit("## Here is the input:", 1)[1])
                self.inputs.append(item["input"])
                if len(self.inputs) == 1:
                    return "[]"
                return json.dumps([{"id": item["id"], "output": "级联网络用于正向与逆向设计。"}])

        sentence = "Cascaded networks support forward and inverse design."
        for sheets in [(("Cascaded networks support forward and", "inverse design."),),
                       (("Cascaded networks support forward and",), ("inverse design.",))]:
            translator = Recorder()
            result, text = self.run_pdf(
                translator, sheets, auto_extract_glossary=True,
                split_strategy=TranslationConfig.create_max_pages_per_part_split_strategy(1),
            )
            self.assertEqual(translator.terms, [sentence])
            self.assertEqual(translator.inputs, [sentence, sentence])
            self.assertEqual(result.quality["unresolved"], 0)
            self.assertEqual("".join(text.split()), "级联网络用于正向与逆向设计。")

    def test_cross_page_sentence_is_one_translation_and_two_physical_paragraphs(self):
        class Passage(LocalTranslator):
            def __init__(self):
                self.calls = []

            def llm_translate(self, prompt, **kwargs):
                rows = json.loads(prompt.split("## Here is the input:")[-1])
                self.calls.append(rows)
                return json.dumps([{"id": 0, "output": "级联网络用于正向与逆向设计。"}])

        sheets = [("Cascaded networks support forward and",), ("inverse design.",)]
        translator, cache = Passage(), BodyCache()
        for _ in range(2):
            result, text = self.run_pdf(translator, sheets, body_cache=cache, page_separator="\f")
            pages = ["".join(page.split()) for page in text.split("\f")]
            self.assertEqual(len(pages), 2)
            self.assertTrue(all(pages))
            self.assertEqual("".join(pages), "级联网络用于正向与逆向设计。")
            self.assertEqual(result.quality, {"outcome": "complete", "translated": 2, "unresolved": 0, "pages": []})
        self.assertEqual(len(translator.calls), 1)
        item, = translator.calls[0]
        self.assertEqual((item["id"], item["layout_label"]), (0, "cross_page_sentence"))
        self.assertEqual(item["input"], "Cascaded networks support forward and inverse design.")
        self.assertEqual(cache.writes, ["batch"])

    def test_cross_page_passage_with_an_interior_page_keeps_each_break_in_order(self):
        class Passage(LocalTranslator):
            def __init__(self):
                self.calls = []

            def llm_translate(self, prompt, **kwargs):
                rows = json.loads(prompt.split("## Here is the input:")[-1])
                self.calls.append(rows)
                output = "我们将信号送入滤波器，再测量输出功率。"
                if len(self.calls) == 1:
                    output = output.replace("再测量", "<page-break-2/>再测量")
                return json.dumps([{"id": 0, "output": output}])

        sheets = [("We send the signal through",), ("a filter and measure the",), ("output power.",)]
        translator, cache = Passage(), BodyCache()
        for _ in range(2):
            result, text = self.run_pdf(translator, sheets, body_cache=cache, page_separator="\f")
            pages = ["".join(page.split()) for page in text.split("\f")]
            self.assertEqual(len(pages), 3)
            self.assertTrue(all(pages))
            self.assertEqual("".join(pages), "我们将信号送入滤波器，再测量输出功率。")
            self.assertEqual(result.quality, {"outcome": "complete", "translated": 3, "unresolved": 0, "pages": []})
        self.assertEqual(len(translator.calls), 2)
        self.assertEqual(translator.calls[0], translator.calls[1])
        item, = translator.calls[0]
        self.assertEqual((item["id"], item["layout_label"]), (0, "cross_page_sentence"))
        self.assertEqual(item["input"], "We send the signal through a filter and measure the output power.")
        self.assertEqual(cache.writes, ["batch"])

    def test_cross_page_malformed_boundary_is_repaired_together_or_left_uncached(self):
        class Broken(LocalTranslator):
            def __init__(self, recover):
                self.calls = []
                self.recover = recover

            def llm_translate(self, prompt, **kwargs):
                self.last_prompt = prompt
                items = json.loads(prompt.rsplit("## Here is the input:", 1)[1])
                self.calls.append([item["input"] for item in items])
                output = "网络用于正向和<page-break/>逆向设计。"
                if self.recover and len(self.calls) == 2:
                    output = "网络用于正向和逆向设计。"
                return json.dumps([{"id": 0, "output": output}])

        sheets = [("Networks support forward and",), ("inverse design.",)]
        for recover in (False, True):
            with self.subTest(recover=recover):
                translator, cache = Broken(recover), BodyCache()
                result, text = self.run_pdf(translator, sheets, body_cache=cache)
                self.assertEqual(len(translator.calls), 2)
                self.assertNotIn("chemical formula", translator.last_prompt)
                self.assertEqual(translator.calls[0], translator.calls[1])
                self.assertEqual(translator.calls[1], ["Networks support forward and inverse design."])
                self.assertNotIn("<page-break", text)
                if recover:
                    self.assertEqual("".join(text.split()), "网络用于正向和逆向设计。")
                    self.assertEqual(cache.writes, ["batch"])
                    self.run_pdf(translator, sheets, body_cache=cache)
                    self.assertEqual(len(translator.calls), 2)
                else:
                    self.assertEqual(result.quality["pages"], [1, 2])
                    self.assertIn("Networks support", text)
                    self.assertIn("inverse design", text)
                    self.assertEqual(cache.writes, [])

    def test_cross_page_abbreviation_is_checked_across_the_break(self):
        class Passage(LocalTranslator):
            def __init__(self, replies):
                self.replies = iter(replies)
                self.prompts = []

            def llm_translate(self, prompt, **kwargs):
                self.prompts.append(prompt)
                return json.dumps([{"id": 0, "output": next(self.replies)}])

        definition = GlossaryEntry("finite element method (FEM)", "有限元法（FEM）")
        cases = [
            ("We use the finite element", "method (FEM) to simulate heat.",
             ["我们采用有限元法（XAI）模拟热传导。", "我们采用有限元法（FEM）模拟热传导。"]),
            ("We use the finite element method", "(FEM) to simulate heat.",
             ["我们采用有限元法（XAI）模拟热传导。", "我们采用有限元法（FEM）模拟热传导。"]),
            ("We use the finite element method (FEM) to", "simulate heat.",
             ["我们采用有限元法（FEM）模拟热传导。"]),
        ]
        for first, second, replies in cases:
            with self.subTest(first=first):
                translator, cache = Passage(replies), BodyCache()
                for _ in range(2):
                    result, text = self.run_pdf(translator, [(first,), (second,)], body_cache=cache,
                                                glossaries=[Glossary("manual", [definition])], page_separator="\f")
                    self.assertEqual(result.quality["outcome"], "complete")
                    pages = ["".join(page.split()) for page in text.split("\f")]
                    self.assertEqual(len(pages), 2)
                    self.assertTrue(all(pages))
                    self.assertEqual("".join(pages), replies[-1])
                self.assertEqual(len(translator.prompts), len(replies))
                self.assertEqual(cache.writes, ["batch"])

    def test_cross_page_measurement_retry_preserves_owners_and_caches_corrected_passage(self):
        class Passage(LocalTranslator):
            def __init__(self):
                self.prompts = []

            def llm_translate(self, prompt, **kwargs):
                rules, payload = prompt.rsplit("## Here is the input:", 1)
                self.prompts.append((rules, payload))
                source = json.loads(payload)[0]["input"]
                output = source.replace("The wavelength changes from", "波长从").replace(
                    " to ", "变为 ").replace("in this experiment.", "。")
                if len(self.prompts) == 1:
                    output += " 89.63 ％"
                return json.dumps([{"id": 0, "output": output}])

        sheets = [("The wavelength changes from 400 nm to",), ("900 nm in this experiment.",)]
        translator, cache = Passage(), BodyCache()
        with self.assertLogs("babeldoc.translation", level="INFO") as logs:
            for _ in range(2):
                result, text = self.run_pdf(translator, sheets, body_cache=cache, page_separator="\f")
                self.assertEqual(result.quality["outcome"], "complete")
                first_page, second_page = ["".join(page.split()) for page in text.split("\f")]
                self.assertIn("400nm", first_page)
                self.assertIn("900nm", second_page)
                self.assertEqual(first_page + second_page, "波长从400nm变为900nm。")
        self.assertIn("page=2 paragraph=1 fragment=2 missing=- extra=89.63%", "\n".join(logs.output))
        first, retry = translator.prompts
        passage = json.loads(first[1])[0]
        self.assertRegex(passage["input"], r'<f id="[1-9]\d*">400 nm</f> to <f id="[1-9]\d*">900 nm</f>')
        self.assertNotIn("source_text", passage)
        self.assertNotIn("values", passage)
        self.assertEqual(first[1].count("The wavelength changes from"), 1)
        self.assertIn("Physical fragment 2: missing=- extra=89.63%", retry[0])
        self.assertNotIn("every original marker exactly once in source order", retry[0])
        self.assertNotIn("Keep tags in order", retry[0])
        self.assertIn("Keep each style tag paired around its text", retry[0])
        self.assertEqual(first[1], retry[1])
        self.assertNotIn("chemical formula", first[0])
        self.assertIn("chemical formula", retry[0])
        self.assertNotIn("<page-break", first[0] + retry[0])
        self.assertEqual(cache.writes, ["batch"])

    def test_later_unchanged_fragment_keeps_first_numeric_error_and_its_location(self):
        class Passage(LocalTranslator):
            def __init__(self):
                self.prompts = []

            def llm_translate(self, prompt, **kwargs):
                rules, payload = prompt.rsplit("## Here is the input:", 1)
                self.prompts.append(rules)
                source = json.loads(payload)[0]["input"]
                output = source.replace("The wavelength changes from", "波长从").replace(" to ", "变为 ")
                if len(self.prompts) == 1:
                    output = "89.63% " + output
                else:
                    output = output.replace("in this experiment.", "。")
                return json.dumps([{"id": 0, "output": output}])

        sheets = [("The wavelength changes from 400 nm to",), ("900 nm in this experiment.",)]
        translator = Passage()
        with self.assertLogs("babeldoc.translation", level="INFO") as logs:
            result, text = self.run_pdf(translator, sheets, page_separator="\f")
        self.assertEqual(result.quality["outcome"], "complete")
        first_page, second_page = ["".join(page.split()) for page in text.split("\f")]
        self.assertIn("400nm", first_page)
        self.assertIn("900nm", second_page)
        self.assertEqual(first_page + second_page, "波长从400nm变为900nm。")
        self.assertIn("page=1 paragraph=1 fragment=1 missing=- extra=89.63%", "\n".join(logs.output))
        self.assertIn("Physical fragment 1: missing=- extra=89.63%", translator.prompts[1])

    def test_cross_page_reordered_formulas_use_first_reply_and_replay_original_glyphs(self):
        def reordered(item, _attempt):
            first, second = re.findall(r'<f id="[1-9]\d*">[^<>]+</f>', item["input"])
            return f"实验中波长变为 {second}，原值为 {first}。"

        translator = PassageTranslator(reordered)
        cache = BodyCache()
        sheets = [("The wavelength changes from 400 nm to",), ("900 nm in this experiment.",)]
        for _ in range(2):
            result, text = self.run_pdf(translator, sheets, body_cache=cache, page_separator="\f")
            self.assertEqual(result.quality["outcome"], "complete")
            self.assertEqual("".join(text.split()), "实验中波长变为900nm，原值为400nm。")
            self.assertTrue(all(page.strip() for page in text.split("\f")))
        self.assertEqual(len(translator.requests), 1)
        self.assertEqual(cache.writes, ["batch"])

    def test_algorithm_physical_rows_keep_original_formula_boundaries(self):
        class OneBlock:
            def handle_document(self, pages, pdf, config, save_debug_image):
                for page in pages:
                    yield page, YoloResult({0: "plain text"}, boxes=[
                        YoloBox(xyxy=np.array([15., 20., 320., 175.]), conf=np.float64(1), cls=0),
                    ])

        lines = ["Input: observations", "Output: estimates", "for each batch",
                 "Stop when error < 0.01", "Stop when loss < tolerance", "Initialize x = 0",
                 "Record the peak.", "record the minimum.", "Return x", "R = f(x)", "end for"]

        def translate_row(row, _attempt):
            return {"for each batch": "对每个批次", "end for": "结束循环"}.get(row["input"], "译文 " + row["input"])

        translator = PassageTranslator(translate_row)
        _, rendered = self.run_pdf(translator, [("\n".join(lines),)], layout=OneBlock())
        sent = [row for batch in translator.requests for row in batch]
        self.assertEqual([row["layout_label"] for row in sent], ["plain text"] * (len(lines) - 1))
        self.assertEqual([re.sub(r'<f id="\d+">', '<f>', row["input"]) for row in sent], [
            *lines[:3], "Stop when error < <f>0.01</f>", "Stop when loss < tolerance",
            "Initialize x = <f>0</f>", *lines[6:8], "Return <f>x</f>", "end for",
        ])
        for expected in ("对每个批次", "R=f(x)", "结束循环"):
            self.assertIn(expected, "".join(rendered.split()))

        controls = ["Input: samples", "Output: estimates", "while running do", "if F is not a vector space then",
                    "Project the sample.", "else", "Keep the sample.", "end if", "end while"]
        translator = PassageTranslator(lambda row, _: "否则" if row["input"] == "else" else "译文 " + row["input"])
        _, rendered = self.run_pdf(translator, [("\n".join(controls),)], layout=OneBlock())
        sent = [row for batch in translator.requests for row in batch]
        self.assertEqual([row["layout_label"] for row in sent], ["plain text"] * len(controls))
        self.assertEqual([re.sub(r'<f id="\d+">(.*?)</f>', r'\1', row["input"]) for row in sent], controls)
        self.assertRegex(sent[3]["input"], r'^if <f id="\d+">F</f> is not a vector space then$')
        self.assertIn("否则", "".join(rendered.split()))

    def test_labeled_values_and_math_are_replayed_at_the_returned_positions(self):
        def reply(row, _attempt):
            fields = re.findall(r'<f id="\d+">.*?</f>', row["input"])
            if row["input"].startswith("The delay"):
                return f"先检查{fields[1]}，延迟为{fields[0]} ms。"
            return f"如果误差小于{fields[0]}，就停止。"

        translator = PassageTranslator(reply)
        result, text = self.run_pdf(translator, [(
            "The delay = 15 ms. First check f(x) < 0.", "If the error < 0.01, stop.",
        )])
        (batch,) = translator.requests
        self.assertEqual([re.sub(r'<f id="\d+">', '<f>', row["input"]) for row in batch], [
            "The delay = <f>15</f> ms. First check <f>f(x) &lt; 0</f>.",
            "If the error < <f>0.01</f>, stop.",
        ])
        self.assertEqual(result.quality["unresolved"], 0)
        self.assertEqual("".join(text.split()), "先检查f(x)<0，延迟为15ms。如果误差小于0.01，就停止。")

    def test_same_condition_as_prose_and_as_a_quoted_literal(self):
        def reply(row, _attempt):
            value, literal = re.findall(r'<f id="\d+">.*?</f>', row["input"])
            return f"如果 x 小于 {value}，则输出“{literal}”。"

        translator = PassageTranslator(reply)
        result, text = self.run_pdf(translator, [('If x < 0, print "x < 0".',)])
        (item,), = translator.requests
        self.assertEqual(re.sub(r'<f id="\d+">', '<f>', item["input"]),
                         'If x < <f>0</f>, print "<f>x &lt; 0</f>".')
        self.assertEqual(result.quality["unresolved"], 0)
        self.assertEqual("".join(text.split()), "如果x小于0，则输出“x<0”。")

    def test_t11_contiguous_words_and_underscores_are_sent_as_printed(self):
        def translate_item(row, _attempt):
            return (row["input"].removeprefix("The ").replace(" uses the ", "采用")
                    .replace(" strategy.", "策略。").replace(" tracks ", "跟踪").replace(" daily.", "。"))

        translator = PassageTranslator(translate_item)
        result, text = self.run_pdf(translator, [
            ("The CNN_Model uses the best1bin strategy.", "Delta_Index tracks quill742beam daily."),
        ])
        (first, second), = translator.requests
        self.assertEqual(first["input"], "The CNN_Model uses the best1bin strategy.")
        self.assertEqual(second["input"], "Delta_Index tracks quill742beam daily.")
        self.assertEqual(result.quality["outcome"], "complete")
        self.assertEqual("".join(text.split()), "CNN_Model采用best1bin策略。Delta_Index跟踪quill742beam。")

    def test_t11_plain_paragraph_preserves_printed_underscores_without_formula_tags(self):
        source = "We read lower_case and Other_Field."
        translator = PassageTranslator(lambda row, _: row["input"].replace("We read ", "读取").replace(" and ", "和"))
        result, text = self.run_pdf(translator, [(source,)])
        (item,), = translator.requests
        self.assertEqual(item["input"], source)
        self.assertEqual(result.quality["outcome"], "complete")
        self.assertEqual("".join(text.split()), "读取lower_case和Other_Field.")

    def test_damaged_cross_page_marker_reports_its_id_and_original_fragment(self):
        class DamagedMarker(LocalTranslator):
            def __init__(self, copies):
                self.copies = copies
                self.identifiers = []

            def llm_translate(self, prompt, **kwargs):
                item, = json.loads(prompt.rsplit("## Here is the input:", 1)[1])
                first, second = re.findall(r'<f id="[1-9]\d*">[^<>]+</f>', item["input"])
                self.identifiers.append(re.fullmatch(r'<f id="([1-9]\d*)">900 nm</f>', second)[1])
                return json.dumps([{"id": 0, "output": f"波长从 {first} 变为 {second * self.copies}。"}])

        sheets = [("The wavelength changes from 400 nm to",), ("900 nm in this experiment.",)]
        for copies, reason in [(0, "missing_formula"), (2, "duplicate_marker")]:
            with self.subTest(copies=copies):
                translator, cache = DamagedMarker(copies), BodyCache()
                with self.assertLogs("babeldoc.translation", level="INFO") as logs:
                    result, text = self.run_pdf(translator, sheets, body_cache=cache, page_separator="\f")
                self.assertEqual(result.quality, {"outcome": "untranslated", "translated": 0, "unresolved": 2, "pages": [1, 2]})
                self.assertEqual([page.strip() for page in text.split("\f")], [lines[0] for lines in sheets])
                self.assertEqual(cache.writes, [])
                original, retry = translator.identifiers
                self.assertEqual(original, retry)
                diagnostics = [line for line in logs.output if f"reason={reason}" in line]
                self.assertEqual(len(diagnostics), 2)
                for line, retrying in zip(diagnostics, ("true", "false"), strict=True):
                    self.assertIn("page=2 paragraph=1 fragment=2", line)
                    self.assertRegex(line, r"batch=\d+ id=0 stage=CrossPage")
                    self.assertIn(f"retry={retrying} marker_id={original} module=reply", line)
                    self.assertNotIn("The wavelength", line)
                    self.assertNotIn("波长从", line)

    def test_multiline_cjk_title_avoids_stranding_a_single_character(self):
        class Layout:
            def handle_document(self, pages, pdf, config, save_debug_image):
                for page in pages:
                    yield page, YoloResult({0: "doc_title", 1: "plain text"}, boxes=[
                        YoloBox(xyxy=np.array([15., 15., 310., 120.]), conf=np.float64(1), cls=0),
                        YoloBox(xyxy=np.array([15., 122., 310., 153.]), conf=np.float64(1), cls=1),
                    ])

        class Title(LocalTranslator):
            def translate(self, text, **kwargs):
                if "body paragraph" in text:
                    return "清晰的正文段落。"
                return "分布式光纤传感网络中信号处理方法与实验测量结果分析研究"

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            source = Path(directory) / "title.pdf"
            with pymupdf.open() as pdf:
                page = pdf.new_page(width=340, height=160)
                for y, line in zip(
                    (38, 62, 86, 110),
                    ("Principles of optical sensing", "in distributed systems", "with experiments", "and analysis"),
                    strict=True,
                ):
                    page.insert_text((25 if y == 38 else 29, y), line, fontsize=20, fontname="hebo")
                page.insert_text((25, 140), "A clear body paragraph.", fontsize=10)
                pdf.save(source)
            result = translate(TranslationConfig(
                Title(), source, "en", "zh-CN", Layout(), no_dual=True, output_dir=directory,
                working_dir=Path(directory) / "work", pool_max_workers=1, auto_extract_glossary=False,
                use_rich_pbar=False, skip_scanned_detection=True, skip_clean=True,
            ))
            with pymupdf.open(result.mono_pdf_path) as pdf:
                lines = pdf[0].get_text(clip=pymupdf.Rect(0, 0, 340, 122)).strip().splitlines()
                self.assertEqual("".join(lines), Title().translate(""))
                self.assertEqual([len(s) for s in lines], [14, 13])

    def test_mixed_lists_preserve_order_and_font_across_columns(self):
        class Layout:
            def handle_document(self, pages, pdf, config, save_debug_image):
                for page in pages:
                    yield page, YoloResult({0: "plain text"}, boxes=[
                        YoloBox(xyxy=np.array([left, 15., left + 190., 130.]), conf=np.float64(1), cls=0)
                        for left in (15., 235.)
                    ])

        columns = [
            [("", "Initial checks:", "初步检查："), ("(iv) ", "Inspect sensors", "检查传感器"),
             ("(v) ", "Compare readings", "比较读数"), ("", "This completes the check.", "检查完成。")],
            [("", "Procedure:", "操作步骤："), ("[7]", "Keep optics", "保留光学元件"),
             ("[8]", "Record results", "记录结果"), ("", "The report is ready.", "报告已完成。")],
        ]

        class MoveMarkers(LocalTranslator):
            def __init__(self):
                self.moved = []

            def translate(self, text, **kwargs):
                for column in columns:
                    for _, english, chinese in column:
                        text = text.replace(english, chinese)
                marker = re.match(r'<f id="[1-9]\d*">[^<>]+</f>', text)
                if marker:
                    self.moved.append(marker.group())
                    return text[marker.end():].strip() + marker.group()
                return text

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            source = Path(directory) / "columns.pdf"
            with pymupdf.open() as pdf:
                page = pdf.new_page(width=440, height=160)
                for left, column in zip((25, 245), columns, strict=True):
                    for row, (prefix, english, _) in enumerate(column):
                        page.insert_text((left, 35 + row * 13), prefix + english, fontsize=10)
                pdf.save(source)
            translator = MoveMarkers()
            result = translate(TranslationConfig(
                translator, source, "en", "zh-CN", Layout(), no_dual=True, output_dir=directory,
                working_dir=Path(directory) / "work", pool_max_workers=1, auto_extract_glossary=False,
                use_rich_pbar=False, skip_scanned_detection=True, skip_clean=True,
                watermark_output_mode=WatermarkOutputMode.NoWatermark,
            ))
            self.assertEqual(result.quality["unresolved"], 0)
            with pymupdf.open(result.mono_pdf_path) as pdf:
                for left, column in zip((0, 220), columns, strict=True):
                    area = pymupdf.Rect(left, 0, left + 220, 140)
                    text = pdf[0].get_text(clip=area, sort=True)
                    expected = "".join(prefix.strip() + chinese for prefix, _, chinese in column)
                    self.assertEqual("".join(text.split()), expected)
                    sizes = {round(span["size"], 2) for block in pdf[0].get_text("dict", clip=area)["blocks"]
                             for line in block["lines"] for span in line["spans"]}
                    self.assertEqual(sizes, {10.0})
            self.assertEqual(len(translator.moved), 4)

    def test_section_heading_leaves_visible_space_above_cjk_body(self):
        class Layout:
            def handle_document(self, pages, pdf, config, save_debug_image):
                for page in pages:
                    yield page, YoloResult(
                        {0: "plain text", 1: "title"},
                        boxes=[YoloBox(xyxy=np.array(area), conf=np.float64(1), cls=kind)
                               for kind, area in [(0, [20., 18., 270., 37.]), (1, [20., 52., 115., 61.]),
                                                  (0, [20., 62., 270., 99.])]],
                    )

        class Heading(LocalTranslator):
            def translate(self, text, **kwargs):
                return text.replace("Earlier paragraph.", "前面的正文。").replace(
                    "METHODS", "方法").replace("Dataset preparation.", "数据集准备。")

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            source = Path(directory) / "heading.pdf"
            with pymupdf.open() as pdf:
                page = pdf.new_page(width=300, height=130)
                page.insert_text((25, 32), "Earlier paragraph.", fontsize=9)
                page.insert_text((25, 60), "METHODS", fontsize=11, fontname="hebo")
                page.insert_text((25, 70), "Dataset preparation.", fontsize=10, fontname="hebo")
                pdf.save(source)
            result = translate(TranslationConfig(
                Heading(), source, "en", "zh-CN", Layout(), no_dual=True, output_dir=directory,
                working_dir=Path(directory) / "work", pool_max_workers=1, auto_extract_glossary=False,
                use_rich_pbar=False, skip_scanned_detection=True, skip_clean=True,
            ))
            with pymupdf.open(result.mono_pdf_path) as pdf:
                page = pdf[0]
                spans = [s for b in page.get_text("dict", flags=0)["blocks"] for ln in b["lines"] for s in ln["spans"]]
                title = next(s for s in spans if "方法" in s["text"])
                body = next(s for s in spans if "数据集" in s["text"])
                self.assertGreaterEqual(title["size"], 10.9)
                self.assertGreaterEqual(body["origin"][1] - title["origin"][1], body["size"] + 1)
                strip = page.get_pixmap(matrix=pymupdf.Matrix(4, 4), colorspace=pymupdf.csGRAY,
                                        clip=pymupdf.Rect(22, 36, 49, 78))
                ink = np.frombuffer(strip.samples, dtype=np.uint8).reshape(strip.height, strip.width) < 150
                rows = np.flatnonzero(ink.any(axis=1))
                self.assertGreaterEqual(np.diff(rows).max(), 5)

    def test_cross_column_sentence_uses_one_id_and_returns_to_both_columns(self):
        class Layout:
            def handle_document(self, pages, pdf, config, save_debug_image):
                for page in pages:
                    yield page, YoloResult({0: "plain text"}, boxes=[
                        YoloBox(xyxy=np.array(area), conf=np.float64(1), cls=0)
                        for area in ([15., 105., 160., 143.], [180., 15., 328., 47.])
                    ])

        class Passage(LocalTranslator):
            def __init__(self):
                self.calls = []

            def llm_translate(self, prompt, **kwargs):
                self.calls.append(prompt)
                return json.dumps([{"id": 0, "output": "光信号经过一段传感光纤。"}])

        translator, cache = Passage(), BodyCache()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            source = Path(directory) / "columns.pdf"
            with pymupdf.open() as pdf:
                page = pdf.new_page(width=340, height=180)
                page.insert_text((25, 125), "The signal travels through", fontsize=10)
                page.insert_text((190, 35), "a length of sensing fiber.", fontsize=10)
                pdf.save(source)
            for _ in range(2):
                result = translate(TranslationConfig(
                    translator, source, "en", "zh-CN", Layout(), no_dual=True, body_cache=cache,
                    output_dir=directory, working_dir=Path(directory) / "work", pool_max_workers=1,
                    auto_extract_glossary=False, use_rich_pbar=False, skip_scanned_detection=True,
                    skip_clean=True,
                ))
                self.assertEqual(result.quality["translated"], 2)
                with pymupdf.open(result.mono_pdf_path) as pdf:
                    left = "".join(pdf[0].get_text(clip=pymupdf.Rect(0, 95, 162, 150)).split())
                    right = "".join(pdf[0].get_text(clip=pymupdf.Rect(165, 0, 340, 60)).split())
                    self.assertTrue(left and right)
                    self.assertEqual(left + right, "光信号经过一段传感光纤。")
            self.assertEqual(len(translator.calls), 1)
            self.assertNotIn("Keep each paragraph independent", translator.calls[0])
            rows = json.loads(translator.calls[0].rsplit("## Here is the input:", 1)[1])
            item, = rows
            self.assertEqual((item["id"], item["layout_label"]), (0, "cross_column_sentence"))
            self.assertEqual(item["input"], "The signal travels through a length of sensing fiber.")
            self.assertNotIn("<column-break", translator.calls[0])
            self.assertEqual(cache.writes, ["batch"])

    def test_cross_column_pair_and_formula_page(self):
        class Columns:
            def handle_document(self, pages, pdf, config, save_debug_image):
                for page in pages:
                    yield page, YoloResult(
                        {0: "cross_column_body:0:start", 1: "cross_column_body:0:continuation", 2: "isolate_formula"},
                        boxes=[YoloBox(xyxy=np.array(area), conf=np.float64(1), cls=kind)
                               for kind, area in [(0, [15., 105., 160., 143.]), (1, [180., 15., 328., 47.]),
                                                  (2, [20., 58., 156., 86.])]],
                    )

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            source = Path(directory) / "columns.pdf"
            with pymupdf.open() as pdf:
                page = pdf.new_page(width=340, height=180)
                page.insert_text((25, 125), "Apples are red.", fontsize=10)
                page.insert_text((190, 35), "Oceans are blue.", fontsize=10)
                page = pdf.new_page(width=340, height=180)
                page.insert_text((25, 75), "E = mc2", fontsize=10)
                pdf.save(source)
            result = translate(TranslationConfig(
                BodyTranslator(1), source, "en", "zh-CN", Columns(), no_dual=True,
                output_dir=directory, working_dir=Path(directory) / "work", pool_max_workers=1,
                auto_extract_glossary=False, use_rich_pbar=False, skip_scanned_detection=True,
                skip_clean=True,
            ))
            self.assertEqual(result.quality, {"outcome": "partial", "translated": 1, "unresolved": 1, "pages": [1]})
            with pymupdf.open(result.mono_pdf_path) as pdf:
                self.assertIn("苹果", pdf[0].get_text())
                self.assertIn("Oceans", pdf[0].get_text())
                self.assertIn("mc2", pdf[1].get_text())

    def test_write_failure_has_no_coverage_conclusion(self):
        from babeldoc.format.pdf.result_merger import ResultMerger
        from babeldoc.format.pdf.translation_config import TranslateResult

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            config = TranslationConfig(
                BodyTranslator(2), Path(directory) / "input.pdf", "en", "zh-CN",
                FixedLayout(), no_dual=True, output_dir=directory,
                auto_extract_glossary=False, use_rich_pbar=False,
            )
            part = TranslateResult(Path(directory) / "part.pdf", None)
            with patch.object(ResultMerger, "_merge_pdfs", side_effect=OSError("disk full")):
                with self.assertRaisesRegex(OSError, "disk full"):
                    ResultMerger(config).merge_results({0: part})

    def test_rejected_body_resends_identical_batch_once_and_caches_valid_reply(self):
        translator, cache = RejectingTranslator(), BodyCache()
        reply = '[{"id":0,"output":"苹果是红色的。"},{"id":1,"output":"海洋是蓝色的。"}]'
        with patch.object(translator, "llm_translate", side_effect=[translator.rejection, reply]) as send:
            for _ in range(2):
                result, text = self.run_pdf(translator, body_cache=cache)
                self.assertEqual(result.quality["outcome"], "complete")
                self.assertEqual("".join(text.split()), "苹果是红色的。海洋是蓝色的。")
        initial, resent = send.call_args_list
        self.assertEqual(initial, resent)
        self.assertTrue(initial.kwargs["rate_limit_params"]["body_batch"])
        self.assertEqual(cache.writes, ["batch"])

    def test_rejected_body_resend_repairs_only_missing_translation(self):
        translator, cache = RejectingTranslator(), BodyCache()
        replies = [translator.rejection, '[{"id":1,"output":"海水呈蓝色。"}]', "苹果是红色的。"]
        with patch.object(translator, "llm_translate", side_effect=replies) as send:
            result, text = self.run_pdf(translator, body_cache=cache)
        initial, resent, repair = send.call_args_list
        self.assertEqual(initial, resent)
        self.assertEqual(repair.args[0].rsplit("Now translate the following text:", 1)[1].strip(), "Apples are red.")
        self.assertEqual(result.quality["outcome"], "complete")
        self.assertEqual("".join(text.split()), "苹果是红色的。海水呈蓝色。")

    def test_rejected_body_resend_propagates_fatal_errors_without_singles(self):
        translator, cache = RejectingTranslator(), BodyCache()
        failure = RejectingTranslator(code="unsupported_parameter").rejection
        with patch.object(translator, "llm_translate", side_effect=[translator.rejection, failure]) as send:
            with self.assertRaises(openai.BadRequestError) as caught:
                self.run_pdf(translator, body_cache=cache)
        self.assertIs(caught.exception, failure)
        initial, resent = send.call_args_list
        self.assertEqual(initial, resent)
        self.assertEqual(cache.writes, [])

    def test_rejected_body_batch_rebuilds_cache_only_after_all_singles_pass(self):
        for code, headers, attempts in [
            (None, {}, 2),
            ("context_length_exceeded", {}, 1),
            ("input_too_long", {}, 1),
            (None, {"x-should-retry": "true"}, 1),
            (None, {"x-should-retry": "false"}, 1),
            (None, {"Retry-After": "120"}, 1),
            (None, {"Retry-After-Ms": "1500"}, 1),
        ]:
            with self.subTest(code=code, headers=headers):
                translator, cache = RejectingTranslator(code=code), BodyCache()
                translator.rejection.response.headers.update(headers)
                for _ in range(2):
                    result, text = self.run_pdf(translator, body_cache=cache)
                    self.assertEqual(result.quality, {"outcome": "complete", "translated": 2, "unresolved": 0, "pages": []})
                    self.assertEqual("".join(text.split()), "苹果是红色的。海洋是蓝色的。")
                self.assertEqual(translator.batches, [["Apples are red.", "Oceans are blue."]] * attempts)
                self.assertCountEqual(translator.singles, translator.batches[0])
                self.assertCountEqual(cache.writes, ["llm-single", "llm-single", "batch"])

    def test_rejected_body_single_keeps_original_and_continues_other_batches(self):
        sheets = [("Apples are red.", "Oceans are blue."),
                  ("Apples are red. Oceans are blue.", "Oceans are blue. Apples are red."),
                  ("Apples are red. Apples are red.", "Oceans are blue. Oceans are blue.")]
        translator, cache = RejectingTranslator(reject_single="Apples are red."), BodyCache()
        with self.assertLogs("babeldoc.translation", level="INFO") as logs:
            result, text = self.run_pdf(translator, sheets, body_cache=cache, page_separator="\f")
        self.assertEqual(result.quality, {"outcome": "partial", "translated": 5, "unresolved": 1, "pages": [1]})
        self.assertEqual(len(translator.batches), 5)
        self.assertEqual(translator.singles, ["Apples are red."])
        self.assertEqual(cache.writes, ["batch"] * 3)
        first, middle, last = text.split("\f")
        self.assertIn("Apples are red.", first)
        self.assertIn("海洋", first)
        self.assertIn("苹果", middle)
        self.assertIn("海洋", last)
        self.assertIn("HTTP 400 kind=batch decision=recover", "\n".join(logs.output))
        self.assertIn("HTTP 400 kind=llm-single decision=recover", "\n".join(logs.output))
        self.assertRegex("\n".join(logs.output), r"page=1 paragraph=1 .*stage=single .*reason=http_400")
        self.assertNotIn("Apples", "\n".join(logs.output))

    def test_rejected_body_repair_keeps_accepted_neighbor_without_caching_partial_batch(self):
        translator, cache = RejectingTranslator(reject_batch=False, reject_single="Apples are red."), BodyCache()
        translator.bad_batch = '[{"id":1,"output":"海水呈蓝色。"}]'
        result, text = self.run_pdf(translator, body_cache=cache)
        self.assertEqual(result.quality, {"outcome": "partial", "translated": 1, "unresolved": 1, "pages": [1]})
        self.assertEqual(translator.singles, ["Apples are red."])
        self.assertIn("海水呈蓝色。", text)
        self.assertIn("Apples are red.", text)
        self.assertEqual(cache.writes, [])

    def test_rejected_body_partial_batch_reuses_only_the_successful_single(self):
        translator, cache = RejectingTranslator(reject_single="Oceans are blue."), BodyCache()
        result, text = self.run_pdf(translator, body_cache=cache, pool_max_workers=2)
        self.assertEqual(result.quality, {"outcome": "partial", "translated": 1, "unresolved": 1, "pages": [1]})
        self.assertIn("苹果是红色的。", text)
        self.assertIn("Oceans are blue.", text)
        self.assertCountEqual(translator.singles, ["Apples are red.", "Oceans are blue."])
        self.assertEqual(cache.writes, ["llm-single"])
        retry = RejectingTranslator()
        result, text = self.run_pdf(retry, body_cache=cache)
        self.assertEqual(retry.singles, ["Oceans are blue."])
        self.assertEqual(result.quality["outcome"], "complete")
        self.assertIn("海洋是蓝色的。", text)
        self.assertCountEqual(cache.writes, ["llm-single", "llm-single", "batch"])

    def test_rejected_body_repair_propagates_cancellation_auth_and_failover_exhaustion(self):
        response = httpx.Response(401, request=httpx.Request("POST", "https://translator.invalid"))
        auth_error = openai.AuthenticationError("Invalid API key", response=response, body=None)
        for failure in (asyncio.CancelledError(), auth_error, RuntimeError("LLM_FAILOVER_EXHAUSTED")):
            with self.subTest(failure=type(failure)):
                translator, cache = RejectingTranslator(), BodyCache()
                with patch.object(translator, "translate", side_effect=failure):
                    with self.assertRaises(type(failure)):
                        self.run_pdf(translator, sheets=[("Apples are red.",)], body_cache=cache)
                self.assertEqual(translator.singles, ["Apples are red."])
                self.assertEqual(cache.writes, [])

    def test_rejected_body_passage_stays_joined_and_reports_both_pages(self):
        sheets = [("The wavelength changes from 400 nm to",), ("900 nm in this experiment.",)]
        translator, cache = RejectingTranslator(), BodyCache()
        with self.assertLogs("babeldoc.translation", level="INFO") as logs:
            result, text = self.run_pdf(translator, sheets, body_cache=cache, page_separator="\f")
        self.assertEqual(result.quality, {"outcome": "untranslated", "translated": 0, "unresolved": 2, "pages": [1, 2]})
        initial, retry = translator.batches
        self.assertEqual(initial, retry)
        self.assertEqual(len(initial), 1)
        self.assertRegex(initial[0], r'<f id="[1-9]\d*">400 nm</f> to <f id="[1-9]\d*">900 nm</f>')
        self.assertEqual(translator.singles, [])
        self.assertEqual([page.strip() for page in text.split("\f")], [lines[0] for lines in sheets])
        self.assertEqual(cache.writes, [])
        self.assertIn("reason=http_400 retry=false", "\n".join(logs.output))

    def test_rejected_body_oversized_passage_is_never_cut_or_resent(self):
        sheets = [("The wavelength changes from 400 nm to",), ("900 nm in this experiment.",)]
        translator = RejectingTranslator(code="context_length_exceeded")
        result, text = self.run_pdf(translator, sheets, page_separator="\f")
        self.assertEqual(len(translator.batches), 1)
        self.assertEqual(translator.singles, [])
        self.assertEqual(result.quality, {"outcome": "untranslated", "translated": 0, "unresolved": 2, "pages": [1, 2]})
        self.assertEqual([page.strip() for page in text.split("\f")], [lines[0] for lines in sheets])

    def test_rejected_body_configuration_still_stops_with_original_error(self):
        for code, param in [("unsupported_parameter", None), (None, "model"), ("insufficient_quota", None)]:
            with self.subTest(code=code, param=param):
                translator, cache = RejectingTranslator(code=code, param=param), BodyCache()
                translator.rejection.request_id = "req-test"
                with self.assertLogs("babeldoc.translation", level="WARNING") as logs:
                    with self.assertRaises(openai.BadRequestError) as caught:
                        self.run_pdf(translator, body_cache=cache)
                self.assertIs(caught.exception, translator.rejection)
                self.assertEqual(translator.singles, [])
                self.assertEqual(cache.writes, [])
                diagnostic, = [line for line in logs.output if "HTTP 400" in line]
                for field in ("kind=batch", "decision=stop", f"code={code}", "type=invalid_request_error",
                              f"param={param}", "request_id=req-test"):
                    self.assertIn(field, diagnostic)
                self.assertNotIn("Apples", diagnostic)
                self.assertNotIn("The request could not be processed", diagnostic)

    def test_rejected_body_logs_distinguish_empty_fields_and_omit_free_text(self):
        translator = RejectingTranslator(code="", param="Apples are red.\nextra line")
        translator.rejection.request_id = "sk-private-test-value"
        with self.assertLogs("babeldoc.translation", level="WARNING") as logs:
            with self.assertRaises(openai.BadRequestError):
                self.run_pdf(translator, body_cache=BodyCache())
        diagnostic, = [line for line in logs.output if "HTTP 400" in line]
        self.assertIn('code=""', diagnostic)
        self.assertIn("param=<redacted>", diagnostic)
        self.assertIn("request_id=<redacted>", diagnostic)
        self.assertNotIn("Apples", diagnostic)
        self.assertNotIn("private-test-value", diagnostic)

    def test_network_failure_never_commits(self):
        class Offline(BodyTranslator):
            def llm_translate(self, prompt, **kwargs):
                raise TimeoutError("offline")

        cache = BodyCache()
        with self.assertRaisesRegex(TimeoutError, "offline"):
            self.run_pdf(Offline(2), body_cache=cache)
        self.assertEqual(cache.writes, [])

    def test_gateway_failure_keeps_only_valid_in_flight_translations_for_retry(self):
        class Staggered(BodyTranslator):
            def __init__(self, plain, valid):
                super().__init__(2, plain=plain)
                self.valid = valid
                self.started = threading.Barrier(2, timeout=5)
                self.calls = []

            def answer(self, prompt, send):
                self.calls.append(prompt)
                if len(self.calls) > 2:
                    raise AssertionError("queued work or repair was sent after the timeout")
                if self.started.wait() == 0:
                    raise TimeoutError("HTTP 504 first failure")
                # Deliver the other reply after the first exception reaches the scheduler.
                time.sleep(0.15)
                return send(prompt) if self.valid else ""

            def llm_translate(self, prompt, **kwargs):
                return self.answer(prompt, super().llm_translate)

            def translate(self, text, **kwargs):
                if self.plain:
                    return self.answer(text, super().translate)
                return super().translate(text, **kwargs)

        # With two paragraphs per page the planner makes two cross-page batches
        # and two single-page batches. The ordinary path sends six paragraphs.
        sheets = [("Apples are red.", "Oceans are blue."),
                  ("Apples are red. Oceans are blue.", "Oceans are blue. Apples are red."),
                  ("Apples are red. Apples are red.", "Oceans are blue. Oceans are blue.")]
        for plain in (False, True):
            for valid in (True, False):
                with self.subTest(plain=plain, valid=valid):
                    cache = BodyCache()
                    stalled = Staggered(plain, valid)
                    with self.assertRaisesRegex(TimeoutError, "HTTP 504 first failure"):
                        self.run_pdf(stalled, sheets, body_cache=cache, pool_max_workers=2)
                    self.assertEqual(len(stalled.calls), 2)
                    self.assertEqual(cache.writes, ["plain" if plain else "batch"] if valid else [])
                    retry = BodyTranslator(2, plain=plain)
                    result, text = self.run_pdf(retry, sheets, body_cache=cache)
                    self.assertEqual(len(retry.requests), (6 if plain else 4) - int(valid))
                    self.assertEqual(result.quality["outcome"], "complete")
                    self.assertIn("苹果", text)
                    self.assertIn("海洋", text)

    def test_no_content_and_explicit_skip(self):
        result, _ = self.run_pdf(BodyTranslator(0), sheets=[("12345", "67890")])
        self.assertEqual(result.quality, {"outcome": "no_content", "translated": 0, "unresolved": 0, "pages": []})
        for option in ("skip_translation", "only_parse_generate_pdf"):
            result, _ = self.run_pdf(BodyTranslator(0), **{option: True})
            self.assertIsNone(result.quality)

    def test_split_and_selected_pages_retain_source_numbers(self):
        sheets = [("These remain unchanged.", "They remain unchanged."),
                  ("Apples are red.", "Oceans are blue.")]
        split = TranslationConfig.create_max_pages_per_part_split_strategy(1)
        result, _ = self.run_pdf(BodyTranslator(2), sheets, split_strategy=split)
        self.assertEqual(result.quality, {"outcome": "partial", "translated": 2, "unresolved": 2, "pages": [1]})
        for strategy in (None, split):
            result, _ = self.run_pdf(BodyTranslator(0), sheets, pages="2", split_strategy=strategy)
            self.assertEqual(result.quality, {"outcome": "untranslated", "translated": 0, "unresolved": 2, "pages": [2]})

    def test_body_cache_only_commits_accepted_requests(self):
        for invalid in ("not json", '[{"id":0,"output":"苹果"},{"id":0,"output":"海洋"}]'):
            with self.subTest(invalid=invalid):
                cache = BodyCache()
                translator = BodyTranslator(2, bad_batch=invalid)
                self.run_pdf(translator, body_cache=cache)
                self.assertEqual(cache.writes, ["llm-single", "llm-single"])
                self.assertEqual(translator.requests, [("batch", True), ("llm-single", True), ("llm-single", True)])
                translator.bad_batch = None
                for _ in range(2):
                    result, _ = self.run_pdf(translator, body_cache=cache)
                    self.assertEqual(result.quality["outcome"], "complete")
                self.assertEqual(cache.writes, ["llm-single", "llm-single", "batch"])
                self.assertEqual(translator.requests[3:], [("batch", True)])

    def test_partial_batch_only_requests_the_unassigned_paragraph_once(self):
        class PartialBatch(BodyTranslator):
            def __init__(self, extra_rows):
                super().__init__(2)
                self.extra_rows = extra_rows
                self.batches = []
                self.singles = []

            def llm_translate(self, prompt, rate_limit_params=None, **kwargs):
                if "## Here is the input:" in prompt:
                    items = json.loads(prompt.rsplit("## Here is the input:", 1)[1])
                    self.batches.append([row["input"] for row in items])
                    rows = [{"id": items[1]["id"], "output": "海水呈蓝色。"}]
                    return json.dumps(rows + self.extra_rows, ensure_ascii=False)
                self.singles.append(prompt.rsplit("Now translate the following text:", 1)[1].strip())
                return super().llm_translate(prompt, rate_limit_params, **kwargs)

        for extra_rows in [
            [], [{"output": "错误。"}], [{"id": -1, "output": "错误。"}], [{"id": 0, "input": "Apples are red."}],
            [{"id": 0, "output": "错误甲。"}, {"id": 0, "output": "错误乙。"}],
        ]:
            with self.subTest(extra_rows=extra_rows):
                translator = PartialBatch(extra_rows)
                cache = BodyCache()
                result, text = self.run_pdf(translator, body_cache=cache)
                self.assertEqual(translator.batches, [["Apples are red.", "Oceans are blue."]])
                self.assertEqual(translator.singles, ["Apples are red."])
                self.assertEqual(cache.writes, ["llm-single"])
                self.assertEqual(result.quality, {"outcome": "complete", "translated": 2, "unresolved": 0, "pages": []})
                self.assertLess(text.index("苹果是红色的。"), text.index("海水呈蓝色。"))
                self.assertNotIn("错误", text)

    def test_unmarked_prose_accepts_numbers_and_length_changes_without_resubmission(self):
        replies = {"Apples are red.": "红苹果有42个。", "Oceans are blue.": "海洋在阳光下呈现明亮而又深邃的蓝色。"}

        class Prose(BodyTranslator):
            def translate(self, text, **kwargs):
                super().translate(text, **kwargs)
                return replies[text]

        for plain in (False, True):
            with self.subTest(plain=plain):
                translator = Prose(0, plain=plain)
                result, text = self.run_pdf(translator)
                self.assertEqual([kind for kind, _ in translator.requests], ["plain", "plain"] if plain else ["batch"])
                self.assertEqual(result.quality["outcome"], "complete")
                for reply in replies.values():
                    self.assertIn(reply, "".join(text.split()))

    def test_repair_only_rejected_output_and_reuse_valid_neighbors(self):
        class RepairTranslator(BodyTranslator):
            def __init__(self, corrupt, apple, ocean):
                super().__init__(2)
                self.corrupt = corrupt
                self.apple = apple
                self.ocean = ocean
                self.singles = []

            def llm_translate(self, prompt, rate_limit_params=None, **kwargs):
                if "## Here is the input:" in prompt:
                    self.requests.append("batch")
                    self.batch_prompt = prompt
                    rows = json.loads(prompt.rsplit("## Here is the input:", 1)[1])
                    self.first = rows[0]["input"]
                    valid = self.first.replace("Fidelity is", "保真度为").replace(self.apple, "苹果是红色的。")
                    bad = self.corrupt(valid)
                    return json.dumps([{"id": 1, "output": rows[1]["input"].replace(self.ocean, "海水呈蓝色。")},
                                       {"id": 0, "output": bad}], ensure_ascii=False)
                self.retry_prompt = prompt
                self.singles.append(prompt.rsplit("Now translate the following text:", 1)[1].strip())
                return self.singles[-1].replace("Fidelity is", "保真度为").replace(self.apple, "苹果是红色的。")

        for line, reason, corrupt, reference in [
            ("Fidelity is 99.63%.", "missing_formula", lambda text: re.sub(r'<f id="[1-9]\d*">99\.63%</f>', "", text), False),
            ("Fidelity is 99.63%.", "measurement_mismatch", lambda s: s + " 89.63%", False),
            ("Apples are red.", "empty_output", lambda _s: "  ", False),
            ('Chen, A. "Apples are red" 2024', "invalid_reference", lambda s: s.replace("<ref-0/>", ""), True),
            ('Chen, A. "Apples are red" 2024', "invalid_reference", lambda s: s.replace("<ref-0/>", "<ref-0/><ref-0/>"), True),
            ('Chen, A. "Apples are red" 2024', "invalid_reference",
             lambda text: re.sub(r"<ref-([01])/>", lambda match: f"<ref-{1 - int(match[1])}/>", text), True),
        ]:
            with self.subTest(reason=reason, reference=reference):
                apple, ocean = ("Apples are red", "Oceans are blue") if reference else ("Apples are red.", "Oceans are blue.")
                translator, cache = RepairTranslator(corrupt, apple, ocean), BodyCache()
                sheets = [(line, ReferenceEntries.citation(ocean) if reference else ocean)]
                options = {
                    "body_cache": cache,
                    "layout": ReferenceEntries() if reference else FixedLayout(),
                    "translate_references": reference,
                }
                with self.assertLogs("babeldoc.translation", level="INFO") as logs:
                    result, text = self.run_pdf(translator, sheets, **options)
                self.assertEqual(translator.singles, [translator.first])
                self.assertEqual("chemical formula" in translator.retry_prompt, reason == "measurement_mismatch")
                self.assertEqual(result.quality, {"outcome": "complete", "translated": 2, "unresolved": 0, "pages": []})
                self.assertIn("海水呈蓝色。", text)
                self.assertIn("保真度为99.63%" if "Fidelity" in line else "苹果是红色的。", "".join(text.split()))
                if "Fidelity" in line:
                    self.assertRegex(translator.first, r'<f id="[1-9]\d*">99\.63%</f>')
                    self.assertEqual(translator.batch_prompt.count("99.63%"), 1)
                    self.assertEqual(translator.retry_prompt.count("99.63%"), 1)
                if reference:
                    for metadata in ("Chen", "2024"):
                        self.assertNotIn(metadata, translator.batch_prompt)
                        self.assertNotIn(metadata, translator.retry_prompt)
                        self.assertEqual(text.count(metadata), 1)
                self.assertNotIn("89.63%", text)
                report = "\n".join(logs.output)
                self.assertIn(f"reason={reason}", report)
                self.assertIn("page=1 paragraph=1", report)
                self.assertIn("repair=accepted", report)
                self.assertNotIn("Oceans", report)
                self.assertNotIn("保真度", report)
                if reason == "measurement_mismatch":
                    self.assertIn("fragment=1 missing=- extra=89.63%", report)
                    self.assertIn("Physical fragment 1: missing=- extra=89.63%", translator.retry_prompt)
                self.assertNotIn("89.63%", str(list(cache.values.values())))
                self.assertEqual(self.run_pdf(translator, sheets, **options)[1], text)
                self.assertEqual(translator.requests, ["batch"])
                self.assertEqual(translator.singles, [translator.first])

    def test_missing_glossary_term_retries_only_the_incomplete_paragraph_with_visible_numbers(self):
        class MissingTerm(BodyTranslator):
            def __init__(self, recover):
                super().__init__(2)
                self.recover = recover
                self.prompts = []

            def llm_translate(self, prompt, **kwargs):
                self.prompts.append(prompt)
                return super().llm_translate(prompt, **kwargs)

            def translate(self, text, **kwargs):
                subject = "输出层有" if self.recover and len(self.prompts) == 2 else "共有"
                return super().translate(text, **kwargs).replace("The output layer has", subject).replace("nodes.", "个节点。")

        sentence = "The output layer has 4 nodes."
        sheets = [(sentence, "Oceans are blue.")]
        for recover in (True, False):
            with self.subTest(recover=recover):
                translator, cache = MissingTerm(recover), BodyCache()
                options = {
                    "body_cache": cache,
                    "glossaries": [Glossary("manual", [GlossaryEntry("output layer", "输出层")])],
                }
                with self.assertLogs("babeldoc.translation", level="INFO") as logs:
                    result, text = self.run_pdf(translator, sheets, **options)
                self.assertIn("reason=missing_glossary_term", "\n".join(logs.output))
                batch, repair = translator.prompts
                rejected, neighbor = json.loads(batch.rsplit("## Here is the input:", 1)[1])
                self.assertRegex(rejected["input"], r'<f id="[1-9]\d*">4</f>')
                self.assertNotIn("source_text", rejected)
                self.assertNotIn("values", rejected)
                self.assertNotIn("source_text", neighbor)
                self.assertNotIn(neighbor["input"], repair)
                self.assertEqual(batch.count("The output layer has"), 1)
                self.assertEqual(repair.count("The output layer has"), 1)
                self.assertIn("输出层", repair)
                self.assertEqual(repair.rsplit("Now translate the following text:", 1)[1].strip(), rejected["input"])
                self.assertIn("海洋是蓝色的。", text)
                if recover:
                    self.assertEqual(result.quality, {"outcome": "complete", "translated": 2, "unresolved": 0, "pages": []})
                    self.assertEqual("".join(text.split()), "输出层有4个节点。海洋是蓝色的。")
                    self.assertCountEqual(cache.writes, ["batch", "llm-single"])
                    self.assertEqual(self.run_pdf(translator, sheets, **options)[1], text)
                    self.assertEqual(len(translator.prompts), 2)
                else:
                    self.assertEqual(result.quality, {"outcome": "partial", "translated": 1, "unresolved": 1, "pages": [1]})
                    self.assertEqual("".join(text.split()), "Theoutputlayerhas4nodes.海洋是蓝色的。")
                    self.assertEqual(cache.writes, [])

    def test_reordered_abbreviations_keep_abstract_and_body_source_fonts(self):
        abstract = "Explainable AI (XAI) uses machine learning (ML)."
        body = "We study Explainable AI (XAI)."
        translated_abstract = "基于机器学习（ML）的可解释人工智能（XAI）。"
        translated_body = "我们研究可解释人工智能（XAI）。"

        class ReorderedDefinitions(LocalTranslator):
            def translate(self, text, **kwargs):
                return text.replace(abstract, translated_abstract).replace(body, translated_body)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            source = Path(directory) / "abbreviations.pdf"
            with pymupdf.open() as pdf:
                page = pdf.new_page(width=340, height=180)
                page.insert_text((25, 40), abstract, fontsize=10, fontname="hebo")
                page.insert_text((25, 90), body, fontsize=10, fontname="tiro")
                pdf.save(source)
            result = translate(TranslationConfig(
                ReorderedDefinitions(), source, "en", "zh-CN", FixedLayout(), no_dual=True,
                output_dir=directory, working_dir=Path(directory) / "work", pool_max_workers=1,
                auto_extract_glossary=False, use_rich_pbar=False, skip_scanned_detection=True,
                skip_clean=True,
            ))
            self.assertEqual(result.quality["outcome"], "complete")
            with pymupdf.open(result.mono_pdf_path) as pdf:
                self.assertEqual("".join(pdf[0].get_text().split()), translated_abstract + translated_body)
                fonts = [span["font"] for block in pdf[0].get_text("dict", flags=0)["blocks"]
                         for line in block["lines"] for span in line["spans"]
                         for letter in span["text"] if letter.isascii() and letter.isalpha()]
                self.assertEqual(fonts, ["Helvetica-Bold"] * len("MLXAI") + ["Times-Roman"] * len("XAI"))

    def test_automatic_abbreviation_pairs_move_together_and_only_mismatches_retry(self):
        source = "Explainable AI (XAI): Shapley Additive Explanations (SHAP)."
        reordered = "基于沙普利加性解释（SHAP）的可解释人工智能（XAI）。"
        mismatched = "基于沙普利加性解释（XAI）的可解释人工智能（SHAP）。"

        class Abbreviations(BodyTranslator):
            def __init__(self, replies):
                super().__init__(2)
                self.replies = iter(replies)
                self.inputs = []

            def llm_translate(self, prompt, rate_limit_params=None, **kwargs):
                if "### Extraction Rules" in prompt:
                    return json.dumps([
                        {"src": "Explainable AI (XAI)", "tgt": "可解释人工智能（XAI）"},
                        {"src": "Shapley Additive Explanations (SHAP)", "tgt": "沙普利加性解释（SHAP）"},
                    ])
                return super().llm_translate(prompt, rate_limit_params, **kwargs)

            def translate(self, text, **kwargs):
                self.inputs.append(text)
                return next(self.replies) if text == source else super().translate(text, **kwargs)

        neighbor = "Oceans are blue."
        for replies in [(reordered,), (mismatched, reordered), (mismatched, mismatched)]:
            with self.subTest(replies=replies):
                translator, cache = Abbreviations(replies), BodyCache()
                options = {
                    "auto_extract_glossary": True,
                    "save_auto_extracted_glossary": False,
                    "body_cache": cache,
                }
                result, text = self.run_pdf(translator, [(source, neighbor)], **options)
                expected_inputs = [source, neighbor] + [source] * (len(replies) - 1)
                self.assertEqual(translator.inputs, expected_inputs)
                if replies[-1] == reordered:
                    self.assertEqual(result.quality["outcome"], "complete")
                    self.assertEqual("".join(text.split()), reordered + "海洋是蓝色的。")
                    self.assertEqual(self.run_pdf(translator, [(source, neighbor)], **options)[1], text)
                    self.assertEqual(translator.inputs, expected_inputs)
                else:
                    self.assertEqual(result.quality, {"outcome": "partial", "translated": 1, "unresolved": 1, "pages": [1]})
                    self.assertEqual("".join(text.split()), source.replace(" ", "") + "海洋是蓝色的。")
                    self.assertEqual(cache.writes, [])

    def test_repeated_inline_values_keep_distinct_ids_in_batch_and_ordinary_llm_requests(self):
        class RepeatedValue(BodyTranslator):
            def translate(self, text, **kwargs):
                self.marked_text = text
                return text.replace("The input has", "输入层有").replace("and the output has", "和输出层有").replace("nodes", "个节点")

        sheets = [("The input has 4 nodes and the output has 4 nodes.",)]
        for batch in (True, False):
            with self.subTest(batch=batch), patch("babeldoc.format.pdf.high_level.translator_supports_llm", return_value=batch):
                translator, cache = RepeatedValue(2), BodyCache()
                options = {"body_cache": cache}
                result, text = self.run_pdf(translator, sheets, **options)
                self.assertEqual(result.quality["outcome"], "complete")
                identifiers = re.findall(r'<f id="([1-9]\d*)">4</f>', translator.marked_text)
                self.assertEqual(len(identifiers), 2)
                self.assertNotEqual(*identifiers)
                self.assertIn("输入层有4个节点和输出层有4个节点", "".join(text.split()))
                (kind, prompt), = cache.values
                self.assertEqual(kind, "batch" if batch else "llm-single")
                self.assertEqual(prompt.count("The input has"), 1)
                self.assertNotIn("source_text", prompt)
                self.assertNotIn('"values"', prompt)
                self.assertNotIn("formula_placeholders_hint", prompt)
                self.assertNotIn("Formula placeholder hint", prompt)
                self.assertEqual(self.run_pdf(translator, sheets, **options)[1], text)
                self.assertEqual(len(translator.requests), 1)

    def test_condition_repair_and_cache_preserve_signs_when_clauses_move(self):
        class Conditions(BodyTranslator):
            def __init__(self):
                super().__init__(2)
                self.conditions = []

            def translate(self, text, **kwargs):
                if not text.startswith("Increase"):
                    return super().translate(text, **kwargs)
                self.conditions.append(text)
                positive, negative = text.removeprefix("Increase if ").removesuffix(".").split("and decrease if ")
                answer = f"当{negative.strip()}时减小，当{positive.strip()}时增大。"
                return answer.replace("&gt;", "&lt;") if len(self.conditions) == 1 else answer

        translator, cache = Conditions(), BodyCache()
        sheets = [("Increase if f(x) > 0 and decrease if f(x) < 0.", "Oceans are blue.")]
        options = {"body_cache": cache}
        result, text = self.run_pdf(translator, sheets, **options)
        self.assertRegex(translator.conditions[0], r'Increase if <f id="[1-9]\d*">f\(x\) &gt; 0</f> and decrease if <f id="[1-9]\d*">f\(x\) &lt; 0</f>\.')
        self.assertEqual(result.quality["unresolved"], 0)
        self.assertIn("当f(x)<0时减小，当f(x)>0时增大。", "".join(text.split()))
        self.assertEqual(len(translator.conditions), 2)
        self.assertEqual(*translator.conditions)
        self.assertEqual([kind for kind, _ in translator.requests], ["batch", "llm-single"])
        for kind, prompt in cache.values:
            self.assertEqual(prompt.count("f(x) &gt; 0"), 1, kind)
            self.assertNotIn("formula_placeholders_hint", prompt)
            self.assertNotIn("Formula placeholder hint", prompt)
        self.assertEqual(self.run_pdf(translator, sheets, **options)[1], text)
        self.assertEqual(len(translator.conditions), 2)

    def test_complex_copy_repair_keeps_the_original_marker_and_cache_key(self):
        expression = "h = f(g(x, y), z + 1)"
        sheets = [(f"Evaluate {expression} first.", "Oceans are blue.")]

        class DamagedExpression(LocalTranslator):
            def __init__(self, repeated):
                self.prompts = []
                self.repeated = repeated

            def llm_translate(self, prompt, **options):
                self.prompts.append(prompt)
                return super().llm_translate(prompt, **options)

            def translate(self, text, **options):
                if "Oceans" in text:
                    return "海洋是蓝色的。"
                reply = text.replace("Evaluate", "首先计算").replace("first.", "。")
                if sum("Evaluate" in prompt for prompt in self.prompts) == 1:
                    return reply.replace("z + 1", "z - 1")
                return reply + expression if self.repeated else reply

        for batch in (True, False):
            for repeated in (False, True):
                with self.subTest(batch=batch, repeated=repeated), patch(
                    "babeldoc.format.pdf.high_level.translator_supports_llm", return_value=batch
                ):
                    translator, cache = DamagedExpression(repeated), BodyCache()
                    result, text = self.run_pdf(translator, sheets, body_cache=cache)
                    requests = [prompt for prompt in translator.prompts if "Evaluate" in prompt]
                    self.assertEqual(len(requests), 2, requests)
                    first, retry = requests
                    if batch:
                        rows = json.loads(first.rsplit("## Here is the input:", 1)[1])
                        source, = [row["input"] for row in rows if "Evaluate" in row["input"]]
                    else:
                        source = first.rsplit("Now translate the following text:", 1)[1].strip()
                    identifier = re.search(r'<f id="([1-9]\d*)">h = f', source)[1]
                    marker = f'<f id="{identifier}">{expression}</f>'
                    self.assertIn(marker, source)
                    self.assertNotIn("Oceans", retry)
                    self.assertNotIn("math_context = ", retry)
                    self.assertEqual(retry.count(expression), 1)
                    self.assertIn(marker, retry.rsplit("Now translate the following text:", 1)[1])
                    self.assertEqual(result.quality["unresolved"], int(repeated))
                    self.assertIn("海洋是蓝色的。", "".join(text.split()))
                    self.assertNotIn("z-1", "".join(text.split()))
                    self.assertEqual("".join(text.split()).count("h=f(g(x,y),z+1)"), 1)
                    written = {prompt: output for (_, prompt), output in cache.values.items() if "Evaluate" in prompt}
                    if repeated:
                        self.assertEqual(written, {})
                    else:
                        self.assertIn(expression, written[first])
                        self.assertNotIn("z - 1", written[first])
                        before = len(translator.prompts)
                        self.assertEqual(self.run_pdf(translator, sheets, body_cache=cache)[1], text)
                        self.assertEqual(len(translator.prompts), before)

    def test_corrected_quantity_echo_is_not_kept_in_successful_cache_entries(self):
        class EchoQuantity(LocalTranslator):
            def __init__(self, need_retry):
                self.need_retry = need_retry
                self.calls = 0

            def translate(self, text, **options):
                self.calls += 1
                if self.need_retry and self.calls == 1:
                    return "间距有误。"
                marker = re.search(r'<f id="[1-9]\d*">3 nm</f>', text)[0]
                return f"间距为{marker} 3 nm。"

        sheets = [("The spacing is 3 nm.",)]
        for batch in (True, False):
            for need_retry in (False, True):
                with self.subTest(batch=batch, need_retry=need_retry), patch(
                    "babeldoc.format.pdf.high_level.translator_supports_llm", return_value=batch
                ):
                    translator, cache = EchoQuantity(need_retry), BodyCache()
                    result, text = self.run_pdf(translator, sheets, body_cache=cache)
                    self.assertEqual(result.quality["unresolved"], 0)
                    self.assertEqual("".join(text.split()), "间距为3nm。")
                    self.assertEqual(translator.calls, 1 + need_retry)
                    self.assertTrue(cache.values)
                    for accepted in cache.values.values():
                        self.assertEqual(accepted.count("3 nm"), 1, accepted)

    def test_cross_page_copy_repair_keeps_expression_with_its_sentence_only(self):
        expression = "h = f(g(x, y), z + 1)"

        def translate_item(row, attempt):
            source = row["input"]
            if row["layout_label"] == "passage_context":
                return "背景信息。"
            output = source.replace("We evaluate", "我们计算").replace("under pressure.", "在压力下。")
            return re.sub(r'<f id="[1-9]\d*">[^<>]+</f>', "", output, count=1) if attempt == 1 else output

        translator, cache = PassageTranslator(translate_item), BodyCache()
        sheets = [(f"Some background. We evaluate {expression}",), ("under pressure. Another sentence.",)]
        result, text = self.run_pdf(translator, sheets, body_cache=cache)
        first, retry = translator.requests
        self.assertEqual([row["layout_label"] for row in retry], ["cross_page_sentence"])
        self.assertEqual(first[1]["input"].count(expression), 1)
        self.assertNotIn("math_context", first[0])
        self.assertNotIn("math_context", first[-1])
        self.assertEqual(first[1]["input"], retry[0]["input"])
        self.assertNotIn("math_context", retry[0])
        self.assertEqual(result.quality["unresolved"], 0)
        self.assertIn("h=f(g(x,y),z+1)", "".join(text.split()))
        self.assertEqual(cache.writes, ["batch"])
        self.assertEqual(self.run_pdf(translator, sheets, body_cache=cache)[1], text)
        self.assertEqual(len(translator.requests), 2)

    def test_missing_measurement_after_one_repair_preserves_source(self):
        class WrongValue(BodyTranslator):
            def translate(self, text, **kwargs):
                output = super().translate(text, **kwargs)
                if "Fidelity" in text:
                    self.fidelity_input = text
                    if self.plain:
                        return "保真度为 89.63%。"
                    return text.replace("Fidelity is", "保真度为").replace("99.63%", "89.63%")
                return output

        for plain in (False, True):
            with self.subTest(plain=plain):
                translator = WrongValue(2, plain=plain)
                cache = BodyCache()
                result, text = self.run_pdf(
                    translator, [("Fidelity is 99.63%.", "Oceans are blue.")], body_cache=cache,
                )
                self.assertEqual(result.quality, {"outcome": "partial", "translated": 1, "unresolved": 1, "pages": [1]})
                if plain:
                    self.assertRegex(translator.fidelity_input, r"\{v\d+\}")
                    self.assertNotIn("99.63%", translator.fidelity_input)
                else:
                    self.assertRegex(translator.fidelity_input, r'<f id="[1-9]\d*">99\.63%</f>')
                self.assertIn("Fidelityis99.63%.", "".join(text.split()))
                self.assertNotIn("89.63%", text)
                self.assertIn("海洋是蓝色的。", text)
                self.assertEqual(cache.writes, ["plain"] if plain else [])
                self.assertEqual([kind for kind, _ in translator.requests], ["plain", "plain"] if plain else ["batch", "llm-single"])

    def test_protected_echo_respects_opt_out_and_split_source_page_numbers(self):
        class Echo(BodyTranslator):
            def llm_translate(self, prompt, **kwargs):
                if "## Here is the input:" in prompt:
                    return super().llm_translate(prompt, **kwargs)
                self.requests.append(("llm-single", kwargs.get("ignore_cache")))
                source = prompt.rsplit("Now translate the following text:", 1)[1].strip()
                return source.replace("Fidelity is", "保真度为")

        for disabled in (True, False):
            with self.subTest(disabled=disabled):
                translator = Echo(2)
                split = TranslationConfig.create_max_pages_per_part_split_strategy(1)
                with self.assertLogs("babeldoc.translation", level="INFO") as logs:
                    result, text = self.run_pdf(
                        translator, [("Apples are red.",), ("Fidelity is 99.63%.",)],
                        split_strategy=split, disable_same_text_fallback=disabled,
                    )
                self.assertEqual(result.quality["pages"], [2] if disabled else [])
                self.assertEqual([kind for kind, _ in translator.requests].count("llm-single"), int(not disabled))
                self.assertIn("Fidelity" if disabled else "保真度", text)
                report = "\n".join(logs.output)
                self.assertIn("page=2 paragraph=1", report)
                self.assertIn("reason=unchanged", report)

    def test_multiple_rejected_slots_share_one_repaired_cache_entry(self):
        translator = BodyTranslator(2, bad_batch='[{"id":1,"output":""},{"id":0,"output":" "}]')
        cache = BodyCache()
        first, text = self.run_pdf(translator, body_cache=cache)
        self.assertEqual(first.quality["outcome"], "complete")
        self.assertEqual([k for k, _ in translator.requests], ["batch", "llm-single", "llm-single"])
        self.assertEqual(cache.writes.count("batch"), 1)
        self.assertEqual(self.run_pdf(translator, body_cache=cache)[1], text)
        self.assertEqual(len(translator.requests), 3)

    def test_punctuation_only_changes_are_not_translations(self):
        class Punctuation(BodyTranslator):
            def translate(self, text, **kwargs):
                return super().translate(text, **kwargs).replace("Oceans are blue.", "Oceans  are blue。")

        for plain in (True, False):
            with self.subTest(plain=plain):
                cache = BodyCache()
                result, text = self.run_pdf(Punctuation(1, plain), body_cache=cache)
                self.assertEqual(result.quality, {"outcome": "partial", "translated": 1, "unresolved": 1, "pages": [1]})
                self.assertIn("Oceans are blue.", text)
                self.assertIn("苹果是红色的。", text)
                self.assertNotIn("blue。", str(list(cache.values.values())))

    def test_plain_prose_uses_the_same_retry_switch_as_protected_text(self):
        for disabled in (False, True):
            with self.subTest(disabled=disabled):
                translator = BodyTranslator(2, bad_batch=json.dumps([
                    {"id": 0, "output": "Apples are red。"}, {"id": 1, "output": "海水呈蓝色。"},
                ]))
                cache = BodyCache()
                result, text = self.run_pdf(translator, body_cache=cache, disable_same_text_fallback=disabled)
                self.assertEqual(result.quality["pages"], [1] if disabled else [])
                self.assertEqual([kind for kind, _ in translator.requests], ["batch"] if disabled else ["batch", "llm-single"])
                self.assertIn("Apples are red." if disabled else "苹果是红色的。", text)
                self.assertIn("海水呈蓝色。", text)
                self.assertNotIn("Apples are red。", "".join(cache.values.values()))
                if not disabled:
                    self.assertEqual(self.run_pdf(translator, body_cache=cache)[1], text)
                    self.assertEqual(len(translator.requests), 2)

    def test_single_acronym_is_not_resubmitted_as_untranslated_prose(self):
        for label in ("LIDAR", "LIDAR 99.63%"):
            with self.subTest(label=label):
                translator = BodyTranslator(1)
                _, text = self.run_pdf(translator, [("Apples are red.", label)], disable_same_text_fallback=False)
                self.assertIn(label.replace(" ", ""), "".join(text.split()))
                self.assertEqual([kind for kind, _ in translator.requests], ["batch"])

    def test_failed_echo_repair_replays_source_without_cache_writes(self):
        for plain, disabled, calls in [(False, True, 1), (False, False, 3), (True, False, 2)]:
            with self.subTest(plain=plain, disabled=disabled):
                cache = BodyCache()
                translator = BodyTranslator(0, plain)
                result, text = self.run_pdf(translator, body_cache=cache, disable_same_text_fallback=disabled)
                self.assertLess(text.index("Apples are red."), text.index("Oceans are blue."))
                self.assertEqual(result.quality["outcome"], "untranslated")
                self.assertEqual(len(translator.requests), calls)
                self.assertEqual(cache.writes, [])

    def test_plain_hits_and_user_protection(self):
        cache = BodyCache()
        translator = BodyTranslator(1, plain=True)
        for _ in range(2):
            result, _ = self.run_pdf(translator, body_cache=cache)
            self.assertEqual(result.quality["outcome"], "partial")
        self.assertEqual(cache.writes, ["plain"])
        self.assertEqual(translator.requests, [("plain", True)] * 3)
        for plain in (False, True):
            result, _ = self.run_pdf(BodyTranslator(1, plain), glossaries=[
                Glossary("manual", [GlossaryEntry("Oceans are blue.", "Oceans are blue.")])
            ])
            self.assertEqual(result.quality, {"outcome": "complete", "translated": 1, "unresolved": 0, "pages": []})


class BylineLayout:
    def handle_document(self, pages, pdf, config, save_debug_image):
        for page in pages:
            yield page, YoloResult({0: "title", 1: "plain text"}, boxes=[
                YoloBox(xyxy=np.array(area), conf=np.float64(1), cls=kind)
                for kind, area in [(0, [15., 20., 420., 48.]), (1, [15., 65., 420., 96.])]
            ])


class TranslationLayoutTest(unittest.TestCase):
    def test_single_byline_body_scope_matches_ordinary_and_llm(self):
        class Recorder(BodyTranslator):
            def __init__(self, plain):
                super().__init__(0, plain=plain)
                self.body = []
                self.authors = []

            def llm_translate(self, prompt, rate_limit_params=None, **kwargs):
                if "author-names/v1" in prompt:
                    items = json.loads(prompt.rsplit("## Here is the input:", 1)[1])
                    self.authors.extend(item["input"] for item in items)
                    return json.dumps([{"id": item["id"], "output": "诺拉·贝尔"} for item in items])
                return super().llm_translate(prompt, rate_limit_params, **kwargs)

            def translate(self, text, **kwargs):
                self.body.append(text)
                return "沿海生态系统" if "Coastal" in text else "普通正文"

        # No affiliation, explicit author label or rich placeholder: only size signals a byline.
        for size, part, original_page, is_byline in [
            (8, 0, 1, True), (8.5, 0, 1, False), (8, 1, 1, False), (8, 0, 2, False),
        ]:
            with self.subTest(size=size, part=part, original_page=original_page), tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
                source = Path(directory) / "single.pdf"
                with pymupdf.open() as pdf:
                    if original_page == 2:
                        pdf.new_page(width=440, height=180).insert_text(
                            (25, 40), "Skip this first page", fontsize=13,
                        )
                    page = pdf.new_page(width=440, height=180)
                    page.insert_text((25, 40), "Coastal ecosystems and rainfall", fontsize=13)
                    page.insert_text((25, 85), "Nora Bell", fontsize=10)
                    page.insert_text((page.search_for("Bell")[0].x1 + 3, 83), "a", fontsize=size)
                    pdf.save(source)
                body_scope = {}
                for mode in ("ordinary", "llm"):
                    translator = Recorder(plain=mode == "ordinary")
                    config = TranslationConfig(
                        translator, source, "en", "zh-CN", BylineLayout(), no_dual=True,
                        pages=str(original_page), only_include_translated_page=True,
                        translate_author_names=True,
                        output_dir=directory, working_dir=Path(directory) / mode, pool_max_workers=1,
                        auto_extract_glossary=False, use_rich_pbar=False, skip_scanned_detection=True,
                        disable_rich_text_translate=True, disable_same_text_fallback=True,
                    )
                    config._capture_part_index = part
                    result = translate(config)
                    with pymupdf.open(result.mono_pdf_path) as pdf:
                        self.assertEqual(len(pdf), 1)
                        if not is_byline:
                            self.assertIn("普通正文", pdf[0].get_text())
                            self.assertNotIn("Nora Bell", pdf[0].get_text())
                    self.assertTrue(any("Coastal" in text for text in translator.body))
                    body_scope[mode] = any("Nora Bell" in text for text in translator.body)
                    self.assertEqual(translator.authors, ["Nora Bell"] if is_byline and mode == "llm" else [])
                self.assertEqual(body_scope, {"ordinary": not is_byline, "llm": not is_byline})

    def test_two_author_links_target_distinct_lines_in_one_affiliation_block(self):
        class Layout:
            def handle_document(self, pages, pdf, config, save_debug_image):
                for page in pages:
                    yield page, YoloResult({0: 'title', 1: 'plain text'}, boxes=[
                        YoloBox(xyxy=np.array(area), conf=np.float64(1), cls=kind)
                        for kind, area in [(0, [15., 15., 370., 46.]), (1, [15., 55., 370., 80.]),
                                           (1, [15., 90., 370., 140.])]
                    ])

        class Translator(LocalTranslator):
            def translate(self, text, **kwargs):
                return text.replace('Nora Bell', '诺拉').replace('Alex Finch', '芬奇')

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            source = Path(directory) / 'linked.pdf'
            with pymupdf.open() as pdf:
                page = pdf.new_page(width=390, height=190)
                page.insert_text((25, 37), 'Patterns of rainfall in mountain valleys', fontsize=13)
                page.insert_text((25, 72), 'Nora Bell 1, Alex Finch 2', fontsize=11)
                for marker, label, y in [('1', 'North University', 107), ('2', 'South University', 123)]:
                    page.insert_text((25, y), f'{marker} {label}', fontsize=9)
                    target = page.search_for(label)[0]
                    page.insert_link({'kind': pymupdf.LINK_GOTO, 'from': page.search_for(marker)[0],
                                      'page': 0, 'to': pymupdf.Point(25, target.y0)})
                pdf.save(source)
            result = translate(TranslationConfig(
                Translator(), source, 'en', 'zh-CN', Layout(), output_dir=directory,
                translate_author_names=True,
                working_dir=Path(directory) / 'work', pool_max_workers=1, no_dual=False,
                auto_extract_glossary=False, use_rich_pbar=False, skip_scanned_detection=True,
                disable_same_text_fallback=True,
            ))
            for path in [result.mono_pdf_path, result.dual_pdf_path]:
                with pymupdf.open(path) as pdf:
                    page = pdf[0]
                    self.assertIn('诺拉', page.get_text())
                    left = page.search_for('诺拉')[0].x0 - 2
                    links = sorted((link for link in page.get_links() if link['from'].x0 >= left),
                                   key=lambda link: link['from'].x0)
                    self.assertEqual(len(links), 2)
                    for link, label in zip(links, ['North University', 'South University'], strict=False):
                        self.assertAlmostEqual(link['to'].y, page.search_for(label)[-1].y0, delta=4)

    def test_merged_byline_affiliation_and_email_and_nonblocking_fallback(self):
        class MergedLayout:
            def handle_document(self, pages, pdf, config, save_debug_image):
                for page in pages:
                    yield page, YoloResult({0: "title", 1: "plain text"}, boxes=[
                        YoloBox(xyxy=np.array(area), conf=np.float64(1), cls=kind)
                        for kind, area in [(0, [15., 20., 420., 48.]), (1, [15., 55., 420., 135.])]
                    ])

        class Gateway(LocalTranslator):
            def __init__(self, reply):
                self.reply = reply
                self.requests = []

            def llm_translate(self, prompt, rate_limit_params=None, **kwargs):
                if 'author-names/v1' in prompt:
                    self.requests.append(json.loads(prompt.rsplit('## Here is the input:', 1)[1]))
                    if self.reply is None:
                        raise TimeoutError()
                    return json.dumps([{'id': i, 'output': self.reply} for i in range(2)])
                return super().llm_translate(prompt, rate_limit_params, **kwargs)

            def translate(self, text, **kwargs):
                return text.replace('North Coast University', '北岸大学')

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            source = Path(directory) / 'merged.pdf'
            with pymupdf.open() as pdf:
                page = pdf.new_page(width=440, height=180)
                page.insert_text((25, 40), 'Coastal ecosystems and rainfall', fontsize=13)
                page.insert_text((25, 76), 'R. Lake*, and A. J. Reed', fontsize=11)
                page.insert_text((25, 92), 'North Coast University', fontsize=9)
                page.insert_text((25, 106), 'contact@example.test', fontsize=8)
                pdf.save(source)
            for reply, calls in [('莱克', 1), (None, 2), ('安' * 32, 1)]:
                with self.subTest(reply=reply):
                    translator = Gateway(reply)
                    result = translate(TranslationConfig(
                        translator, source, 'en', 'zh-CN', MergedLayout(),
                        translate_author_names=True,
                        output_dir=directory, working_dir=Path(directory) / 'work', pool_max_workers=1,
                        auto_extract_glossary=False, no_dual=False, use_rich_pbar=False,
                        skip_scanned_detection=True, disable_same_text_fallback=True,
                    ))
                    self.assertEqual(len(translator.requests), calls)
                    # The untranslated title always counts. A failed byline adds one paragraph.
                    self.assertEqual(result.quality, {"outcome": "partial", "translated": 1,
                                                      "unresolved": 1 if reply == '莱克' else 2, "pages": [1]})
                    for batch in translator.requests:
                        self.assertEqual([item['input'] for item in batch], ['R. Lake', 'A. J. Reed'])
                    for path in [result.mono_pdf_path, result.dual_pdf_path]:
                        with pymupdf.open(path) as pdf:
                            text = ''.join(p.get_text() for p in pdf)
                            self.assertIn('北岸大学', text)
                            self.assertIn('contact@example.test', text)
                            self.assertIn('莱克' if reply == '莱克' else 'R. Lake', text)
                            self.assertNotIn('安安', text)

    def test_mixed_byline_repairs_only_untranslated_names_and_respects_user_glossary(self):
        class BylineTranslator(LocalTranslator):
            def __init__(self, repair):
                self.repair = repair
                self.requests = []

            def llm_translate(self, prompt, rate_limit_params=None, **kwargs):
                if "### Extraction Rules" in prompt:
                    return json.dumps([{"src": "Lena Vale", "tgt": "Lena Vale"}])
                if "## Here is the input:" in prompt:
                    items = json.loads(prompt.rsplit("## Here is the input:", 1)[1])
                    if "author-names/v1" in prompt:
                        self.requests.append((prompt, items))
                        return json.dumps({"names": [
                            {"id": item["id"], "output": self.repair if len(self.requests) > 1
                             else self.translate(item["input"])} for item in reversed(items)
                        ]})
                return super().llm_translate(prompt, rate_limit_params, **kwargs)

            def translate(self, text, **kwargs):
                return (text.replace("A comparative study of coastal ecosystems", "沿海生态系统的比较研究")
                        .replace("Nora Bell", "诺拉·贝尔").replace("Paul Finch", "保罗·芬奇").replace(", ", "、"))

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            source = Path(directory) / "byline.pdf"
            with pymupdf.open() as pdf:
                page = pdf.new_page(width=440, height=180)
                page.insert_text((25, 40), "A comparative study of coastal ecosystems", fontsize=12)
                page.insert_text((25, 85), "Nora Bell a, Lena Vale [12], Paul Finch a,*", fontsize=10)
                marker = page.search_for("12")[0]
                page.insert_link({"kind": pymupdf.LINK_URI, "from": marker, "uri": "https://example.test/lab"})
                pdf.save(source)
            for user_target, reply, expected, calls in [
                (None, "莉娜·韦尔", "莉娜·韦尔", 1),
                (None, "<b>莉娜·韦尔</b>", "Lena Vale", 1),
                ("莉娜·韦尔", "", "莉娜·韦尔", 0),
                ("Lena Vale", "", "Lena Vale", 0),
            ]:
                with self.subTest(user_target=user_target, reply=reply):
                    translator = BylineTranslator(reply)
                    glossary = [Glossary("custom", [GlossaryEntry("Lena Vale", user_target)])] if user_target else []
                    result = translate(TranslationConfig(
                        translator, source, "en", "zh-CN", BylineLayout(), no_dual=True,
                        output_dir=directory, working_dir=Path(directory) / "work", pool_max_workers=1,
                        glossaries=glossary, auto_extract_glossary=True, save_auto_extracted_glossary=False,
                        translate_author_names=True,
                        use_rich_pbar=False, skip_scanned_detection=True,
                    ))
                    with pymupdf.open(result.mono_pdf_path) as pdf:
                        page = pdf[0]
                        text = page.get_text()
                        failed = user_target is None and expected == "Lena Vale"
                        self.assertEqual(result.quality, {"outcome": "partial" if failed else "complete",
                                                          "translated": 1, "unresolved": int(failed),
                                                          "pages": [1] if failed else []})
                        self.assertIn(expected, text)
                        self.assertLess(text.index("诺拉·贝尔"), text.index(expected))
                        self.assertLess(text.index(expected), text.index("保罗·芬奇"))
                        self.assertEqual(len(translator.requests), 1 + calls)
                        requested = [[item["input"] for item in batch] for _, batch in translator.requests]
                        self.assertEqual(requested[0], ["Nora Bell", "Paul Finch"] if user_target else
                                         ["Nora Bell", "Lena Vale", "Paul Finch"])
                        if calls:
                            self.assertEqual(requested[1], ["Lena Vale"])
                        for prompt, _ in translator.requests:
                            self.assertNotIn("| Lena Vale | Lena Vale |", prompt)
                        self.assertTrue(any(link.get("uri") == "https://example.test/lab" and
                                            any(link["from"].intersects(box) for box in page.search_for("12"))
                                            for link in page.get_links()))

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
                    self.assertEqual(result.quality, {"outcome": "complete", "translated": 4 if enabled else 2,
                                                          "unresolved": 0, "pages": []})
                    with pymupdf.open(result.mono_pdf_path) as pdf:
                        text = pdf[0].get_text()
                        self.assertIn("清晰的正文段落", text)
                        self.assertIn("财务结果", text)
                        self.assertIn("年度利润" if enabled else "Annual profit", text)
                        self.assertIn("年度营收" if enabled else "Annual revenue", text)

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
                translate_references=True,
                no_dual=True, auto_extract_glossary=False, skip_scanned_detection=True,
                use_rich_pbar=False, pool_max_workers=1, disable_same_text_fallback=True,
            ))
            with pymupdf.open(result.mono_pdf_path) as pdf:
                page = pdf[0]
                title = page.search_for("高重复频率激光器")
                self.assertTrue(title, page.get_text())
                self.assertTrue(any(link.get("uri") == uri and link["from"].intersects(title[0])
                                    for link in page.get_links()))

    def test_missing_glyph_reflows_reference_lines_with_word_spaces_and_links(self):
        class ReferenceLayout:
            def handle_document(self, pages, pdf, config, save_debug_image):
                for page in pages:
                    yield page, YoloResult({0: "reference_entry:1:0"}, boxes=[
                        YoloBox(xyxy=np.array([15., 20., 405., 85.]), conf=np.float64(1), cls=0)
                    ])

        replies = []

        class MissingGlyphReply(LocalTranslator):
            def translate(self, text, **kwargs):
                reply = text.replace("Optical fibers", "光\U00031350纤")
                replies.append(reply)
                return reply

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            source = Path(directory) / "references.pdf"
            uri = "https://example.test/paper"
            titles = ("Optical fibers", "image processing", "neural networks")
            with pymupdf.open() as pdf:
                page = pdf.new_page(width=430, height=180)
                for y, line in [(39, "[1] A. Chen, Optical fibers"), (52, "image processing"),
                                (65, "neural networks, Journal 9 (2022).")]:
                    page.insert_text((20, y), line, fontsize=10)
                for title in titles:
                    page.insert_link({"kind": pymupdf.LINK_URI, "from": page.search_for(title)[0], "uri": uri})
                pdf.save(source)
            result = translate(TranslationConfig(
                MissingGlyphReply(), source, "en", "zh-CN", ReferenceLayout(),
                translate_references=True,
                output_dir=directory, working_dir=Path(directory) / "work", no_dual=True,
                auto_extract_glossary=False, skip_scanned_detection=True, use_rich_pbar=False,
                pool_max_workers=1, disable_same_text_fallback=True, skip_clean=True,
            ))
            self.assertTrue(any("光\U00031350纤" in reply for reply in replies), replies)
            self.assertEqual(result.quality, {"outcome": "untranslated", "translated": 0, "unresolved": 1, "pages": [1]})
            with pymupdf.open(result.mono_pdf_path) as pdf:
                page = pdf[0]
                self.assertIn(" ".join(titles), " ".join(page.get_text().split()))
                links = page.get_links()
                boxes = [page.search_for(title)[0] for title in titles]
                for left, right in zip(boxes, boxes[1:], strict=False):
                    self.assertGreater(right.x0 - left.x1, 1)
                for box in boxes:
                    self.assertEqual({link["uri"] for link in links if (box.tl + box.br) / 2 in link["from"]}, {uri})

    def test_translated_reference_keeps_each_linked_title_line_and_its_target(self):
        self.check_linked_reference(quoted=True)

    def test_ambiguous_reference_preserves_all_links_without_submitting_text(self):
        self.check_linked_reference(quoted=False)

    def check_linked_reference(self, *, quoted):
        class BibliographyLayout:
            def handle_document(self, pages, pdf, config, save_debug_image):
                for page in pages:
                    yield page, YoloResult({0: "reference_entry:1:0"}, boxes=[
                        YoloBox(xyxy=np.array([15., 20., 310., 85.]), conf=np.float64(1), cls=0)
                    ])

        class TitleTranslator(LocalTranslator):
            def __init__(self):
                self.inputs = []

            def translate(self, text, rate_limit_params=None, **kwargs):
                self.inputs.append(text)
                for source, target in [("Optical fibers", "光纤"), ("image processing", "图像处理"),
                                       ("neural networks", "神经网络"), ("Dataset", "数据集")]:
                    text = text.replace(source, target)
                return text

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            source = Path(directory) / "references.pdf"
            article, data = "https://example.test/paper", "https://example.test/data"
            quote = '"' if quoted else ""
            with pymupdf.open() as pdf:
                page = pdf.new_page(width=340, height=180)
                for y, line in [(39, f"[1] A. Chen, {quote}Optical fibers"), (52, "image processing"),
                                (65, f"neural networks, Dataset{quote}, Journal 9 (2022).")]:
                    page.insert_text((20, y), line, fontsize=10)
                for term, uri in [("Optical fibers", article), ("image processing", article),
                                  ("neural networks", article), ("Dataset", data)]:
                    page.insert_link({"kind": pymupdf.LINK_URI, "from": page.search_for(term)[0], "uri": uri})
                pdf.save(source)
            translator = TitleTranslator()
            result = translate(TranslationConfig(
                translator, source, "en", "zh-CN", BibliographyLayout(),
                output_dir=directory, working_dir=Path(directory) / "work", no_dual=True,
                translate_references=True,
                auto_extract_glossary=False, skip_scanned_detection=True, use_rich_pbar=False,
                pool_max_workers=1, disable_same_text_fallback=True,
            ))
            self.assertEqual(result.quality, {"outcome": "complete" if quoted else "no_content",
                                              "translated": int(quoted), "unresolved": 0, "pages": []})
            self.assertEqual(len(translator.inputs), int(quoted))
            for metadata in ("Chen", "Journal", "2022"):
                self.assertNotIn(metadata, "".join(translator.inputs))
            with pymupdf.open(result.mono_pdf_path) as pdf:
                page = pdf[0]
                links = page.get_links()
                for original, translated, uri in [("Optical fibers", "光纤", article), ("image processing", "图像处理", article),
                                                  ("neural networks", "神经网络", article), ("Dataset", "数据集", data),
                                                  ("Journal", "Journal", None), ("Chen", "Chen", None)]:
                    term = translated if quoted else original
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
                for actual, expected in zip(author["bbox"], original["bbox"], strict=False):
                    self.assertAlmostEqual(actual, expected, places=2)
                self.assertIn("清晰的正文段落", output[0].get_text())
                with pymupdf.open(source) as original_pdf:
                    area = pymupdf.Rect(20, 115, 165, 150)
                    self.assertEqual(original_pdf[0].get_pixmap(clip=area).samples,
                                     output[0].get_pixmap(clip=area).samples)

    def test_missing_link_after_one_repair_replays_source_and_link(self):
        class MissingLink(LocalTranslator):
            def __init__(self):
                self.prompts = []

            def llm_translate(self, prompt, rate_limit_params=None, **kwargs):
                self.prompts.append(prompt)
                return super().llm_translate(prompt, rate_limit_params, **kwargs)

            def translate(self, text, **kwargs):
                response = super().translate(text, **kwargs)
                return re.sub(r'<f id="[1-9]\d*">\[12\]</f>', "", response)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            source = Path(directory) / "markers.pdf"
            with pymupdf.open() as pdf:
                page = pdf.new_page(width=340, height=180)
                page.insert_text((25, 90), "A clear body paragraph. [12]", fontsize=10)
                page.insert_link({"kind": pymupdf.LINK_URI, "from": page.search_for("12")[0],
                                  "uri": "https://example.test/reference"})
                pdf.save(source)
            translator = MissingLink()
            cache = BodyCache()
            result = translate(TranslationConfig(
                translator, source, "en", "zh-CN", FixedLayout(), body_cache=cache,
                output_dir=directory, working_dir=Path(directory) / "work",
                no_dual=True, auto_extract_glossary=False, save_auto_extracted_glossary=False,
                skip_scanned_detection=True, use_rich_pbar=False,
                pool_max_workers=1, term_pool_max_workers=1,
                watermark_output_mode=WatermarkOutputMode.NoWatermark,
            ))
            self.assertEqual(len(translator.prompts), 2)
            self.assertIn("Now translate the following text:", translator.prompts[1])
            item, = json.loads(translator.prompts[0].rsplit("## Here is the input:", 1)[1])
            self.assertRegex(item["input"], r'<f id="[1-9]\d*">\[12\]</f>')
            self.assertEqual(translator.prompts[1].rsplit("Now translate the following text:", 1)[1].strip(), item["input"])
            self.assertEqual(cache.writes, [])
            self.assertEqual(result.quality, {"outcome": "untranslated", "translated": 0, "unresolved": 1, "pages": [1]})
            with pymupdf.open(result.mono_pdf_path) as pdf:
                self.assertIn("Aclearbodyparagraph.[12]", "".join(pdf[0].get_text().split()))
                self.assertNotIn("清晰的正文段落", pdf[0].get_text())
                links = pdf[0].get_links()
                self.assertTrue(links)
                number = pdf[0].search_for("12")[0]
                for link in links:
                    self.assertEqual(link["uri"], "https://example.test/reference")
                    self.assertTrue(link["from"].intersects(number))
