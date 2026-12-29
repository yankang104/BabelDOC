import asyncio
import json
import re
import tempfile
import threading
import time
import unittest
from collections import Counter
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


english_pair = ("Apples are red.", "Oceans are blue.")
french_pair = ("Les pommes sont rouges.", "Les océans sont bleus.")
body_routes = (
    ("en", english_pair, [[english_pair[0]], [english_pair[1]]]),
    ("fr", french_pair, [list(french_pair)]),
)


def batch_rows(prompt):
    return json.loads(prompt.rsplit("## Here is the input:", 1)[1])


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
        self.prompts = []
        self.attempts = Counter()
        self.lock = threading.Lock()

    def llm_translate(self, prompt, **kwargs):
        rows = batch_rows(prompt)
        with self.lock:
            self.requests.append(rows)
            self.prompts.append(prompt)
            self.attempts.update(row["input"] for row in rows)
            attempts = [self.attempts[row["input"]] for row in rows]
        return json.dumps([
            {"id": row["id"], "output": self.translate_item(row, attempt)}
            for row, attempt in zip(rows, attempts, strict=True)
        ])


class BodyTranslator(LocalTranslator):
    def __init__(self, count, plain=False, bad_batch=None):
        self.count = count
        self.plain = plain
        self.bad_batch = bad_batch
        self.requests = []
        self.batch_inputs = []
        self.single_inputs = []
        self.plain_inputs = []

    def do_llm_translate(self, text, rate_limit_params=None):
        if self.plain:
            raise NotImplementedError

    def llm_translate(self, prompt, rate_limit_params=None, **kwargs):
        batch = "## Here is the input:" in prompt
        self.requests.append(("batch" if batch else "llm-single", kwargs.get("ignore_cache")))
        if batch:
            rows = batch_rows(prompt)
            self.batch_inputs.append([row["input"] for row in rows])
            if self.bad_batch is not None:
                return self.bad_batch(rows) if callable(self.bad_batch) else self.bad_batch
        else:
            self.single_inputs.append(prompt.rsplit("Now translate the following text:", 1)[1].strip())
        return super().llm_translate(prompt, rate_limit_params)

    def translate(self, text, **kwargs):
        if self.plain:
            self.requests.append(("plain", kwargs.get("ignore_cache")))
            self.plain_inputs.append(text)
        # The bibliography parser keeps terminal punctuation outside the title.
        stop = "" if "<ref-part-" in text else "."
        if self.count >= 1:
            text = text.replace("Apples are red" + stop, "苹果是红色的。").replace(french_pair[0], "苹果是红色的。")
        if self.count >= 2:
            text = text.replace("Oceans are blue" + stop, "海洋是蓝色的。").replace(french_pair[1], "海洋是蓝色的。")
        return text


class RejectingTranslator(BodyTranslator):
    def __init__(self, *, reject_batch=True, reject_single=None, code=None, param=None, reject_inputs=("Apples are red.",)):
        super().__init__(2)
        self.reject_batch = reject_batch
        self.reject_inputs = reject_inputs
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
            if self.reject_batch and (passage or any(text in self.reject_inputs for text in inputs)):
                raise self.rejection
        else:
            source = prompt.rsplit("Now translate the following text:", 1)[1].strip()
            self.singles.append(source)
            if source == self.reject_single:
                raise self.rejection
        return super().llm_translate(prompt, **kwargs)


class BodyQualityTest(unittest.TestCase):
    def run_pdf(self, translator, sheets=(english_pair,), *, layout=None, lang_in="en",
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
                translator, source, lang_in, "zh-CN", layout or FixedLayout(), no_dual=True,
                output_dir=directory, working_dir=Path(directory) / "work", pool_max_workers=pool_max_workers,
                auto_extract_glossary=auto_extract_glossary, use_rich_pbar=False, skip_scanned_detection=True,
                skip_clean=True, **options,
            ))
            if result.mono_pdf_path is None:
                return result, None
            with pymupdf.open(result.mono_pdf_path) as pdf:
                text = page_separator.join(page.get_text() for page in pdf)
            return result, text

    def assert_cached_sentences(self, cache, expected):
        sources = []
        for (kind, prompt), reply in cache.values.items():
            if kind != "batch":
                continue
            row, = batch_rows(prompt)
            self.assertEqual(row["id"], 0)
            sources.append(row["input"])
            self.assertEqual(json.loads(reply), [{"id": 0, "output": expected[row["input"]]}])
        self.assertCountEqual(sources, list(expected))

    def assert_passage_retry(self, translator, retry_label):
        self.assertEqual(len(translator.requests), 3)
        rows = []
        for request in translator.requests:
            row, = request
            self.assertEqual(row["id"], 0)
            rows.append(row)
        by_role = {row["layout_label"]: row for row in rows}
        context, sentence = by_role["passage_context"], by_role["cross_page_sentence"]
        self.assertCountEqual(rows, [context, sentence, by_role[retry_label]])
        return context, sentence

    def test_body_integrity_prevents_two_valid_ids_from_exchanging_pages(self):
        first = "The Amber team repeats this measurement every evening."
        second = "The Birch station records the morning temperature."
        answers = {first: "琥珀团队每天傍晚都会重复这项测量。", second: "白桦站记录清晨的气温。"}
        requests = []

        class ExchangedIds(LocalTranslator):
            def llm_translate(self, prompt, **kwargs):
                if "## Here is the input:" in prompt:
                    items = json.loads(prompt.rsplit("## Here is the input:", 1)[1])
                    requests.append([item["input"] for item in items])
                    return json.dumps([
                        {"id": slot["id"], "output": answers[other["input"]]}
                        for slot, other in zip(items, reversed(items), strict=True)
                    ], ensure_ascii=False)
                return super().llm_translate(prompt, **kwargs)

            def translate(self, text, **kwargs):
                requests.append([text])
                return answers[text]

        translator = ExchangedIds()
        cache = BodyCache()
        for _ in range(2):
            result, text = self.run_pdf(translator, [(first,), (second,)], body_cache=cache, page_separator="\f")
            self.assertEqual(["".join(page.split()) for page in text.split("\f")], [answers[first], answers[second]])
            self.assertEqual(result.quality, {"outcome": "complete", "translated": 2, "unresolved": 0, "pages": []})
            self.assertEqual(requests, [[first], [second]])

    def check_body_integrity_repair(self, source, damaged, corrected):
        neighbor = "The pressure remains stable."
        for plain in (False, True):
            for recover in (False, True):
                with self.subTest(plain=plain, recover=recover, source=source):
                    seen = []

                    class DroppedMeaning(BodyTranslator):
                        def translate(self, text, **kwargs):
                            seen.append(text)
                            if text == neighbor:
                                return "压力保持稳定。"
                            return corrected if recover and seen.count(source) == 2 else damaged

                    cache = BodyCache()
                    result, text = self.run_pdf(DroppedMeaning(0, plain), [(neighbor,), (source,)],
                                                body_cache=cache, page_separator="\f")
                    pages = ["".join(page.split()) for page in text.split("\f")]
                    self.assertEqual(pages, ["压力保持稳定。", corrected if recover else source.replace(" ", "")])
                    self.assertEqual(seen, [neighbor, source, source])
                    self.assertNotIn(damaged, "".join(cache.values.values()))
                    self.assertEqual(result.quality, {
                        "outcome": "complete" if recover else "partial", "translated": 2 if recover else 1,
                        "unresolved": 0 if recover else 1, "pages": [] if recover else [2],
                    })

    def test_body_integrity_retries_a_missing_negation_without_losing_the_neighbor(self):
        self.check_body_integrity_repair("The model could not detect any change.",
                                         "模型能够检测到变化。", "模型未能检测到任何变化。")

    def test_body_integrity_retries_a_missing_acronym_in_a_definition(self):
        self.check_body_integrity_repair("We use a convolutional neural network (CNN).",
                                         "我们采用卷积神经网络。", "我们采用卷积神经网络（CNN）。")

    def test_body_integrity_retries_an_omitted_member_of_a_list(self):
        self.check_body_integrity_repair("We compare CNN, RNN and MLP.",
                                         "我们比较CNN和MLP。", "我们比较CNN、RNN和MLP。")

    def test_body_integrity_retries_a_missing_list_item_without_abbreviations(self):
        self.check_body_integrity_repair("We measure width, length and height.",
                                         "我们测量宽度和高度。", "我们测量宽度、长度和高度。")

    def test_body_integrity_accepts_normal_paraphrases_and_reordered_lists_once(self):
        samples = [
            ("The model could not detect any change.", "模型未察觉任何变化。"),
            ("The sensor does not work in darkness.", "黑暗中传感器无法工作。"),
            ("We compare CNN, RNN and MLP.", "参与比较的有MLP、CNN和RNN。"),
            ("We measure width, length and height.", "我们测量长、宽和高。"),
            ("The results agree with earlier experiments.", "所得结果与先前的实验相符。"),
        ]
        for plain in (False, True):
            with self.subTest(plain=plain):
                seen = []

                class Paraphrase(BodyTranslator):
                    def translate(self, text, **kwargs):
                        seen.append(text)
                        return dict(samples)[text]

                result, text = self.run_pdf(Paraphrase(0, plain), [(s,) for s, _ in samples], page_separator="\f")
                self.assertEqual(["".join(page.split()) for page in text.split("\f")], [t for _, t in samples])
                self.assertEqual(seen, [s for s, _ in samples])
                self.assertEqual(result.quality, {"outcome": "complete", "translated": 5, "unresolved": 0, "pages": []})

    def test_body_integrity_keeps_the_cross_page_sentence_separate_from_its_neighbors(self):
        sources = ["The cell is dry.", "Light travels through a thin film.", "The sensor is ready."]
        targets = ["电池干燥。", "光穿过一层薄膜。", "传感器已就绪。"]
        answers = dict(zip(sources, targets, strict=True))
        translator = PassageTranslator(lambda row, attempt: answers[row["input"]])
        sheets = [("The cell is dry. Light travels through",), ("a thin film. The sensor is ready.",)]
        result, text = self.run_pdf(translator, sheets, page_separator="\f")
        first, second = ["".join(page.split()) for page in text.split("\f")]
        self.assertTrue(first.startswith(targets[0]))
        self.assertTrue(second.endswith(targets[2]))
        self.assertEqual(first + second, "".join(targets))
        self.assertEqual(result.quality, {"outcome": "complete", "translated": 2, "unresolved": 0, "pages": []})
        self.assertEqual([[row["input"] for row in call] for call in translator.requests], [[s] for s in sources])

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

    def test_reference_that_fits_using_column_space_is_fully_visible(self):
        translated = "这是一段用于检查页底裁切的较长译文。" * 3

        class Expanded(BodyTranslator):
            def translate(self, text, **kwargs):
                return text.replace("Apples are red", "苹果是红色的。").replace("Oceans are blue", translated)

        result = self.translate_cropped_pages(Expanded(2, plain=True), ReferenceEntries(), [(15, 15, 160, 95)])
        self.assertEqual(result.quality, {"outcome": "complete", "translated": 2, "unresolved": 0, "pages": []})
        with pymupdf.open(result.mono_pdf_path) as doc:
            page = doc[0]
            text = "".join(page.get_text().split())
            self.assertEqual(text, 'A.Li,"苹果是红色的。"A.Li,"' + translated + '"')
            self.assert_bottom_ink_visible(page)

    def test_reference_that_cannot_fit_the_crop_preserves_source_and_reports_unresolved(self):
        class Expanded(BodyTranslator):
            def translate(self, text, **kwargs):
                return text.replace("Apples are red", "苹果是红色的。").replace(
                    "Oceans are blue", "这是一段用于检查页底裁切的较长译文。" * 4,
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
            ("".join(f"第{index}次翻译。" for index in range(3500)), "untranslated"),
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

    def test_uncertain_title_needs_review_only_when_translating_references(self):
        ambiguous = '[1] A. Chen, Optical methods, Part II, Journal 9 (2024).'
        for plain in (False, True):
            for enabled in (False, True):
                with self.subTest(plain=plain, enabled=enabled):
                    translator = BodyTranslator(2, plain)
                    result, text = self.run_pdf(translator, [(ambiguous, 'https://doi.org/10.1063/5.0283179')],
                                                layout=ReferenceEntries(), translate_references=enabled)
                    self.assertEqual(translator.requests, [])
                    self.assertIn(ambiguous, text)
                    self.assertEqual(result.quality, {
                        'outcome': 'untranslated' if enabled else 'no_content', 'translated': 0,
                        'unresolved': int(enabled), 'pages': [1] if enabled else [],
                    })

    def test_biography_names_keep_source_glyphs_while_the_rest_is_translated(self):
        class BiographyTranslator(BodyTranslator):
            def __init__(self, plain):
                super().__init__(0, plain)
                self.submitted = []

            def translate(self, text, **kwargs):
                self.submitted.append(text)
                return text.replace('graduated with a degree in physics.', '获得物理学学位。').replace(
                    'photograph and biography not available.', '暂无照片及简介。')

        lines = ('Mira Hale graduated with a degree in physics.', 'Jon Chen, photograph and biography not available.')
        for plain in (True, False):
            with self.subTest(plain=plain):
                tr = BiographyTranslator(plain)
                result, output = self.run_pdf(tr, [lines], translate_author_names=False)
                self.assertEqual(len(tr.submitted), 2)
                for name, phrase in [('Mira Hale', 'graduated'), ('Jon Chen', 'photograph')]:
                    row = next(text for text in tr.submitted if phrase in text)
                    if plain:
                        self.assertNotIn(name, row)
                        self.assertRegex(row, r'\{v\d+\}')
                    else:
                        self.assertRegex(row, rf'<f id="\d+">{name}</f>')
                    self.assertIn(name, output)
                self.assertIn('获得物理学学位', output)
                self.assertIn('暂无照片及简介', output)
                self.assertEqual(result.quality, {'outcome': 'complete', 'translated': 2, 'unresolved': 0, 'pages': []})

    def test_two_sentence_title_and_separate_doi_keep_all_publication_fields_local(self):
        class SplitCitation:
            def handle_document(self, pages, pdf, config, save_debug_image):
                for page in pages:
                    yield page, YoloResult({0: f'reference_entry:1:{page.page_number}'}, boxes=[
                        YoloBox(xyxy=np.array([20., 20., 325., 55.]), conf=np.float64(1), cls=0)
                    ])

        class CitationTranslator(BodyTranslator):
            def __init__(self, plain):
                super().__init__(0, plain)
                self.submitted = []

            def translate(self, text, **kwargs):
                self.submitted.append(text)
                return text.replace('Light waves. A new model', '光波。新模型')

        citation = '[1] Reid, J.: Light waves. A new model. In: Optics 5 (2022).'
        link = 'https://doi.org/10.1234/light.22'
        for plain in (True, False):
            with self.subTest(plain=plain):
                tr = CitationTranslator(plain)
                result, output = self.run_pdf(tr, [(citation,), (link,)], layout=SplitCitation(),
                                              page_separator='\f', translate_references=True)
                self.assertEqual(tr.submitted, ['<ref-part-0><ref-0/>Light waves. A new model<ref-1/></ref-part-0>'])
                page, continuation = output.split('\f')
                for text in ('Reid,J.', '光波。新模型', 'In:Optics5(2022)'):
                    self.assertIn(text, ''.join(page.split()))
                self.assertEqual(''.join(continuation.split()), link)
                self.assertEqual(result.quality, {'outcome': 'complete', 'translated': 1, 'unresolved': 0, 'pages': []})

    def test_reordered_reference_objects_reach_the_pdf_and_cache_without_retry(self):
        class ReorderedTitle(BodyTranslator):
            def __init__(self, pattern, replacement):
                super().__init__(2)
                self.pattern = pattern
                self.replacement = replacement

            def translate(self, text, **kwargs):
                return re.sub(self.pattern, self.replacement, super().translate(text, **kwargs))

        block = r'(<f id="\d+">{}</f>)'
        for title, pattern, replacement, expected in [
            ("Recovering 3D fields from 2D views",
             rf'Recovering {block.format("3D")} fields from {block.format("2D")} views',
             r'从\2视图恢复\1场', '从2D视图恢复3D场'),
            ("Mapping 1D to 2D under 3D constraints",
             rf'Mapping {block.format("1D")} to {block.format("2D")} under {block.format("3D")} constraints',
             r'在\3约束下将\1映射到\2', '在3D约束下将1D映射到2D'),
        ]:
            with self.subTest(title=title):
                translator = ReorderedTitle(pattern, replacement)
                cache = BodyCache()
                sheets = [(ReferenceEntries.citation(title), ReferenceEntries.citation("Oceans are blue."))]
                options = {"layout": ReferenceEntries(), "translate_references": True, "body_cache": cache}
                result, text = self.run_pdf(translator, sheets, **options)
                self.assertRegex(translator.batch_inputs[0][0], pattern)
                self.assertEqual(result.quality, {"outcome": "complete", "translated": 2, "unresolved": 0, "pages": []})
                self.assertIn(expected, "".join(text.split()))
                self.assertIn("海洋是蓝色的。", text)
                self.assertEqual(text.count("A. Li"), 2)
                self.assertEqual(len(translator.batch_inputs), 1)
                self.assertEqual(translator.single_inputs, [])
                self.assertEqual(cache.writes, ["batch"])
                restored, cached_text = self.run_pdf(translator, sheets, **options)
                self.assertEqual(restored.quality, result.quality)
                self.assertEqual(cached_text, text)
                self.assertEqual(len(translator.requests), 1)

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
                    self.assertEqual(len(translator.requests), 2 if plain else 2 + (2 - count))
                    if plain:
                        self.assertCountEqual(translator.plain_inputs, english_pair)
                    else:
                        self.assertCountEqual(translator.batch_inputs, [[source] for source in english_pair])
                        self.assertCountEqual(translator.single_inputs, english_pair[count:])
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
                self.prompts = {}

            def llm_translate(self, prompt, **kwargs):
                rows = json.loads(prompt.rsplit("## Here is the input:", 1)[1])
                self.calls.append([row["input"] for row in rows])
                self.prompts.setdefault(rows[0]["input"], prompt)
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
                options = {"body_cache": cache, "page_separator": "\f"}
                result, text = self.run_pdf(translator, sheets, **options)
                sources = ["The cell is dry.", "Light travels through a thin film.", "The sensor is ready."]
                translations = dict(zip(sources, ["电池干燥。", "光穿过一层薄膜。", "传感器已就绪。"], strict=True))
                self.assertCountEqual(translator.calls, [[source] for source in sources] + [[sources[1]]] * int(broken))
                pages = ["".join(page.split()) for page in text.split("\f")]
                self.assertTrue(pages[0].startswith("电池干燥。"))
                self.assertTrue(pages[1].endswith("传感器已就绪。"))
                if broken:
                    self.assertEqual(result.quality, {"outcome": "partial", "translated": 0, "unresolved": 2, "pages": [1, 2]})
                    self.assertEqual(pages, ["电池干燥。Lighttravelsthrough", "athinfilm.传感器已就绪。"])
                    contexts = {source: translations[source] for source in (sources[0], sources[2])}
                    self.assertEqual(cache.writes, ["batch"] * 2)
                    self.assertEqual(set(cache.values), {("batch", translator.prompts[source]) for source in contexts})
                    self.assert_cached_sentences(cache, contexts)
                    fill = PassageTranslator(lambda row, _: translations[row["input"]])
                    result, text = self.run_pdf(fill, sheets, **options)
                    self.assertEqual(fill.prompts, [translator.prompts[sources[1]]])
                else:
                    self.assertEqual(len(translator.calls), 3)
                self.assertEqual("".join(text.split()), "电池干燥。光穿过一层薄膜。传感器已就绪。")
                self.assertEqual(result.quality, {"outcome": "complete", "translated": 2, "unresolved": 0, "pages": []})
                self.assertEqual(cache.writes, ["batch"] * 3)
                self.assertEqual(set(cache.values), {("batch", translator.prompts[source]) for source in sources})
                self.assert_cached_sentences(cache, translations)
                replay = PassageTranslator(lambda row, _: translations[row["input"]])
                cached, repeated = self.run_pdf(replay, sheets, **options)
                self.assertEqual((cached.quality, repeated), (result.quality, text))
                self.assertEqual(replay.prompts, [])
                self.assertEqual(cache.writes, ["batch"] * 3)

    def test_damaged_context_retries_only_its_own_item_and_preserves_other_sentences(self):
        class Context(LocalTranslator):
            def __init__(self, damaged):
                self.damaged = damaged
                self.calls = []
                self.prompts = {}

            def llm_translate(self, prompt, **kwargs):
                rows = json.loads(prompt.rsplit("## Here is the input:", 1)[1])
                self.calls.append([(row["id"], row["layout_label"], row["input"]) for row in rows])
                self.prompts.setdefault(rows[0]["input"], prompt)
                return json.dumps([{"id": row["id"], "output": "" if row["input"] == self.damaged else translations[row["input"]]}
                                   for row in rows])

        sheets = [("The cell is dry. Light travels through",), ("a thin film. The sensor is ready.",)]
        translations = {
            "The cell is dry.": "电池干燥。",
            "Light travels through a thin film.": "光穿过一层薄膜。",
            "The sensor is ready.": "传感器已就绪。",
        }
        first, sentence, last = translations
        initial = [[(0, "passage_context", first)], [(0, "cross_page_sentence", sentence)], [(0, "passage_context", last)]]
        for damaged, page in [(first, 1), (last, 2)]:
            with self.subTest(damaged=damaged):
                translator, cache = Context(damaged), BodyCache()
                options = {"body_cache": cache, "page_separator": "\f"}
                result, text = self.run_pdf(translator, sheets, **options)
                self.assertCountEqual(translator.calls, initial + [[(0, "passage_context", damaged)]])
                self.assertEqual(result.quality, {"outcome": "partial", "translated": 1, "unresolved": 1, "pages": [page]})
                pages = ["".join(part.split()) for part in text.split("\f")]
                prefix = "Thecellisdry." if damaged == first else translations[first]
                suffix = "Thesensorisready." if damaged == last else translations[last]
                self.assertTrue(pages[0].startswith(prefix))
                self.assertTrue(pages[1].endswith(suffix))
                self.assertGreater(len(pages[0]), len(prefix))
                self.assertGreater(len(pages[1]), len(suffix))
                self.assertEqual("".join(pages), prefix + translations[sentence] + suffix)
                accepted = {source: target for source, target in translations.items() if source != damaged}
                self.assertEqual(cache.writes, ["batch"] * 2)
                self.assertEqual(set(cache.values), {("batch", translator.prompts[source]) for source in accepted})
                self.assert_cached_sentences(cache, accepted)
                fill = PassageTranslator(lambda row, _: translations[row["input"]])
                completed, repaired = self.run_pdf(fill, sheets, **options)
                self.assertEqual(fill.prompts, [translator.prompts[damaged]])
                self.assertEqual(completed.quality, {"outcome": "complete", "translated": 2, "unresolved": 0, "pages": []})
                self.assertEqual("".join(repaired.split()), "".join(translations.values()))
                self.assertEqual(cache.writes, ["batch"] * 3)
                self.assertEqual(set(cache.values), {("batch", translator.prompts[source]) for source in translations})
                self.assert_cached_sentences(cache, translations)
                cached, repeated = self.run_pdf(fill, sheets, **options)
                self.assertEqual((cached.quality, repeated), (completed.quality, repaired))
                self.assertEqual(fill.prompts, [translator.prompts[damaged]])
                self.assertEqual(cache.writes, ["batch"] * 3)

    def test_oversized_passage_recovers_independent_items_and_caches_only_complete_batches(self):
        translations = {
            "La pile est sèche.": "电池干燥。",
            "La lumière traverse un film mince.": "光穿过一层薄膜。",
            "Le capteur est prêt.": "传感器已就绪。",
        }
        sheets = [("La pile est sèche. La lumière traverse",), ("un film mince. Le capteur est prêt.",)]
        rejection = RejectingTranslator(code="context_length_exceeded").rejection
        for reject_last in (False, True):
            with self.subTest(reject_last=reject_last):
                def translate_item(row, attempt, reject_last=reject_last):
                    if attempt == 1 or (reject_last and row["input"] == "Le capteur est prêt."):
                        raise rejection
                    return translations[row["input"]]

                translator, cache = PassageTranslator(translate_item), BodyCache()
                result, text = self.run_pdf(translator, sheets, lang_in="fr", body_cache=cache, page_separator="\f")
                initial, *singles = translator.requests
                self.assertEqual([row["input"] for row in initial], list(translations))
                self.assertEqual(singles, [[{**row, "id": 0}] for row in initial])
                pages = ["".join(page.split()) for page in text.split("\f")]
                self.assertTrue(pages[0].startswith("电池干燥。"))
                suffix = "Lecapteurestprêt." if reject_last else "传感器已就绪。"
                self.assertEqual("".join(pages), "电池干燥。光穿过一层薄膜。" + suffix)
                if reject_last:
                    self.assertEqual(result.quality, {"outcome": "partial", "translated": 1, "unresolved": 1, "pages": [2]})
                    self.assertEqual(cache.writes, [])
                else:
                    self.assertEqual(result.quality["translated"], 2)
                    self.assertEqual(cache.writes, ["batch"])
                    cached, repeated = self.run_pdf(translator, sheets, lang_in="fr", body_cache=cache, page_separator="\f")
                    self.assertEqual((cached.quality, repeated), (result.quality, text))
                    self.assertEqual(len(translator.requests), 4)

    def test_oversized_independent_context_is_not_resent_or_cached_with_its_passage(self):
        sources = ["The cell is dry.", "Light travels through a thin film.", "The sensor is ready."]
        targets = ["电池干燥。", "光穿过一层薄膜。", "传感器已就绪。"]
        translations = dict(zip(sources, targets, strict=True))
        sheets = [("The cell is dry. Light travels through",), ("a thin film. The sensor is ready.",)]
        rejection = RejectingTranslator(code="context_length_exceeded").rejection
        for reject_last in (False, True):
            with self.subTest(reject_last=reject_last):
                def translate_item(row, _attempt, reject_last=reject_last):
                    if reject_last and row["input"] == sources[2]:
                        raise rejection
                    return translations[row["input"]]

                translator, cache = PassageTranslator(translate_item), BodyCache()
                options = {"body_cache": cache, "page_separator": "\f"}
                result, text = self.run_pdf(translator, sheets, **options)
                self.assertCountEqual(translator.requests, [
                    [{"id": 0, "input": source, "layout_label": label}]
                    for source, label in zip(sources, ("passage_context", "cross_page_sentence", "passage_context"), strict=True)
                ])
                first, second = ["".join(page.split()) for page in text.split("\f")]
                suffix = "Thesensorisready." if reject_last else targets[2]
                self.assertTrue(first.startswith(targets[0]))
                self.assertTrue(second.endswith(suffix))
                self.assertEqual(first + second, targets[0] + targets[1] + suffix)
                originals = {batch_rows(prompt)[0]["input"]: prompt for prompt in translator.prompts}
                if reject_last:
                    self.assertEqual(result.quality, {"outcome": "partial", "translated": 1, "unresolved": 1, "pages": [2]})
                    self.assertEqual(cache.writes, ["batch"] * 2)
                    self.assertEqual(set(cache.values), {("batch", originals[source]) for source in sources[:2]})
                    self.assert_cached_sentences(cache, {source: translations[source] for source in sources[:2]})
                    translator.translate_item = lambda row, _: translations[row["input"]]
                    result, text = self.run_pdf(translator, sheets, **options)
                    self.assertEqual(translator.prompts[3:], [originals[sources[2]]])
                self.assertEqual(result.quality, {"outcome": "complete", "translated": 2, "unresolved": 0, "pages": []})
                self.assertEqual("".join(text.split()), "".join(targets))
                self.assertEqual(cache.writes, ["batch"] * 3)
                self.assertEqual(set(cache.values), {("batch", originals[source]) for source in sources})
                self.assert_cached_sentences(cache, translations)
                cached, repeated = self.run_pdf(translator, sheets, **options)
                self.assertEqual((cached.quality, repeated), (result.quality, text))
                self.assertEqual(len(translator.requests), 3 + int(reject_last))
                self.assertEqual(cache.writes, ["batch"] * 3)

    def test_context_that_drops_prose_but_keeps_its_formula_retries_only_that_item(self):
        def drop_prose(row, _attempt):
            if row["layout_label"] == "passage_context":
                return re.search(r'<f id="[1-9]\d*">500 nm</f>', row["input"])[0]
            return "光穿过一层薄膜。"

        sheets = [("We used 500 nm here. Light travels through",), ("a thin film.",)]
        translator, cache = PassageTranslator(drop_prose), BodyCache()
        options = {"body_cache": cache, "page_separator": "\f"}
        result, text = self.run_pdf(translator, sheets, **options)
        context, sentence = self.assert_passage_retry(translator, "passage_context")
        self.assertRegex(context["input"], r'We used <f id="[1-9]\d*">500 nm</f> here\.')
        self.assertEqual(sentence["input"], "Light travels through a thin film.")
        self.assertEqual(result.quality, {"outcome": "partial", "translated": 1, "unresolved": 1, "pages": [1]})
        pages = ["".join(page.split()) for page in text.split("\f")]
        self.assertEqual("".join(pages), "Weused500nmhere.光穿过一层薄膜。")
        self.assertIn("500nm", pages[0])
        head = next(prompt for prompt in translator.prompts if batch_rows(prompt) == [context])
        tail, = [prompt for prompt in translator.prompts if batch_rows(prompt) == [sentence]]
        self.assertEqual(cache.writes, ["batch"])
        self.assertEqual(set(cache.values), {("batch", tail)})
        self.assert_cached_sentences(cache, {sentence["input"]: "光穿过一层薄膜。"})
        tag = re.search(r'<f id="[1-9]\d*">500 nm</f>', context["input"])[0]
        replies = {context["input"]: f"这里使用了{tag}。", sentence["input"]: "光穿过一层薄膜。"}
        fill = PassageTranslator(lambda row, _: replies[row["input"]])
        completed, repaired = self.run_pdf(fill, sheets, **options)
        self.assertEqual(fill.prompts, [head])
        self.assertEqual(completed.quality, {"outcome": "complete", "translated": 2, "unresolved": 0, "pages": []})
        self.assertEqual("".join(repaired.split()), "这里使用了500nm。光穿过一层薄膜。")
        self.assertEqual(cache.writes, ["batch"] * 2)
        self.assertEqual(set(cache.values), {("batch", head), ("batch", tail)})
        self.assert_cached_sentences(cache, replies)
        cached, repeated = self.run_pdf(fill, sheets, **options)
        self.assertEqual((cached.quality, repeated), (completed.quality, repaired))
        self.assertEqual(fill.prompts, [head])
        self.assertEqual(cache.writes, ["batch"] * 2)

    def test_context_with_invented_quantity_keeps_the_valid_cross_page_sentence(self):
        def invent_quantity(row, _attempt):
            if row["layout_label"] == "passage_context":
                return "电池在 3 h 后干燥。"
            first, second = re.findall(r'<f id="[1-9]\d*">[^<>]+</f>', row["input"])
            return f"波长从{first}变为{second}。"

        sheets = [("The cell is dry. We scan from 400 nm to",), ("900 nm in this experiment.",)]
        translator, cache = PassageTranslator(invent_quantity), BodyCache()
        options = {"body_cache": cache, "page_separator": "\f"}
        result, text = self.run_pdf(translator, sheets, **options)
        context, sentence = self.assert_passage_retry(translator, "passage_context")
        self.assertEqual(context["input"], "The cell is dry.")
        self.assertEqual(sentence["layout_label"], "cross_page_sentence")
        self.assertEqual(re.sub(r"<[^>]+>", "", sentence["input"]), "We scan from 400 nm to 900 nm in this experiment.")
        self.assertEqual(result.quality, {"outcome": "partial", "translated": 1, "unresolved": 1, "pages": [1]})
        first_page, second_page = ["".join(page.split()) for page in text.split("\f")]
        self.assertIn("400nm", first_page)
        self.assertIn("900nm", second_page)
        self.assertEqual(first_page + second_page, "Thecellisdry.波长从400nm变为900nm。")
        head = next(prompt for prompt in translator.prompts if batch_rows(prompt) == [context])
        tail, = [prompt for prompt in translator.prompts if batch_rows(prompt) == [sentence]]
        first, second = re.findall(r'<f id="[1-9]\d*">[^<>]+</f>', sentence["input"])
        scan = f"波长从{first}变为{second}。"
        self.assertEqual(cache.writes, ["batch"])
        self.assertEqual(set(cache.values), {("batch", tail)})
        self.assert_cached_sentences(cache, {sentence["input"]: scan})
        replies = {context["input"]: "电池干燥。", sentence["input"]: scan}
        fill = PassageTranslator(lambda row, _: replies[row["input"]])
        completed, repaired = self.run_pdf(fill, sheets, **options)
        self.assertEqual(fill.prompts, [head])
        self.assertEqual(completed.quality, {"outcome": "complete", "translated": 2, "unresolved": 0, "pages": []})
        left, right = ["".join(page.split()) for page in repaired.split("\f")]
        self.assertIn("400nm", left)
        self.assertIn("900nm", right)
        self.assertEqual(left + right, "电池干燥。波长从400nm变为900nm。")
        self.assertEqual(cache.writes, ["batch"] * 2)
        self.assertEqual(set(cache.values), {("batch", head), ("batch", tail)})
        self.assert_cached_sentences(cache, replies)
        cached, repeated = self.run_pdf(fill, sheets, **options)
        self.assertEqual((cached.quality, repeated), (completed.quality, repaired))
        self.assertEqual(fill.prompts, [head])
        self.assertEqual(cache.writes, ["batch"] * 2)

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
        context, sentence = self.assert_passage_retry(translator, "cross_page_sentence")
        self.assertEqual(context["input"], "The setup is ready.")
        self.assertEqual(sentence["layout_label"], "cross_page_sentence")
        self.assertEqual(re.sub(r"<[^>]+>", "", sentence["input"]), "We scan from 400 nm to 900 nm in this experiment.")
        self.assertEqual(result.quality, {"outcome": "complete", "translated": 2, "unresolved": 0, "pages": []})
        first_page, second_page = ["".join(page.split()) for page in text.split("\f")]
        self.assertIn("400nm", first_page)
        self.assertIn("900nm", second_page)
        self.assertEqual(first_page + second_page, "设备已就绪。本次实验从400nm扫描至900nm。")
        self.assertEqual(cache.writes, ["batch", "batch"])
        self.assertEqual(self.run_pdf(translator, sheets, body_cache=cache, page_separator="\f")[1], text)
        self.assertEqual(len(translator.requests), 3)

    def test_cross_page_late_formula_retry_keeps_each_sentence_under_its_original_key(self):
        sheets = [("We scan from 400 nm to",), ("900 nm in this experiment. The cell is dry.",)]
        neighbor = "The cell is dry."
        complete = {"outcome": "complete", "translated": 2, "unresolved": 0, "pages": []}

        def correct_reply(row, _attempt):
            if row["input"] == neighbor:
                return "电池干燥。"
            first, second = re.findall(r'<f id="[1-9]\d*">[^<>]+</f>', row["input"])
            return f"本次实验从{first}扫描至{second}。"

        clean, accepted = PassageTranslator(correct_reply), BodyCache()
        reference, expected_pdf = self.run_pdf(clean, sheets, body_cache=accepted, page_separator="\f")
        self.assertEqual(reference.quality, complete)
        (sentence,), (context,) = clean.requests
        self.assertEqual(context, {"id": 0, "input": neighbor, "layout_label": "passage_context"})
        self.assertEqual((sentence["id"], sentence["layout_label"]), (0, "cross_page_sentence"))
        self.assertEqual(re.sub(r"<[^>]+>", "", sentence["input"]), "We scan from 400 nm to 900 nm in this experiment.")
        first_tag, second_tag = re.findall(r'<f id="[1-9]\d*">[^<>]+</f>', sentence["input"])
        self.assertIn(">400 nm</f>", first_tag)
        self.assertIn(">900 nm</f>", second_tag)
        replies = {sentence["input"]: f"本次实验从{first_tag}扫描至{second_tag}。", neighbor: "电池干燥。"}
        self.assertEqual(accepted.writes, ["batch"] * 2)
        self.assert_cached_sentences(accepted, replies)
        head, tail = clean.prompts
        self.assertEqual(set(accepted.values), {("batch", head), ("batch", tail)})
        cases = [
            (1, "empty", True, False), (4, "empty", True, False), (8, "empty", True, False),
            (4, "off", True, False), (4, "tail", True, False), (4, "head", True, True),
            (4, "head", True, False), (4, "empty", True, True), (4, "empty", False, False),
        ]
        for workers, seed, recover, damage_neighbor in cases:
            with self.subTest(workers=workers, seed=seed, recover=recover, damage_neighbor=damage_neighbor):
                def translate_item(row, attempt, recover=recover, damage_neighbor=damage_neighbor):
                    if row["input"] == neighbor:
                        return "" if damage_neighbor and attempt == 1 else replies[neighbor]
                    if attempt == 1 or not recover:
                        return f"{first_tag}{second_tag}是本次实验的测量范围。"
                    return replies[row["input"]]

                translator = PassageTranslator(translate_item)
                cache = None if seed == "off" else BodyCache()
                if seed in ("head", "tail"):
                    key = ("batch", head if seed == "head" else tail)
                    cache.values[key] = accepted.values[key]
                options = {"body_cache": cache, "page_separator": "\f", "pool_max_workers": workers}
                result, text = self.run_pdf(translator, sheets, **options)
                first_page, second_page = ["".join(page.split()) for page in text.split("\f")]
                if recover:
                    self.assertEqual(result.quality, complete)
                    self.assertIn("400nm", first_page)
                    self.assertIn("900nm", second_page)
                    self.assertEqual(first_page + second_page, "本次实验从400nm扫描至900nm。电池干燥。")
                    self.assertEqual(text, expected_pdf)
                else:
                    self.assertEqual(result.quality, {"outcome": "partial", "translated": 0, "unresolved": 2, "pages": [1, 2]})
                    self.assertEqual((first_page, second_page), ("Wescanfrom400nmto", "900nminthisexperiment.电池干燥。"))
                    self.assertEqual(cache.writes, ["batch"])
                    self.assertEqual(set(cache.values), {("batch", tail)})
                    self.assert_cached_sentences(cache, {neighbor: replies[neighbor]})
                expected = [] if seed == "head" else [[sentence], [sentence]]
                if seed != "tail":
                    expected.extend([[context]] * (1 + int(damage_neighbor)))
                self.assertCountEqual(translator.requests, expected)
                if not recover:
                    fill = PassageTranslator(correct_reply)
                    result, text = self.run_pdf(fill, sheets, **options)
                    self.assertEqual(fill.prompts, [head])
                    self.assertEqual((result.quality, text), (complete, expected_pdf))
                if cache is not None:
                    writes = ["batch"] * (1 if seed in ("head", "tail") else 2)
                    self.assertEqual(cache.writes, writes)
                    self.assertEqual(set(cache.values), {("batch", head), ("batch", tail)})
                    self.assert_cached_sentences(cache, replies)
                    self.assertEqual(cache.values, accepted.values)
                    cached, replay = self.run_pdf(translator, sheets, **options)
                    self.assertEqual((cached.quality, replay), (result.quality, text))
                    self.assertCountEqual(translator.requests, expected)
                    self.assertEqual(cache.writes, writes)
                for row, original in [(sentence, head), (context, tail)]:
                    prompts = [prompt for prompt in translator.prompts if batch_rows(prompt) == [row]]
                    if not prompts:
                        continue
                    self.assertEqual(prompts[0], original)
                    if len(prompts) == 2:
                        self.assertIn(original.rsplit("\n## Here is the input:", 1)[0], prompts[1])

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
                return f"先检查{fields[1]}，延迟为{fields[0]}。"
            return f"如果误差小于{fields[0]}，就停止。"

        translator = PassageTranslator(reply)
        result, text = self.run_pdf(translator, [(
            "The delay = 15 ms. First check f(x) < 0.", "If the error < 0.01, stop.",
        )])
        (delay,), (condition,) = translator.requests
        self.assertEqual([delay["id"], condition["id"]], [0, 0])
        self.assertEqual([re.sub(r'<f id="\d+">', '<f>', row["input"]) for row in (delay, condition)], [
            "The delay = <f>15 ms</f>. First check <f>f(x) &lt; 0</f>.",
            "If the error < <f>0.01</f>, stop.",
        ])
        self.assertEqual(result.quality["unresolved"], 0)
        self.assertEqual("".join(text.split()), "先检查f(x)<0，延迟为15ms。如果误差小于0.01，就停止。")

    def test_measured_assignments_preserve_symbols_but_keep_labels_translatable(self):
        def reply(row, _attempt):
            return row['input'].replace('Use ', '采用').replace(' for the sample.', '测量样品。').replace(
                'The distance ', '距离为').replace(' in the setup.', '。')

        tr = PassageTranslator(reply)
        result, text = self.run_pdf(tr, [('Use r = 36 cm for the sample.', 'The distance (d) = 18 mm in the setup.')])
        submitted = [re.sub(r'<f id="\d+">', '<f>', row['input']) for batch in tr.requests for row in batch]
        self.assertCountEqual(submitted, ['Use <f>r = 36 cm</f> for the sample.',
                                         'The distance <f>(d) = 18 mm</f> in the setup.'])
        self.assertEqual(''.join(text.split()), '采用r=36cm测量样品。距离为(d)=18mm。')
        self.assertEqual(result.quality['unresolved'], 0)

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
        (first,), (second,) = translator.requests
        self.assertEqual([first["id"], second["id"]], [0, 0])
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

    def resend_body(self, translator, pair, *, missing=False, failure=None, wait_for_neighbor=False):
        first, second = pair
        replies = {first: "苹果是红色的。", second: "海水呈蓝色。" if missing else "海洋是蓝色的。"}
        rejected = False
        neighbor_sent = threading.Event()

        def respond(prompt, **kwargs):
            nonlocal rejected
            if "## Here is the input:" not in prompt:
                return replies[prompt.rsplit("Now translate the following text:", 1)[1].strip()]
            rows = batch_rows(prompt)
            if first in [row["input"] for row in rows]:
                if not rejected:
                    rejected = True
                    if wait_for_neighbor:
                        self.assertTrue(neighbor_sent.wait(5))
                    raise translator.rejection
                if failure is not None:
                    raise failure
            else:
                neighbor_sent.set()
            return json.dumps([{"id": row["id"], "output": replies[row["input"]]} for row in rows
                               if not missing or row["input"] != first])

        return patch.object(translator, "llm_translate", side_effect=respond)

    def assert_body_resend(self, send, expected_batches):
        batches = [call for call in send.call_args_list if "## Here is the input:" in call.args[0]]
        sources = [[row["input"] for row in batch_rows(call.args[0])] for call in batches]
        self.assertCountEqual(sources, expected_batches + [expected_batches[0]])
        initial, resent = [call for call, inputs in zip(batches, sources, strict=True) if inputs == expected_batches[0]]
        self.assertEqual(initial, resent)
        self.assertTrue(initial.kwargs["rate_limit_params"]["body_batch"])

    def test_rejected_body_resends_identical_batch_once_and_caches_valid_reply(self):
        for lang_in, pair, batches in body_routes:
            with self.subTest(lang_in=lang_in):
                translator, cache = RejectingTranslator(), BodyCache()
                with self.resend_body(translator, pair) as send:
                    for _ in range(2):
                        result, text = self.run_pdf(translator, [pair], lang_in=lang_in, body_cache=cache)
                        self.assertEqual(result.quality["outcome"], "complete")
                        self.assertEqual("".join(text.split()), "苹果是红色的。海洋是蓝色的。")
                self.assert_body_resend(send, batches)
                self.assertEqual(send.call_count, len(batches) + 1)
                self.assertEqual(cache.writes, ["batch"] * len(batches))

    def test_rejected_body_resend_repairs_only_missing_translation(self):
        for lang_in, pair, batches in body_routes:
            with self.subTest(lang_in=lang_in):
                translator, cache = RejectingTranslator(), BodyCache()
                with self.resend_body(translator, pair, missing=True) as send:
                    result, text = self.run_pdf(translator, [pair], lang_in=lang_in, body_cache=cache)
                self.assert_body_resend(send, batches)
                repair, = [call for call in send.call_args_list if "## Here is the input:" not in call.args[0]]
                self.assertEqual(repair.args[0].rsplit("Now translate the following text:", 1)[1].strip(), pair[0])
                self.assertEqual(result.quality["outcome"], "complete")
                self.assertEqual("".join(text.split()), "苹果是红色的。海水呈蓝色。")

    def test_rejected_body_resend_propagates_fatal_errors_without_singles(self):
        for lang_in, pair, batches, workers in [
            ("en", english_pair, [[english_pair[0]]], 1),
            ("en", english_pair, [[english_pair[0]], [english_pair[1]]], 2),
            ("fr", french_pair, [list(french_pair)], 1),
        ]:
            with self.subTest(lang_in=lang_in, workers=workers):
                translator, cache = RejectingTranslator(), BodyCache()
                failure = RejectingTranslator(code="unsupported_parameter").rejection
                with self.resend_body(translator, pair, failure=failure, wait_for_neighbor=workers == 2) as send:
                    with self.assertRaises(openai.BadRequestError) as caught:
                        self.run_pdf(translator, [pair], lang_in=lang_in, body_cache=cache, pool_max_workers=workers)
                self.assertIs(caught.exception, failure)
                self.assert_body_resend(send, batches)
                self.assertEqual(send.call_count, len(batches) + 1)
                if workers == 2:
                    self.assertEqual(cache.writes, ["batch"])
                    self.assert_cached_sentences(cache, {pair[1]: "海洋是蓝色的。"})
                else:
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
            for lang_in, pair, batches in body_routes:
                with self.subTest(code=code, headers=headers, lang_in=lang_in):
                    translator, cache = RejectingTranslator(code=code, reject_inputs=pair), BodyCache()
                    translator.rejection.response.headers.update(headers)
                    for _ in range(2):
                        result, text = self.run_pdf(translator, [pair], lang_in=lang_in, body_cache=cache)
                        self.assertEqual(result.quality, {"outcome": "complete", "translated": 2, "unresolved": 0, "pages": []})
                        self.assertEqual("".join(text.split()), "苹果是红色的。海洋是蓝色的。")
                    self.assertCountEqual(translator.batches, batches * attempts)
                    self.assertCountEqual(translator.singles, pair)
                    self.assertCountEqual(cache.writes, ["llm-single", "llm-single"] + ["batch"] * len(batches))
                    if lang_in == "en":
                        self.assert_cached_sentences(cache, {pair[0]: "苹果是红色的。", pair[1]: "海洋是蓝色的。"})

    def network_failure_pages(self, translator, lang_in="en"):
        translations = {
            "The apples have ripened.": "苹果成熟了。",
            "The water looks clear.": "水看起来很清澈。",
            "The fruit tastes sweet.": "水果很甜。",
            "The oceans are calm.": "海洋很平静。",
        }
        if lang_in == "fr":
            translations = {
                "Les pommes ont mûri.": "苹果成熟了。",
                "L'eau semble claire.": "水看起来很清澈。",
                "Le fruit est sucré.": "水果很甜。",
                "Les océans sont calmes.": "海洋很平静。",
            }
        original = translator.translate

        def translate_sheet(text, **kwargs):
            translated = original(text, **kwargs)
            return translations.get(translated, translated)

        translator.translate = translate_sheet
        keys = tuple(translations)
        return [english_pair if lang_in == "en" else french_pair, keys[:2], keys[2:]]

    def test_rejected_body_single_keeps_original_and_continues_other_batches(self):
        translator, cache = RejectingTranslator(reject_single="Apples are red."), BodyCache()
        sheets = self.network_failure_pages(translator)
        with self.assertLogs("babeldoc.translation", level="INFO") as logs:
            result, text = self.run_pdf(translator, sheets, body_cache=cache, page_separator="\f")
        self.assertEqual(result.quality, {"outcome": "partial", "translated": 5, "unresolved": 1, "pages": [1]})
        sources = [source for sheet in sheets for source in sheet]
        self.assertCountEqual(translator.batches, [[source] for source in sources] + [["Apples are red."]])
        self.assertEqual(translator.singles, ["Apples are red."])
        self.assertEqual(cache.writes, ["batch"] * 5)
        self.assertCountEqual([batch_rows(prompt)[0]["input"] for _, prompt in cache.values], sources[1:])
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
        for lang_in, pair, batches in body_routes:
            with self.subTest(lang_in=lang_in):
                first, second = pair
                translator, cache = RejectingTranslator(reject_batch=False, reject_single=first), BodyCache()
                translator.bad_batch = lambda rows, neighbor=second: json.dumps([
                    {"id": row["id"], "output": "海水呈蓝色。"} for row in rows if row["input"] == neighbor
                ])
                result, text = self.run_pdf(translator, [pair], lang_in=lang_in, body_cache=cache)
                self.assertEqual(result.quality, {"outcome": "partial", "translated": 1, "unresolved": 1, "pages": [1]})
                self.assertCountEqual(translator.batches, batches)
                self.assertEqual(translator.singles, [first])
                self.assertIn("海水呈蓝色。", text)
                self.assertIn(first, text)
                self.assertEqual(cache.writes, ["batch"] if lang_in == "en" else [])
                self.assert_cached_sentences(cache, {second: "海水呈蓝色。"} if lang_in == "en" else {})

    def test_rejected_body_partial_batch_reuses_only_the_successful_single(self):
        for lang_in, pair, batches in body_routes:
            with self.subTest(lang_in=lang_in):
                first, second = pair
                translator, cache = RejectingTranslator(reject_inputs=pair, reject_single=second), BodyCache()
                result, text = self.run_pdf(translator, [pair], lang_in=lang_in, body_cache=cache, pool_max_workers=2)
                self.assertEqual(result.quality, {"outcome": "partial", "translated": 1, "unresolved": 1, "pages": [1]})
                self.assertIn("苹果是红色的。", text)
                self.assertIn(second, text)
                self.assertCountEqual(translator.batches, batches * 2)
                self.assertCountEqual(translator.singles, pair)
                self.assertCountEqual(cache.writes, ["llm-single", "batch"] if lang_in == "en" else ["llm-single"])
                self.assert_cached_sentences(cache, {first: "苹果是红色的。"} if lang_in == "en" else {})
                retry = RejectingTranslator(reject_inputs=pair)
                result, text = self.run_pdf(retry, [pair], lang_in=lang_in, body_cache=cache)
                self.assertEqual(retry.batches, [[second]] * 2 if lang_in == "en" else [list(pair)] * 2)
                self.assertEqual(retry.singles, [second])
                self.assertEqual(result.quality["outcome"], "complete")
                self.assertIn("海洋是蓝色的。", text)
                self.assertCountEqual(cache.writes, ["llm-single", "llm-single"] + ["batch"] * len(batches))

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
                self.completed = []

            def answer(self, prompt, send):
                self.calls.append(prompt)
                if len(self.calls) > 2:
                    raise AssertionError("queued work or repair was sent after the timeout")
                if self.started.wait() == 0:
                    raise TimeoutError("HTTP 504 first failure")
                # Deliver the other reply after the first exception reaches the scheduler.
                time.sleep(0.15)
                if self.valid:
                    self.completed = [prompt] if self.plain else [row["input"] for row in batch_rows(prompt)]
                    return send(prompt)
                return ""

            def llm_translate(self, prompt, **kwargs):
                return self.answer(prompt, super().llm_translate)

            def translate(self, text, **kwargs):
                if self.plain:
                    return self.answer(text, super().translate)
                return super().translate(text, **kwargs)

        # With two paragraphs per page the planner makes two cross-page batches
        # and two single-page batches. The ordinary path sends six paragraphs.
        for plain, lang_in in ((False, "en"), (False, "fr"), (True, "en")):
            for valid in (True, False):
                with self.subTest(plain=plain, valid=valid, lang_in=lang_in):
                    cache = BodyCache()
                    stalled = Staggered(plain, valid)
                    sheets = self.network_failure_pages(stalled, lang_in)
                    with self.assertRaisesRegex(TimeoutError, "HTTP 504 first failure"):
                        self.run_pdf(stalled, sheets, lang_in=lang_in, body_cache=cache, pool_max_workers=2)
                    self.assertEqual(len(stalled.calls), 2)
                    self.assertEqual(cache.writes, ["plain" if plain else "batch"] if valid else [])
                    retry = BodyTranslator(2, plain=plain)
                    self.network_failure_pages(retry, lang_in)
                    result, text = self.run_pdf(retry, sheets, lang_in=lang_in, body_cache=cache)
                    self.assertEqual(len(retry.requests), (4 if lang_in == "fr" else 6) - int(valid))
                    retried = retry.plain_inputs if plain else [source for group in retry.batch_inputs for source in group]
                    self.assertCountEqual(stalled.completed + retried, [source for sheet in sheets for source in sheet])
                    self.assertEqual(retry.single_inputs, [])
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
            for lang_in, pair, batches in body_routes:
                with self.subTest(invalid=invalid, lang_in=lang_in):
                    cache = BodyCache()
                    translator = BodyTranslator(2, bad_batch=invalid)
                    _, original = self.run_pdf(translator, [pair], lang_in=lang_in, body_cache=cache)
                    self.assertEqual(cache.writes, ["llm-single", "llm-single"])
                    self.assertCountEqual(translator.batch_inputs, batches)
                    self.assertCountEqual(translator.single_inputs, pair)
                    kinds = ["batch", "llm-single"] * 2 if lang_in == "en" else ["batch", "llm-single", "llm-single"]
                    requests = [(kind, True) for kind in kinds]
                    self.assertEqual(translator.requests, requests)
                    translator.bad_batch = None
                    for _ in range(2):
                        result, text = self.run_pdf(translator, [pair], lang_in=lang_in, body_cache=cache)
                        self.assertEqual(result.quality["outcome"], "complete")
                        self.assertEqual(text, original)
                        self.assertEqual("".join(text.split()), "苹果是红色的。海洋是蓝色的。")
                    self.assertEqual(cache.writes, ["llm-single", "llm-single"] + ["batch"] * len(batches))
                    self.assertEqual(translator.requests[len(requests):], [("batch", True)] * len(batches))
                    self.assertCountEqual(translator.batch_inputs, batches * 2)
                    self.assertCountEqual(translator.single_inputs, pair)

    def test_partial_batch_only_requests_the_unassigned_paragraph_once(self):
        for lang_in, pair, batches in body_routes:
            first, second = pair
            for extra_rows in [
                [], [{"output": "错误。"}], [{"id": -1, "output": "错误。"}], [{"id": 0, "input": first}],
                [{"id": 0, "output": "错误甲。"}, {"id": 0, "output": "错误乙。"}],
            ]:
                with self.subTest(extra_rows=extra_rows, lang_in=lang_in):
                    def partial(items, invalid=extra_rows, target=first, neighbor=second):
                        rows = [{"id": item["id"], "output": "海水呈蓝色。"} for item in items if item["input"] == neighbor]
                        if any(item["input"] == target for item in items):
                            rows.extend(invalid)
                        return json.dumps(rows, ensure_ascii=False)

                    translator, cache = BodyTranslator(2, bad_batch=partial), BodyCache()
                    result, text = self.run_pdf(translator, [pair], lang_in=lang_in, body_cache=cache)
                    self.assertCountEqual(translator.batch_inputs, batches)
                    self.assertEqual(translator.single_inputs, [first])
                    self.assertCountEqual(cache.writes, ["llm-single", "batch"] if lang_in == "en" else ["llm-single"])
                    self.assert_cached_sentences(cache, {second: "海水呈蓝色。"} if lang_in == "en" else {})
                    self.assertEqual(result.quality, {"outcome": "complete", "translated": 2, "unresolved": 0, "pages": []})
                    self.assertLess(text.index("苹果是红色的。"), text.index("海水呈蓝色。"))
                    self.assertNotIn("错误", text)
                    self.assertNotIn("错误", "".join(cache.values.values()))

    def test_missing_sentence_retries_only_the_absent_sentence(self):
        first = "The sensor stays dry."
        second = "The pressure remains stable."
        sheets = [(first + " " + second,)]
        replies = {first: "传感器保持干燥。", second: "压力保持稳定。"}
        for plain, workers in ((False, 1), (True, 1), (False, 2), (True, 2)):
            for recover in (False, True):
                with self.subTest(plain=plain, recover=recover, workers=workers):
                    seen = []
                    prompts = []
                    filling = False

                    class MissingSentence(BodyTranslator):
                        def llm_translate(self, prompt, **kwargs):
                            prompts.append(prompt)
                            return super().llm_translate(prompt, **kwargs)

                        def translate(self, text, **kwargs):
                            seen.append(text)
                            if text == second and not filling:
                                return replies[second] if recover and seen.count(second) == 2 else ""
                            return replies[text]

                    cache = BodyCache()
                    translator = MissingSentence(0, plain)
                    options = {"body_cache": cache, "pool_max_workers": workers}
                    result, text = self.run_pdf(translator, sheets, **options)
                    self.assertCountEqual(seen, [first, second, second])
                    if workers == 1:
                        self.assertEqual(seen, [first, second, second])
                    self.assertEqual(result.quality["pages"], [] if recover else [1])
                    self.assertEqual("".join(text.split()), "传感器保持干燥。" + ("压力保持稳定。" if recover else "Thepressureremainsstable."))
                    self.assertNotIn("", cache.values.values())
                    kind = "plain" if plain else "batch"
                    originals = {}
                    for prompt in prompts:
                        if "## Here is the input:" in prompt:
                            row, = batch_rows(prompt)
                            originals.setdefault(row["input"], prompt)
                    expected_calls = 3
                    if not recover:
                        if plain:
                            self.assertEqual(cache.writes, [])
                            self.assertEqual(cache.values, {})
                        else:
                            self.assertEqual(cache.writes, ["batch"])
                            self.assertEqual(set(cache.values), {("batch", originals[first])})
                            self.assert_cached_sentences(cache, {first: replies[first]})
                        recovery_start = len(prompts)
                        filling = True
                        result, text = self.run_pdf(translator, sheets, **options)
                        missing = [first, second] if plain else [second]
                        expected_calls += len(missing)
                        if workers == 1:
                            self.assertEqual(seen[3:], missing)
                        else:
                            self.assertCountEqual(seen[3:], missing)
                        self.assertEqual(prompts[recovery_start:], [] if plain else [originals[second]])
                        self.assertEqual(result.quality["pages"], [])
                        self.assertEqual("".join(text.split()), replies[first] + replies[second])
                    self.assertEqual(cache.writes, [kind, kind])
                    if plain:
                        self.assertEqual(cache.values, {("plain", source): reply for source, reply in replies.items()})
                    else:
                        self.assertEqual(set(cache.values), {("batch", originals[source]) for source in replies})
                        self.assert_cached_sentences(cache, replies)
                    cached, repeated = self.run_pdf(translator, sheets, **options)
                    self.assertEqual((cached.quality, repeated), (result.quality, text))
                    self.assertEqual(len(seen), expected_calls)
                    self.assertEqual(cache.writes, [kind, kind])

    def test_repeated_prose_keeps_each_short_sentence_during_cache_replay(self):
        sheets = [("Apples are red. Oceans are blue.", "Oceans are blue. Apples are red."),
                  ("Apples are red. Apples are red.", "Oceans are blue. Oceans are blue.")]
        red, blue = "苹果是红色的。", "海洋是蓝色的。"
        for plain in (False, True):
            with self.subTest(plain=plain):
                translator, cache = BodyTranslator(2, plain=plain), BodyCache()
                for _ in range(2):
                    result, text = self.run_pdf(translator, sheets, body_cache=cache)
                    self.assertEqual(result.quality, {"outcome": "complete", "translated": 4, "unresolved": 0, "pages": []})
                    self.assertEqual("".join(text.split()), red + blue + blue + red + red * 2 + blue * 2)
                    self.assertTrue(translator.requests)
                    if _ == 0:
                        first_calls = len(translator.requests)
                    else:
                        self.assertEqual(len(translator.requests), first_calls)

    def test_repeated_prose_rejects_generated_loops_without_caching_them(self):
        source = "The capillaries remain intact after processing."
        for plain in (False, True):
            for loop in ("(c)," * 32, "毛细" * 65, "翻译" * 11000):
                with self.subTest(plain=plain, loop=loop[:6], length=len(loop)):
                    calls = []

                    class RepeatingReply(BodyTranslator):
                        def translate(self, text, **kwargs):
                            calls.append(text)
                            return "毛细管保持完整。" + loop

                    cache = BodyCache()
                    result, text = self.run_pdf(RepeatingReply(0, plain), [(source,)], body_cache=cache)
                    self.assertEqual(calls, [source, source])
                    self.assertIn(source, text)
                    self.assertEqual(result.quality["pages"], [1])
                    self.assertEqual(cache.writes, [])

    def test_copied_english_sentence_is_not_accepted_with_chinese_prefix(self):
        source = "The instrument remains stable after calibration."
        for plain in (False, True):
            with self.subTest(plain=plain):
                class MixedReply(BodyTranslator):
                    def translate(self, text, **kwargs):
                        return "仪器稳定。" + text if text == source else super().translate(text, **kwargs)

                cache = BodyCache()
                result, text = self.run_pdf(MixedReply(2, plain), [(source, "Oceans are blue.")], body_cache=cache)
                self.assertEqual(result.quality, {"outcome": "partial", "translated": 1, "unresolved": 1, "pages": [1]})
                self.assertNotIn("仪器稳定", text)
                self.assertNotIn("仪器稳定", "".join(cache.values.values()))
                self.assertIn(source, text)
                self.assertIn("海洋是蓝色的。", text)

    def test_adjacent_distinct_paragraphs_recheck_identical_long_translation(self):
        first = "The sensor measures the pressure of the liquid."
        second = "The sensor measures the density of the liquid."
        value = "实验中的传感器测量液体的压力。"
        corrected = "实验中的传感器测量液体的密度。"
        for plain in (False, True):
            for recover in (False, True):
                with self.subTest(plain=plain, recover=recover):
                    seen = []

                    class Copied(BodyTranslator):
                        def translate(self, text, **kwargs):
                            seen.append(text)
                            if text == first:
                                time.sleep(0.05)
                            return corrected if recover and text == second and seen.count(second) > 1 else value

                    cache = BodyCache()
                    result, text = self.run_pdf(Copied(0, plain), [(first, second)], pool_max_workers=2, body_cache=cache)
                    self.assertEqual(seen.count(second), 2)
                    self.assertEqual(result.quality["pages"], [] if recover else [1])
                    self.assertEqual(text.count(value), 1)
                    self.assertIn(corrected if recover else second, text)
                    self.assertNotEqual(cache.get("plain", second), value)
                    self.assertFalse(any(reply.count(value) > 1 for reply in cache.values.values()))

    def test_cross_batch_reversed_completion_does_not_hide_a_chain_of_copies(self):
        first = "The probe measures the density of the sample."
        second = "The probe measures the pressure of the sample."
        third = "The probe measures the volume of the sample."
        copied = "实验室中的探针测量样品的密度。"
        for plain in (False, True):
            with self.subTest(plain=plain):
                seen = []
                second_ready = threading.Event()

                class Reversed(BodyTranslator):
                    def translate(self, text, **kwargs):
                        seen.append(text)
                        if text == first:
                            if not second_ready.wait(5):
                                raise AssertionError("Independent requests did not overlap")
                        else:
                            second_ready.set()
                        return copied

                cache = BodyCache()
                result, text = self.run_pdf(Reversed(0, plain), [(first, second), (third,)],
                                            pool_max_workers=2, body_cache=cache)
                self.assertCountEqual(seen, [first, second, second, third, third])
                self.assertEqual(result.quality, {"outcome": "partial", "translated": 1, "unresolved": 2, "pages": [1, 2]})
                self.assertEqual("".join(text.split()), "".join((copied + second + third).split()))
                self.assertEqual(len(cache.writes), 1)

    def test_batch_and_repair_share_the_configured_concurrency(self):
        class Concurrent(BodyTranslator):
            def __init__(self):
                super().__init__(2)
                self.active = self.peak = self.repairs = 0
                self.lock = threading.Lock()

            def llm_translate(self, prompt, **kwargs):
                batch = "## Here is the input:" in prompt
                with self.lock:
                    self.active += 1
                    self.peak = max(self.active, self.peak)
                    self.repairs += int(not batch)
                try:
                    time.sleep(0.025)
                    return "[]" if batch else super().llm_translate(prompt, **kwargs)
                finally:
                    with self.lock:
                        self.active -= 1

        for limit in (1, 4, 8):
            translator = Concurrent()
            sheets = [("Apples are red.", "Oceans are blue.")] * 12
            with self.subTest(limit=limit):
                result, text = self.run_pdf(translator, sheets, pool_max_workers=limit)
                self.assertEqual(translator.repairs, 24)
                self.assertLessEqual(translator.peak, limit)
                self.assertEqual(result.quality["translated"], 24)
                self.assertEqual(text.count("海洋是蓝色的。"), 12)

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
                self.assertEqual([kind for kind, _ in translator.requests], ["plain" if plain else "batch"] * 2)
                if plain:
                    self.assertCountEqual(translator.plain_inputs, list(replies))
                else:
                    self.assertCountEqual(translator.batch_inputs, [[source] for source in replies])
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
                    rows = batch_rows(prompt)
                    self.batch_inputs.append([(row["id"], row["input"]) for row in rows])
                    answers = []
                    for row in reversed(rows):
                        source = row["input"]
                        if self.ocean in source:
                            self.neighbor = source
                            output = source.replace(self.ocean, "海水呈蓝色。")
                        else:
                            self.batch_prompt = prompt
                            self.first = source
                            valid = source.replace("Fidelity is", "保真度为").replace(self.apple, "苹果是红色的。")
                            output = self.corrupt(valid)
                        answers.append({"id": row["id"], "output": output})
                    return json.dumps(answers, ensure_ascii=False)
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
                if reference:
                    self.assertEqual(translator.batch_inputs, [[(0, translator.first), (1, translator.neighbor)]])
                    self.assertEqual(translator.requests, ["batch"])
                else:
                    self.assertCountEqual(translator.batch_inputs, [[(0, translator.first)], [(0, ocean)]])
                    self.assertEqual(translator.requests, ["batch", "batch"])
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
                subject = "输出层有" if self.recover and text in self.single_inputs else "共有"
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
                batch, = [p for p in translator.prompts if "## Here is the input:" in p and "The output layer has" in p]
                other, = [p for p in translator.prompts if "## Here is the input:" in p and "Oceans are blue." in p]
                repair, = [p for p in translator.prompts if "Now translate the following text:" in p]
                rejected, = batch_rows(batch)
                neighbor, = batch_rows(other)
                self.assertEqual((rejected["id"], neighbor["id"], neighbor["input"]), (0, 0, "Oceans are blue."))
                self.assertEqual(translator.single_inputs, [rejected["input"]])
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
                    self.assertCountEqual(cache.writes, ["batch", "batch", "llm-single"])
                    self.assertEqual(self.run_pdf(translator, sheets, **options)[1], text)
                    self.assertEqual(len(translator.prompts), 3)
                else:
                    self.assertEqual(result.quality, {"outcome": "partial", "translated": 1, "unresolved": 1, "pages": [1]})
                    self.assertEqual("".join(text.split()), "Theoutputlayerhas4nodes.海洋是蓝色的。")
                    self.assertEqual(cache.writes, ["batch"])
                    self.assert_cached_sentences(cache, {neighbor["input"]: "海洋是蓝色的。"})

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
                expected_inputs = [source] * len(replies) + [neighbor]
                self.assertEqual(translator.inputs, expected_inputs)
                self.assertEqual(translator.batch_inputs, [[source], [neighbor]])
                self.assertEqual(translator.single_inputs, [source] * (len(replies) - 1))
                if replies[-1] == reordered:
                    self.assertEqual(result.quality["outcome"], "complete")
                    self.assertEqual("".join(text.split()), reordered + "海洋是蓝色的。")
                    self.assertEqual(self.run_pdf(translator, [(source, neighbor)], **options)[1], text)
                    self.assertEqual(translator.inputs, expected_inputs)
                else:
                    self.assertEqual(result.quality, {"outcome": "partial", "translated": 1, "unresolved": 1, "pages": [1]})
                    self.assertEqual("".join(text.split()), source.replace(" ", "") + "海洋是蓝色的。")
                    self.assertEqual(cache.writes, ["batch"])
                    self.assert_cached_sentences(cache, {neighbor: "海洋是蓝色的。"})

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
        self.assertEqual([kind for kind, _ in translator.requests], ["batch", "llm-single", "batch"])
        self.assertEqual(translator.batch_inputs, [[translator.conditions[0]], ["Oceans are blue."]])
        self.assertEqual(translator.single_inputs, [translator.conditions[0]])
        self.assertCountEqual(cache.writes, ["batch", "batch", "llm-single"])
        for kind, prompt in cache.values:
            if kind == "batch" and batch_rows(prompt)[0]["input"] == "Oceans are blue.":
                self.assertNotIn("f(x)", prompt)
            else:
                self.assertEqual(prompt.count("f(x) &gt; 0"), 1, kind)
                self.assertEqual(prompt.count("f(x) &lt; 0"), 1, kind)
            self.assertNotIn("formula_placeholders_hint", prompt)
            self.assertNotIn("Formula placeholder hint", prompt)
        self.assertEqual(self.run_pdf(translator, sheets, **options)[1], text)
        self.assertEqual(len(translator.conditions), 2)
        self.assertEqual(len(translator.requests), 3)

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
        contexts, sentences = [], []
        for request in translator.requests:
            row, = request
            self.assertEqual(row["id"], 0)
            self.assertNotIn("math_context", row)
            if row["layout_label"] == "passage_context":
                contexts.append(row["input"])
            else:
                self.assertEqual(row["layout_label"], "cross_page_sentence")
                sentences.append(row)
        self.assertCountEqual(contexts, ["Some background.", "Another sentence."])
        sentence, retry = sentences
        self.assertEqual(sentence, retry)
        self.assertEqual(sentence["input"].count(expression), 1)
        self.assertEqual(re.sub(r"<[^>]+>", "", sentence["input"]), f"We evaluate {expression} under pressure.")
        self.assertEqual(result.quality["unresolved"], 0)
        self.assertIn("h=f(g(x,y),z+1)", "".join(text.split()))
        self.assertEqual(cache.writes, ["batch"] * 3)
        self.assertEqual(self.run_pdf(translator, sheets, body_cache=cache)[1], text)
        self.assertEqual(len(translator.requests), 4)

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
                self.assertEqual(cache.writes, ["plain" if plain else "batch"])
                self.assertEqual([kind for kind, _ in translator.requests],
                                 ["plain", "plain"] if plain else ["batch", "llm-single", "batch"])
                if plain:
                    self.assertEqual(cache.get("plain", "Oceans are blue."), "海洋是蓝色的。")
                else:
                    self.assert_cached_sentences(cache, {"Oceans are blue.": "海洋是蓝色的。"})
                    self.assertEqual(translator.batch_inputs, [[translator.fidelity_input], ["Oceans are blue."]])
                    self.assertEqual(translator.single_inputs, [translator.fidelity_input])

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
        for lang_in, pair, batches in body_routes:
            with self.subTest(lang_in=lang_in):
                def empty_outputs(rows, first=pair[0]):
                    return json.dumps([{"id": row["id"], "output": " " if row["input"] == first else ""}
                                       for row in reversed(rows)])

                translator, cache = BodyTranslator(2, bad_batch=empty_outputs), BodyCache()
                first, text = self.run_pdf(translator, [pair], lang_in=lang_in, body_cache=cache)
                self.assertEqual(first.quality["outcome"], "complete")
                self.assertEqual("".join(text.split()), "苹果是红色的。海洋是蓝色的。")
                self.assertCountEqual(translator.batch_inputs, batches)
                self.assertCountEqual(translator.single_inputs, pair)
                kinds = ["batch", "llm-single"] * 2 if lang_in == "en" else ["batch", "llm-single", "llm-single"]
                self.assertEqual([k for k, _ in translator.requests], kinds)
                self.assertCountEqual(cache.writes, ["batch"] * len(batches) + ["llm-single"] * 2)
                self.assertEqual(self.run_pdf(translator, [pair], lang_in=lang_in, body_cache=cache)[1], text)
                self.assertEqual(len(translator.requests), len(batches) + 2)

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
        for lang_in, pair, batches in body_routes:
            first, second = pair
            echo = first.removesuffix(".") + "。"
            for disabled in (False, True):
                with self.subTest(disabled=disabled, lang_in=lang_in):
                    def echo_first(rows, source=first, neighbor=second, unchanged=echo):
                        replies = {source: unchanged, neighbor: "海水呈蓝色。"}
                        return json.dumps([{"id": row["id"], "output": replies[row["input"]]} for row in rows])

                    translator, cache = BodyTranslator(2, bad_batch=echo_first), BodyCache()
                    result, text = self.run_pdf(translator, [pair], lang_in=lang_in, body_cache=cache,
                                                disable_same_text_fallback=disabled)
                    self.assertEqual(result.quality["pages"], [1] if disabled else [])
                    self.assertCountEqual(translator.batch_inputs, batches)
                    self.assertEqual(translator.single_inputs, [] if disabled else [first])
                    self.assertEqual([kind for kind, _ in translator.requests],
                                     ["batch"] + ["llm-single"] * int(not disabled) + ["batch"] * int(lang_in == "en"))
                    self.assertIn(first if disabled else "苹果是红色的。", text)
                    self.assertIn("海水呈蓝色。", text)
                    self.assertNotIn(echo, "".join(cache.values.values()))
                    if not disabled:
                        self.assertEqual(self.run_pdf(translator, [pair], lang_in=lang_in, body_cache=cache)[1], text)
                        self.assertEqual(len(translator.requests), len(batches) + 1)
                    elif lang_in == "en":
                        self.assert_cached_sentences(cache, {second: "海水呈蓝色。"})
                    else:
                        self.assertEqual(cache.writes, [])

    def test_single_acronym_is_not_resubmitted_as_untranslated_prose(self):
        for label in ("LIDAR", "LIDAR 99.63%"):
            with self.subTest(label=label):
                translator = BodyTranslator(1)
                _, text = self.run_pdf(translator, [("Apples are red.", label)], disable_same_text_fallback=False)
                self.assertIn(label.replace(" ", ""), "".join(text.split()))
                self.assertEqual([kind for kind, _ in translator.requests], ["batch", "batch"])
                (apple,), (acronym,) = translator.batch_inputs
                self.assertEqual(apple, "Apples are red.")
                self.assertEqual(re.sub(r"<[^>]+>", "", acronym), label)
                self.assertEqual(translator.single_inputs, [])

    def test_failed_echo_repair_replays_source_without_cache_writes(self):
        for plain, disabled, calls in [(False, True, 2), (False, False, 4), (True, False, 2)]:
            with self.subTest(plain=plain, disabled=disabled):
                cache = BodyCache()
                translator = BodyTranslator(0, plain)
                result, text = self.run_pdf(translator, body_cache=cache, disable_same_text_fallback=disabled)
                self.assertLess(text.index("Apples are red."), text.index("Oceans are blue."))
                self.assertEqual(result.quality["outcome"], "untranslated")
                self.assertEqual(len(translator.requests), calls)
                if plain:
                    self.assertCountEqual(translator.plain_inputs, english_pair)
                else:
                    self.assertCountEqual(translator.batch_inputs, [[source] for source in english_pair])
                    self.assertCountEqual(translator.single_inputs, [] if disabled else english_pair)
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
    def test_repeat_cover_keeps_confirmed_authors_out_of_body_requests(self):
        class CoverLayout:
            def handle_document(self, pages, pdf, config, save_debug_image):
                for page in pages:
                    yield page, YoloResult({0: 'title', 1: 'plain text'}, boxes=[
                        YoloBox(xyxy=np.array([15., y - 16., 430., y + 6.]), conf=np.float64(1), cls=int(i > 0))
                        for i, y in enumerate((35, 72, 109, 146, 183))
                    ])

        class Recorder(BodyTranslator):
            def __init__(self, plain):
                super().__init__(0, plain)
                self.body = []

            def translate(self, text, **kwargs):
                self.body.append(text)
                return '翻译后的文章内容'

        title = 'Investigation of single-mode optical fiber structures'
        byline = 'Qian Wang, Gerald Farrell, and Wei Yan'
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            source = Path(directory) / 'cover.pdf'
            with pymupdf.open() as pdf:
                for lines in [
                    [title, 'Qian Wang', 'Gerald Farrell Coastal University', 'W. Yan', 'Study Overview'],
                    [title, byline, 'Abstract We describe the design.', 'Light moves along the fiber.'],
                ]:
                    page = pdf.new_page(width=450, height=215)
                    for i, line in enumerate(lines):
                        page.insert_text((24, 35 + i * 37), line, fontsize=13 if i == 0 else 10)
                pdf.save(source)
            for plain in (False, True):
                with self.subTest(plain=plain):
                    translator = Recorder(plain)
                    result = translate(TranslationConfig(
                        translator, source, 'en', 'zh-CN', CoverLayout(), no_dual=True,
                        output_dir=directory, working_dir=Path(directory) / str(plain), pool_max_workers=1,
                        auto_extract_glossary=False, use_rich_pbar=False, skip_scanned_detection=True,
                        disable_rich_text_translate=True, translate_author_names=False,
                    ))
                    self.assertIn('Study Overview', translator.body)
                    self.assertFalse(any('Wang' in row or 'Yan' in row or 'Farrell' in row for row in translator.body), translator.body)
                    self.assertEqual(result.quality['unresolved'], 0)
                    with pymupdf.open(result.mono_pdf_path) as pdf:
                        self.assertIn('Qian Wang', pdf[0].get_text())
                        self.assertIn('W. Yan', pdf[0].get_text())
                        self.assertIn(byline, pdf[1].get_text())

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
            self.assertEqual(result.quality, {"outcome": "complete" if quoted else "untranslated",
                                              "translated": int(quoted), "unresolved": int(not quoted),
                                              "pages": [] if quoted else [1]})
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


class Wang913ColumnTest(unittest.TestCase):
    original = (0, 1, 2)
    crossed = (1, 2, 0)

    def handle_document(self, pages, pdf, config, save_debug_image):
        for page in pages:
            yield page, YoloResult({0: "plain text"}, boxes=[
                YoloBox(xyxy=np.array(area), conf=np.float64(1), cls=0)
                for area in ([15., 105., 160., 143.], [180., 15., 328., 47.])
            ])

    def setUp(self):
        directory = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(directory.cleanup)
        self.source = Path(directory.name) / "columns.pdf"
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=340, height=180)
            page.insert_text((25, 125), "We compare ", fontsize=10)
            page.insert_text((86, 125), "m=0", fontname="tiit", fontsize=10)
            page.insert_text((107, 125), "with", fontsize=10)
            page.insert_text((190, 35), "m=1", fontname="tiit", fontsize=10)
            page.insert_text((211, 35), "and ", fontsize=10)
            page.insert_text((234, 35), "m=2", fontname="tiit", fontsize=10)
            page.insert_text((255, 35), ". The cell is dry.", fontsize=10)
            font = next(f[0] for f in page.get_fonts() if f[4] == "tiit")
            cmap = pdf.get_new_xref()
            pdf.update_object(cmap, "<<>>")
            pdf.update_stream(cmap, (
                "begincmap\n1 begincodespacerange\n<00> <FF>\nendcodespacerange\n"
                "5 beginbfchar\n<6D> <006D>\n<3D> <E001>\n<30> <0030>\n"
                "<31> <0031>\n<32> <0032>\nendbfchar\nendcmap"
            ).encode())
            pdf.xref_set_key(font, "ToUnicode", f"{cmap} 0 R")
            pdf.save(self.source, no_new_id=True)

    def run_columns(self, cache, *orders):
        def reply(row, attempt):
            if row["layout_label"] == "passage_context":
                return "电池干燥。"
            markers = re.findall(r'<f id="[1-9]\d*">\ufffc</f>', row["input"])
            self.assertEqual(len(markers), 3, row)
            self.assertEqual(len(set(markers)), 3, row)
            first, second, third = (markers[i] for i in orders[attempt - 1])
            return f"我们比较{first}与{second}和{third}的差异。"

        translator = PassageTranslator(reply)
        result = translate(TranslationConfig(
            translator, self.source, "en", "zh-CN", self, no_dual=True, body_cache=cache,
            output_dir=self.source.parent, working_dir=self.source.parent / "work", pool_max_workers=1,
            auto_extract_glossary=False, use_rich_pbar=False, skip_scanned_detection=True, skip_clean=True,
        ))
        with pymupdf.open(result.mono_pdf_path) as pdf:
            left = "".join(pdf[0].get_text(clip=pymupdf.Rect(0, 95, 162, 150)).split())
            right = "".join(pdf[0].get_text(clip=pymupdf.Rect(165, 0, 340, 60)).split())
        return translator, (result.quality, left, right)

    def assert_complete_columns(self, rendered, right_pair):
        quality, left, right = rendered
        self.assertEqual(quality, {"outcome": "complete", "translated": 2, "unresolved": 0, "pages": []})
        self.assertIn("m\ue0010", left)
        self.assertIn(right_pair, right)
        self.assertEqual(left + right, f"我们比较m\ue0010与{right_pair}的差异。电池干燥。")

    def assert_first_sentence_repaired(self, cache, tail_prompt=None):
        translator, rendered = self.run_columns(cache, self.crossed, self.original)
        heads = [p for p in translator.prompts if batch_rows(p)[0]["layout_label"] == "cross_column_sentence"]
        self.assertEqual(len(heads), 2, rendered)
        sentence, = batch_rows(heads[0])
        self.assertEqual(sentence["id"], 0)
        self.assertEqual(batch_rows(heads[1]), [sentence])
        expected = [[sentence], [sentence]]
        if tail_prompt is None:
            tail_prompt, = [p for p in translator.prompts if p not in heads]
            expected.append([{"id": 0, "layout_label": "passage_context", "input": "The cell is dry."}])
        self.assertCountEqual(translator.requests, expected)
        self.assert_complete_columns(rendered, "m\ue0011和m\ue0012")
        self.assertEqual(cache.writes, ["batch", "batch"])
        self.assertEqual(set(cache.values), {("batch", heads[0]), ("batch", tail_prompt)})
        first, second, third = re.findall(r'<f id="[1-9]\d*">\ufffc</f>', sentence["input"])
        self.assertEqual(json.loads(cache.values["batch", heads[0]]), [
            {"id": 0, "output": f"我们比较{first}与{second}和{third}的差异。"}
        ])
        replay, repeated = self.run_columns(cache)
        self.assertEqual(replay.requests, [])
        self.assertEqual(repeated, rendered)
        self.assertEqual(cache.writes, ["batch", "batch"])

    def test_wang913_retries_only_crossed_first_sentence_and_replays_repair(self):
        self.assert_first_sentence_repaired(BodyCache())

    def test_wang913_second_conflict_keeps_source_reports_page_and_reuses_tail(self):
        cache = BodyCache()
        translator, rendered = self.run_columns(cache, self.crossed, self.crossed)
        self.assertEqual(len(translator.requests), 3, rendered)
        heads = [row for row, in translator.requests if row["layout_label"] == "cross_column_sentence"]
        self.assertEqual(len(heads), 2)
        self.assertEqual(heads[0], heads[1])
        self.assertEqual(rendered, (
            {"outcome": "partial", "translated": 0, "unresolved": 2, "pages": [1]},
            "Wecomparem\ue0010with", "m\ue0011andm\ue0012.电池干燥。",
        ))
        self.assertEqual(cache.writes, ["batch"])
        (kind, tail), = cache.values
        self.assertEqual(kind, "batch")
        self.assertEqual(batch_rows(tail), [{"id": 0, "layout_label": "passage_context", "input": "The cell is dry."}])
        self.assertEqual(json.loads(cache.values[kind, tail]), [{"id": 0, "output": "电池干燥。"}])
        self.assert_first_sentence_repaired(cache, tail)

    def test_wang913_accepts_original_and_same_column_order_without_retry(self):
        for order, pair in [(self.original, "m\ue0011和m\ue0012"), ((0, 2, 1), "m\ue0012和m\ue0011")]:
            with self.subTest(order=order):
                cache = BodyCache()
                translator, rendered = self.run_columns(cache, order)
                self.assertCountEqual([row["layout_label"] for row, in translator.requests],
                                      ["cross_column_sentence", "passage_context"])
                self.assert_complete_columns(rendered, pair)
                self.assertEqual(cache.writes, ["batch", "batch"])
