import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import pymupdf
from babeldoc import _rust_il
from test_translation_layout import LocalTranslator
from test_translation_layout import RejectingTranslator
from test_translation_layout import TranslationConfig
from test_translation_layout import WatermarkOutputMode
from test_translation_layout import YoloBox
from test_translation_layout import YoloResult
from test_translation_layout import translate


class BodyLayout:
    def __init__(self, include_reference=False):
        self.include_reference = include_reference

    def handle_document(self, pages, *_):
        for page in pages:
            labels = {0: "plain text"}
            boxes = [YoloBox(xyxy=np.array([15., 20., 3200., 65.]), conf=np.float64(1), cls=0)]
            if self.include_reference:
                labels[1] = "reference_entry:1:0"
                boxes.append(YoloBox(xyxy=np.array([15., 70., 3200., 105.]), conf=np.float64(1), cls=1))
            yield page, YoloResult(labels, boxes=boxes)


class StyleTranslator(LocalTranslator):
    def __init__(self):
        self.inputs = []

    def translate(self, text, **kwargs):
        self.inputs.append(text)
        text = text.replace("Apples are red", "苹果是红色的")
        translated = {"strong": "加粗", "slanted": "斜体", "marked": "标色", "linked": "链接"}
        return re.sub(r"<[^>]+>|\b[a-zA-Z]+\b", lambda word: word[0] if word[0].startswith("<")
                      else translated.get(word[0], "文"), text)


class RejectedMixedBatch(StyleTranslator):
    def __init__(self, rejections, *, code=None, omit_reference=False, reject_prefix=""):
        super().__init__()
        self.rejection = RejectingTranslator(code=code).rejection
        self.rejections = rejections
        self.reject_prefix = reject_prefix
        self.rejected = []
        self.omit_reference = omit_reference
        self.prompts = []
        self.batches = []

    def llm_translate(self, prompt, **kwargs):
        rows = json.loads(prompt.rsplit("## Here is the input:", 1)[1])
        self.prompts.append(prompt)
        self.batches.append(rows)
        if rows[0]["input"].startswith(self.reject_prefix) and len(self.rejected) < self.rejections:
            self.rejected.append(prompt)
            raise self.rejection
        if self.omit_reference and len(rows) > 1:
            rows = rows[:-1]
        return json.dumps([{"id": row["id"], "output": self.translate(row["input"])} for row in rows])


def add_line(pdf, commands, *, accent="hebo", states=None):
    page = pdf.new_page(width=3220, height=110)
    page.insert_text((25, 40), "Body", fontsize=10)
    accent_font = page.insert_font(fontname=accent)
    page.insert_font(fontname="heit")
    resource_id = int(pdf.xref_get_key(page.xref, "Resources")[1].split()[0])
    pdf.xref_set_key(resource_id, "Font/Accent", f"{accent_font} 0 R")
    if states:
        pdf.xref_set_key(resource_id, "ExtGState", states)
    stream = f"BT 25 70 Td /helv 10 Tf {commands} ET"
    pdf.update_stream(page.get_contents()[0], stream.encode("ascii"))
    return page


class TranslationStylesTest(TestCase):
    def setUp(self):
        directory = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(directory.cleanup)
        self.source = Path(directory.name) / "styles.pdf"

    def translate_pdf(self, pdf, *, translator=None, include_reference=False, primary_font_family=None,
                      lang_in="en", partial=False):
        pdf.save(self.source)
        if translator is None:
            translator = StyleTranslator()
        result = translate(TranslationConfig(
            translator, self.source, lang_in, "zh-CN", BodyLayout(include_reference), no_dual=True,
            translate_references=include_reference, primary_font_family=primary_font_family,
            output_dir=self.source.parent, working_dir=self.source.parent / "work",
            watermark_output_mode=WatermarkOutputMode.NoWatermark, pool_max_workers=1,
            auto_extract_glossary=False, use_rich_pbar=False, skip_scanned_detection=True,
            skip_clean=True,
        ))
        if partial:
            self.assertEqual(result.quality, {"outcome": "partial", "translated": 1, "unresolved": 1, "pages": [1]})
        else:
            self.assertEqual(result.quality["outcome"], "complete", translator.inputs)
        output = pymupdf.open(result.mono_pdf_path)
        self.addCleanup(output.close)
        return translator.inputs, output

    def emphasized(self, inputs):
        return [match[1].strip() for text in inputs for match in re.findall(r"<b(\d+)>(.*?)</b\1>", text)]

    def test_same_font_key_uses_the_page_of_each_clause(self):
        with pymupdf.open() as pdf:
            add_line(pdf, "(The first clause has a ) Tj /Accent 10 Tf (strong) Tj /helv 10 Tf ( word and) Tj")
            add_line(pdf, "(the next clause has a ) Tj /Accent 10 Tf (normal) Tj /helv 10 Tf ( word.) Tj", accent="helv")
            inputs, output = self.translate_pdf(pdf)
        self.assertEqual(self.emphasized(inputs), ["strong"])
        self.assertTrue(output[0].search_for("加粗"))

    def translated_emphasis_faces(self, *, primary_font_family=None):
        with pymupdf.open() as pdf:
            add_line(pdf, "(Ordinary text with ) Tj /Accent 10 Tf (strong) Tj "
                     "/helv 10 Tf ( and ) Tj /heit 10 Tf (slanted) Tj /helv 10 Tf ( words.) Tj", accent="hebi")
            inputs, output = self.translate_pdf(pdf, primary_font_family=primary_font_family)
        self.assertEqual(self.emphasized(inputs), ["strong", "slanted"])
        spans = [span for block in output[0].get_text("dict")["blocks"] for line in block["lines"]
                 for span in line["spans"]]
        return {character: span["font"] for span in spans for character in span["text"]}

    def test_bold_italic_retains_weight_when_script_has_only_regular_glyphs(self):
        faces = self.translated_emphasis_faces()
        self.assertIn("Bold", faces["粗"], faces)
        self.assertNotIn("Bold", faces["斜"])
        self.assertNotEqual(faces["文"], faces["斜"])

    def test_explicit_script_family_uses_the_same_face_for_bold_italic_and_italic(self):
        faces = self.translated_emphasis_faces(primary_font_family="script")
        self.assertEqual(faces["粗"], faces["斜"], faces)
        self.assertEqual(faces["文"], faces["斜"], faces)
        self.assertNotIn("Bold", faces["粗"])

    def test_direct_font_dictionaries_retain_bold_and_italic_traits(self):
        with pymupdf.open() as pdf:
            page = add_line(pdf, "(Ordinary text with ) Tj /Accent 10 Tf (strong) Tj "
                            "/helv 10 Tf ( and ) Tj /heit 10 Tf (slanted) Tj /helv 10 Tf ( words.) Tj")
            resources = int(pdf.xref_get_key(page.xref, "Resources")[1].split()[0])
            for key, face in [("helv", "Helvetica"), ("Accent", "Helvetica-Bold"), ("heit", "Helvetica-Oblique")]:
                pdf.xref_set_key(resources, f"Font/{key}", f"<</Type/Font/Subtype/Type1/BaseFont/{face}>>")
            pdf.save(self.source)
        parsed = _rust_il.parse_prepared_pdf(str(self.source), "{}")
        fonts = json.loads(parsed.parser_artifact_json())["fonts"]
        traits = {font["source_key"]: font["style_flags"] for font in fonts}
        self.assertIs(traits["helv"]["bold"], False)
        self.assertIs(traits["Accent"]["bold"], True)
        self.assertIs(traits["heit"]["italic"], True)

    def test_color_size_italic_and_link_survive_in_plain_prose(self):
        with pymupdf.open() as pdf:
            page = add_line(pdf, "0 g (This is ordinary text with ) Tj 1 0 0 rg (marked) Tj "
                            "0 0 0 rg ( and ) Tj /heit 10 Tf (slanted) Tj /helv 10 Tf ( and ) Tj "
                            "/helv 11 Tf (larger) Tj /helv 10 Tf ( and linked text.) Tj")
            page.insert_link({"kind": pymupdf.LINK_URI, "from": page.search_for("linked")[0],
                              "uri": "https://example.org/paper"})
            inputs, output = self.translate_pdf(pdf)
        self.assertEqual(self.emphasized(inputs), ["marked", "slanted", "larger", "linked"])
        page = output[0]
        target = page.search_for("链接")[0]
        self.assertTrue(any(link["uri"] == "https://example.org/paper" and link["from"].intersects(target)
                            for link in page.get_links()))
        colored = [span["text"] for block in page.get_text("dict")["blocks"] for line in block["lines"]
                   for span in line["spans"] if span["color"] == 0xFF0000]
        self.assertEqual("".join(colored).strip(), "标色")

    def test_only_fully_overridden_graphics_state_can_be_removed(self):
        with pymupdf.open() as pdf:
            add_line(pdf, "0 0 0 rg /Normal gs (This is ordinary text with ) Tj "
                     "/Earlier gs 0 0 0 rg /Normal gs (more ordinary text and ) Tj "
                     "/Faded gs 0 0 0 rg /Normal gs (faded) Tj (.) Tj",
                     states="<</Normal <</OP false /op false>> /Earlier <</OP true /op true>> /Faded <</ca 0.4>>>>")
            inputs, _ = self.translate_pdf(pdf)
        self.assertEqual(self.emphasized(inputs), ["faded."])

    def test_large_paragraph_keeps_every_emphasis_pair(self):
        with pymupdf.open() as pdf:
            add_line(pdf, "(Many ) Tj " + " /Accent 10 Tf (strong) Tj /helv 10 Tf ( words ) Tj" * 41 + " (remain.) Tj")
            inputs, _ = self.translate_pdf(pdf)
        self.assertEqual(self.emphasized(inputs), ["strong"] * 41)

    def translate_large_body_and_reference(self, translator, *, lang_in="en", partial=False):
        emphasis = " /Accent 10 Tf (strong) Tj /helv 10 Tf ( words ) Tj"
        with pymupdf.open() as pdf:
            page = add_line(pdf, "(Many ) Tj " + emphasis * 20 + " (remain. More ) Tj " + emphasis * 21 + " (remain.) Tj")
            page.insert_text((25, 90), 'Chen, A. "Apples are red" 2024', fontsize=10)
            inputs, output = self.translate_pdf(pdf, translator=translator, include_reference=True,
                                                lang_in=lang_in, partial=partial)
        self.assertEqual(self.emphasized(inputs), ["strong"] * (21 if partial else 41))
        content = "".join(output[0].get_text().split())
        self.assertEqual(content.count("加粗"), 21 if partial else 41)
        if partial:
            self.assertIn("Many" + "strongwords" * 20 + "remain.", content)
            self.assertEqual(content.count("strong"), 20)
        self.assertEqual(content.count("Chen"), 1)
        self.assertEqual(content.count("2024"), 1)
        self.assertIn('Chen,A."苹果是红色的"2024', content)
        self.assertNotIn("Apples", content)
        self.assertNotIn("<ref-", content)

    def assert_mixed_batch_recovery(self, translator, *, resent, missing_reference=False):
        self.translate_large_body_and_reference(translator, lang_in="auto")
        self.assertEqual(len(translator.rejected), translator.rejections)
        initial = translator.batches[0]
        self.assertEqual([len(self.emphasized([row["input"]])) for row in initial], [20, 21, 0])
        self.assertEqual(initial[-1]["input"], "<ref-part-0><ref-0/>Apples are red<ref-1/></ref-part-0>")
        if resent:
            self.assertEqual(translator.prompts[0], translator.prompts[1])
        repairs = translator.batches[2 if resent else 1:]
        damaged = initial[-1:] if missing_reference else initial
        self.assertCountEqual(repairs, [[{**row, "id": 0}] for row in damaged])

    def test_mixed_batch_http_400_oversized_retries_each_item_separately(self):
        translator = RejectedMixedBatch(1, code="context_length_exceeded")
        self.assert_mixed_batch_recovery(translator, resent=False)

    def test_mixed_batch_http_400_resend_repairs_only_the_missing_reference(self):
        translator = RejectedMixedBatch(1, omit_reference=True)
        self.assert_mixed_batch_recovery(translator, resent=True, missing_reference=True)

    def test_mixed_batch_http_400_repeated_rejection_retries_each_item_separately(self):
        translator = RejectedMixedBatch(2)
        self.assert_mixed_batch_recovery(translator, resent=True)

    def test_independent_http_400_only_retries_the_rejected_sentence(self):
        translator = RejectedMixedBatch(1, reject_prefix="Many ")
        self.translate_large_body_and_reference(translator)
        rejected, = translator.rejected
        self.assertEqual(translator.prompts.count(rejected), 2)
        self.assert_independent_requests(translator, [20, 20, 21, 0])

    def test_independent_oversized_sentence_keeps_the_other_sentence_and_reference(self):
        translator = RejectedMixedBatch(1, code="context_length_exceeded", reject_prefix="Many ")
        self.translate_large_body_and_reference(translator, partial=True)
        rejected, = translator.rejected
        self.assertEqual(translator.prompts.count(rejected), 1)
        self.assert_independent_requests(translator, [20, 21, 0])

    def assert_independent_requests(self, translator, counts):
        self.assertEqual([[row["id"] for row in batch] for batch in translator.batches], [[0]] * len(counts))
        inputs = [row["input"] for (row,) in translator.batches]
        self.assertCountEqual([len(self.emphasized([text])) for text in inputs], counts)
        self.assertEqual(inputs.count("<ref-part-0><ref-0/>Apples are red<ref-1/></ref-part-0>"), 1)

    def test_large_body_and_reference_retry_only_the_damaged_reference(self):
        class ReferenceTranslator(StyleTranslator):
            def __init__(self):
                super().__init__()
                self.batches = []
                self.singles = []

            def llm_translate(self, prompt, rate_limit_params=None, **kwargs):
                if "## Here is the input:" not in prompt:
                    self.singles.append(prompt.rsplit("Now translate the following text:", 1)[1].strip())
                    return super().llm_translate(prompt, rate_limit_params)
                rows = json.loads(prompt.rsplit("## Here is the input:", 1)[1])
                self.batches.append([row["input"] for row in rows])
                response = super().llm_translate(prompt, rate_limit_params)
                attempts = sum(any("<ref-0/>" in text for text in batch) for batch in self.batches)
                return response.replace("<ref-0/>", "") if attempts == 1 else response

        translator = ReferenceTranslator()
        self.translate_large_body_and_reference(translator, lang_in="auto")
        first, retry = translator.batches
        self.assertEqual(translator.singles, [])
        self.assertEqual([len(self.emphasized([text])) for text in first], [20, 21, 0])
        self.assertEqual(retry, first[-1:])
        self.assertEqual(retry[0], "<ref-part-0><ref-0/>Apples are red<ref-1/></ref-part-0>")
        self.source = self.source.with_name("independent.pdf")
        independent = ReferenceTranslator()
        self.translate_large_body_and_reference(independent)
        self.assertEqual([len(batch) for batch in independent.batches], [1, 1, 1])
        self.assertCountEqual([text for (text,) in independent.batches], first)
        self.assertEqual(independent.singles, retry)

    def test_form_overrides_its_page_and_only_inherits_current_fonts(self):
        with pymupdf.open() as pdf, pymupdf.open() as form:
            previous = add_line(pdf, "(The previous page.) Tj")
            previous.insert_font(fontname="cour")
            page = add_line(pdf, "(This page.) Tj", accent="helv")
            page.insert_font(fontname="tiro")
            add_line(form, "(The form contains a ) Tj /Accent 10 Tf (slanted) Tj /helv 10 Tf ( word.) Tj", accent="heit")
            page.show_pdf_page(page.rect, form, 0)
            pdf.save(self.source)
        parsed = _rust_il.parse_prepared_pdf(str(self.source), "{}")
        document = json.loads(parsed.parser_artifact_json())
        page = document["pages"][1]
        resources = {document["fonts"][index]["source_key"]: document["fonts"][index]
                     for index in page["xobjects"][-1]["fonts"]}
        self.assertNotIn("cour", resources)
        self.assertIn("tiro", resources)
        self.assertTrue(resources["Accent"]["style_flags"]["italic"])
