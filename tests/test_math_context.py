import json
import re
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pymupdf
import pytest
from babeldoc.docvision.base_doclayout import YoloBox, YoloResult
from babeldoc.format.pdf.high_level import translate
from babeldoc.format.pdf.translation_config import TranslationConfig
from babeldoc.progress_monitor import ProgressMonitor
from test_translation_layout import PassageTranslator


def equation_numbers(text):
    return re.findall(r'<f id="[1-9][0-9]*">(\([0-9]+\))</f>', text)


class EquationLayout:
    def __init__(self):
        self.pages = 0

    def handle_document(self, pages, pdf, config, save_debug_image):
        for page in pages:
            self.pages += 1
            yield page, YoloResult(
                {0: 'plain text', 1: 'isolate_formula'},
                boxes=[YoloBox(xyxy=np.array(area), conf=np.float64(1), cls=kind)
                       for kind, area in enumerate(([20., 25., 325., 45.], [20., 75., 325., 100.]))],
            )


def translate_equation_pages(*, pages=None, linked=False):
    def translate_sentence(row, request_count):
        return row['input'].replace('Using Equation', '利用方程').replace(', we obtain the solution.', '，可得解。')

    layout = EquationLayout()
    translator = PassageTranslator(translate_sentence)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        source = Path(directory) / 'equations.pdf'
        with pymupdf.open() as pdf:
            for reference, equation, label in [('7', 'W = hP', '3'), ('3', 'Q = kR', '7')]:
                page = pdf.new_page(width=340, height=180)
                page.insert_text((25, 40), f'Using Equation ({reference}), we obtain the solution.', fontsize=10)
                page.insert_text((95, 90), equation, fontsize=10)
                page.insert_text((280, 90), f'({label})', fontsize=10)
            if linked:
                page = pdf.new_page(width=340, height=180)
                page.insert_text((95, 90), 'J = mK', fontsize=10)
                page.insert_text((280, 90), '(7)', fontsize=10)
                page = pdf[0]
                page.insert_link({'kind': pymupdf.LINK_GOTO, 'from': page.search_for('(7)')[0],
                                  'page': 2, 'to': pymupdf.Point(282, 84)})
            pdf.save(source)
        result = translate(TranslationConfig(
            translator, source, 'en', 'zh-CN', layout, no_dual=True, pages=pages,
            output_dir=directory, working_dir=Path(directory) / 'work', pool_max_workers=1,
            auto_extract_glossary=False, use_rich_pbar=False, skip_scanned_detection=True,
            split_strategy=TranslationConfig.create_max_pages_per_part_split_strategy(1),
        ))
        with pymupdf.open(result.mono_pdf_path) as pdf:
            output = [page.get_text() for page in pdf]
        assert result.quality['outcome'] == 'complete'
    return [row for request in translator.requests for row in request], output, layout.pages


def test_split_progress_accumulates_analysis_before_translation():
    monitor = ProgressMonitor([('analysis', 1), ('translation', 3)])
    parts = [monitor.create_part_monitor(index, 2) for index in range(2)]
    progress = []
    for phase in ('analysis', 'translation'):
        for part in parts:
            stage = part.stage_start(phase, 1)
            stage.advance()
            progress.append(part.calculate_current_progress())
    assert progress == [12.5, 25.0, 62.5, 100.0]


def test_split_parts_send_references_and_keep_display_equations_local():
    rows, output, page_count = translate_equation_pages()
    assert len(rows) == page_count == 2
    for row, label in zip(rows, ['(7)', '(3)'], strict=True):
        assert equation_numbers(row['input']) == [label]
        assert 'math_context' not in row
        assert 'Q=kR' not in str(row).replace(' ', '')
        assert 'W=hP' not in str(row).replace(' ', '')
    assert 'W=hP' in ''.join(output[0].split())
    assert 'Q=kR' in ''.join(output[1].split())


def test_unselected_destination_keeps_number_without_unrelated_expression():
    rows, output, page_count = translate_equation_pages(pages='1')
    assert len(rows) == page_count == 1
    assert equation_numbers(rows[0]['input']) == ['(7)']
    assert 'equations' not in rows[0].get('math_context', {})
    assert 'Q=kR' in ''.join(output[1].split())


def test_linked_duplicate_label_keeps_both_displays_local():
    rows, output, page_count = translate_equation_pages(linked=True)
    assert len(output) == page_count == 3
    assert equation_numbers(rows[0]['input']) == ['(7)']
    assert all('math_context' not in row for row in rows)
    assert 'J=mK(7)' in ''.join(output[2].split())
    assert 'Q=kR(7)' in ''.join(output[1].split())


@pytest.mark.parametrize('code', ['E001', 'FFFD'])
def test_mixed_inline_glyphs_replay_without_sending_private_codes(tmp_path, code):
    source = tmp_path / 'mixed.pdf'
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=340, height=180)
        page.insert_text((25, 40), 'Measure ', fontsize=10)
        page.insert_text((67, 40), 'm=0', fontname='tiit', fontsize=10)
        page.insert_text((88, 40), 'before the experiment.', fontsize=10)
        page.insert_text((110, 90), 'Y = X', fontsize=10)
        page.insert_text((280, 90), '(1)', fontsize=10)
        font = next(f[0] for f in page.get_fonts() if f[4] == 'tiit')
        cmap = pdf.get_new_xref()
        pdf.update_object(cmap, '<<>>')
        pdf.update_stream(cmap, (
            'begincmap\n1 begincodespacerange\n<00> <FF>\nendcodespacerange\n'
            f'3 beginbfchar\n<6D> <006D>\n<3D> <{code}>\n<30> <0030>\nendbfchar\nendcmap'
        ).encode())
        pdf.xref_set_key(font, 'ToUnicode', f'{cmap} 0 R')
        pdf.save(source)

    def translate_sentence(row, _):
        return row['input'].replace('Measure', '测量').replace('before the experiment.', '后进行实验。')

    translator = PassageTranslator(translate_sentence)
    result = translate(TranslationConfig(
        translator, source, 'en', 'zh-CN', EquationLayout(), no_dual=True,
        output_dir=tmp_path, working_dir=tmp_path / 'work', pool_max_workers=1,
        auto_extract_glossary=False, use_rich_pbar=False, skip_scanned_detection=True,
    ))
    with pymupdf.open(source) as original, pymupdf.open(result.mono_pdf_path) as output:
        def formula(page):
            return [ch for span in page.get_texttrace() if span['font'] == 'Times-Italic' for ch in span['chars']]

        before, after = formula(original[0]), formula(output[0])
        assert len(after) == 3
        assert [ch[:2] for ch in after] == [ch[:2] for ch in before]
        if code == 'E001':
            (row,), = translator.requests
            assert re.fullmatch(r'Measure\s*<f id="[1-9][0-9]*">\ufffc</f>\s*before the experiment\.', row['input'])
            assert result.quality == {'outcome': 'complete', 'translated': 1, 'unresolved': 0, 'pages': []}
            assert output[0].search_for('测量')[0].x1 <= after[0][3][0] < before[0][3][0]
            assert after[-1][3][2] <= output[0].search_for('后进行实验')[0].x0
        else:
            assert not translator.requests
            assert result.quality['unresolved'] == 1 and result.quality['pages'] == [1]
            assert output[0].search_for('before the experiment.')


@pytest.mark.parametrize('offset, affected', [(0.25, True), (18, False)])
def test_missing_relation_overlay_preserves_only_the_affected_paragraph(tmp_path, offset, affected):
    from test_translation_layout import FixedLayout

    source = tmp_path / 'missing-overlay.pdf'
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=340, height=180)
        page.insert_text((25, 40), 'Measure m', fontsize=10)
        page.insert_text((80 - offset, 40), 'X', fontname='cour', fontsize=10)
        mark = page.get_contents()[-1]
        pdf.update_stream(mark, pdf.xref_stream(mark).replace(b'<58>', b'<01>'))
        font = next(f[0] for f in page.get_fonts() if f[4] == 'cour')
        pdf.update_object(font, '<< /Type /Font /Subtype /Type1 /BaseFont /TestSymbols '
                          '/FirstChar 1 /LastChar 1 /Widths [0] /Encoding << /Differences [1 /missingOverlay] >> >>')
        page.insert_text((80, 40), '= 0 before the experiment.', fontsize=10)
        page.insert_text((25, 90), 'Record the result.', fontsize=10)
        pdf.save(source)

    def translate_sentence(row, _):
        return (row['input'].replace('Measure', '测量').replace('before the experiment.', '后进行实验。')
                .replace('Record the result.', '记录结果。'))

    translator = PassageTranslator(translate_sentence)
    result = translate(TranslationConfig(
        translator, source, 'en', 'zh-CN', FixedLayout(), no_dual=True,
        output_dir=tmp_path, working_dir=tmp_path / 'work', pool_max_workers=1,
        auto_extract_glossary=False, use_rich_pbar=False, skip_scanned_detection=True,
    ))
    assert result.quality == {
        'outcome': 'partial' if affected else 'complete', 'translated': 1 if affected else 2,
        'unresolved': int(affected), 'pages': [1] if affected else [],
    }
    assert any('Measure' in row['input'] for batch in translator.requests for row in batch) != affected
    with pymupdf.open(result.mono_pdf_path) as pdf:
        assert pdf[0].search_for('记录结果')
        assert pdf[0].search_for('before the experiment.' if affected else '测量')


def test_inline_stencils_reflow_as_one_formula_and_display_stays_in_place(tmp_path):
    source = tmp_path / 'stencils.pdf'
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=340, height=180)
        mask = pdf.get_new_xref()
        pdf.update_object(mask, '<< /Type /XObject /Subtype /Image /Width 8 /Height 8 '
                                '/BitsPerComponent 1 /ImageMask true >>')
        pdf.update_stream(mask, b'\x0f' * 8)
        resources = int(pdf.xref_get_key(page.xref, 'Resources')[1].split()[0])
        pdf.xref_set_key(resources, 'XObject', f'<< /TestMask {mask} 0 R >>')

        def draw_mask(x, y):
            page.insert_text((x, y), 'x')
            pdf.update_stream(page.get_contents()[-1],
                              f'q 9 0 0 7 {x} {180 - y} cm /TestMask Do Q'.encode())

        page.insert_text((25, 40), 'Compare', fontsize=10)
        draw_mask(70, 40)
        page.draw_line((70, 32), (91, 32), width=0.4)
        draw_mask(82, 40)
        page.insert_text((96, 40), 'with the measured power.', fontsize=10)
        page.insert_text((115, 40), 'HIDDEN_EQUATION', fontsize=10)
        hidden = page.get_contents()[-1]
        pdf.update_stream(hidden, b'q 0 0 20 20 re W n\n' + pdf.xref_stream(hidden) + b'\nQ')
        draw_mask(135, 90)
        page.insert_text((280, 90), '(8)', fontsize=10)
        pdf.save(source)

    # The two masks and their overbar are one inline object. Only its marker
    # travels with the prose. The clipped copy and the display stay local.
    def translate_sentence(row, _):
        return row['input'].replace('Compare', '比较').replace('with the measured power.', '与实测功率。')

    translator = PassageTranslator(translate_sentence)
    result = translate(TranslationConfig(
        translator, source, 'en', 'zh-CN', EquationLayout(), no_dual=True,
        output_dir=tmp_path, working_dir=tmp_path / 'work', pool_max_workers=1,
        auto_extract_glossary=False, use_rich_pbar=False, skip_scanned_detection=True,
    ))
    (row,), = translator.requests
    assert re.fullmatch(r'Compare\s*<f id="[1-9][0-9]*">\ufffc</f>\s*with the measured power\.', row['input'])
    assert all(value not in str(row) for value in ('HIDDEN_EQUATION', 'formula image', '(8)', '<eq'))
    assert result.quality == {'outcome': 'complete', 'translated': 1, 'unresolved': 0, 'pages': []}
    with pymupdf.open(source) as original, pymupdf.open(result.mono_pdf_path) as pdf:
        page = pdf[0]
        assert ''.join(page.get_text().split()) == '比较与实测功率。(8)'
        assert tuple(page.search_for('(8)')[0]) == pytest.approx(tuple(original[0].search_for('(8)')[0]), abs=0.1)
        images = page.get_image_info(hashes=True)
        assert [image['digest'] for image in images] == [i['digest'] for i in original[0].get_image_info(hashes=True)]
        inline, second, display = sorted((pymupdf.Rect(i['bbox']) for i in images), key=lambda r: (r.y0, r.x0))
        assert tuple(display) == pytest.approx((135, 83, 144, 90), abs=0.01)
        assert page.search_for('比较')[0].x1 <= inline.x0 < second.x1 <= page.search_for('与实测功率')[0].x0
        # The translated lead-in is shorter. Both masks and the overbar must
        # move together, retaining their original proportions at any scale.
        assert inline.x0 < 70
        scale = inline.width / 9
        assert inline.height == pytest.approx(7 * scale, abs=0.01)
        assert tuple(second) == pytest.approx(
            (inline.x0 + 12 * scale, inline.y0, inline.x1 + 12 * scale, inline.y1), abs=0.01,
        )
        bar, = [line['rect'] for line in page.get_drawings() if line['rect'].height == 0]
        assert tuple(bar) == pytest.approx((inline.x0, inline.y0 - scale, second.x1, inline.y0 - scale), abs=0.01)


@pytest.mark.parametrize('cross_page', [False, True])
def test_graphic_inline_objects_follow_a_reordered_clause_on_the_same_page(tmp_path, cross_page):
    from test_translation_layout import BodyCache

    class Columns:
        def handle_document(self, pages, pdf, config, save_debug_image):
            for page in pages:
                areas = ([15., 105., 160., 143.], [180., 15., 328., 47.])
                if cross_page:
                    areas = areas[page.page_number:page.page_number + 1]
                yield page, YoloResult({0: 'plain text'}, boxes=[
                    YoloBox(xyxy=np.array(area), conf=np.float64(1), cls=0) for area in areas
                ])

    source = tmp_path / 'graphic-columns.pdf'
    with pymupdf.open() as pdf:
        first = pdf.new_page(width=340, height=180)
        if cross_page:
            pdf.new_page(width=340, height=180)
        masks = []
        for pattern in (b'\x0f' * 8, b'\x55' * 8, b'\x33' * 8):
            mask = pdf.get_new_xref()
            pdf.update_object(mask, '<< /Type /XObject /Subtype /Image /Width 8 /Height 8 '
                                    '/BitsPerComponent 1 /ImageMask true >>')
            pdf.update_stream(mask, pattern)
            masks.append(mask)
        for page in pdf:
            resources = int(pdf.xref_get_key(page.xref, 'Resources')[1].split()[0])
            pdf.xref_set_key(resources, 'XObject', '<< ' + ' '.join(
                f'/Sample{index} {mask} 0 R' for index, mask in enumerate(masks)
            ) + ' >>')

        def draw_mask(page, index, x, y):
            page.insert_text((x, y), 'x')
            pdf.update_stream(page.get_contents()[-1],
                              f'q 9 0 0 7 {x} {180 - y} cm /Sample{index} Do Q'.encode())

        first = pdf[0]
        first.insert_text((25, 125), 'We compare ', fontsize=10)
        draw_mask(first, 0, 86, 125)
        first.insert_text((101, 125), 'with', fontsize=10)
        last = pdf[-1]
        draw_mask(last, 1, 190, 35)
        last.insert_text((205, 35), 'and', fontsize=10)
        draw_mask(last, 2, 234, 35)
        last.insert_text((249, 35), '. The cell is dry.', fontsize=10)
        pdf.save(source)

    def translate_sentence(row, _):
        if row['layout_label'] == 'passage_context':
            return '电池干燥。'
        markers = re.findall(r'<f id="[1-9]\d*">\ufffc</f>', row['input'])
        assert len(markers) == len(set(markers)) == 3
        return f'我们比较{markers[1]}和{markers[2]}与{markers[0]}的差异。'

    translator, cache = PassageTranslator(translate_sentence), BodyCache()
    for _ in range(2 if not cross_page else 1):
        result = translate(TranslationConfig(
            translator, source, 'en', 'zh-CN', Columns(), no_dual=True, body_cache=cache,
            output_dir=tmp_path, working_dir=tmp_path / 'work', pool_max_workers=1,
            auto_extract_glossary=False, use_rich_pbar=False, skip_scanned_detection=True, skip_clean=True,
        ))
        assert result.quality == {
            'outcome': 'partial' if cross_page else 'complete',
            'translated': 0 if cross_page else 2, 'unresolved': 2 if cross_page else 0,
            'pages': [1, 2] if cross_page else [],
        }
        with pymupdf.open(source) as original, pymupdf.open(result.mono_pdf_path) as output:
            before = [image['digest'] for page in original for image in page.get_image_info(hashes=True)]
            after = [image['digest'] for page in output for image in page.get_image_info(hashes=True)]
            assert sorted(after) == sorted(before)
            text = ''.join(''.join(page.get_text().split()) for page in output)
            assert text == ('Wecomparewithand.电池干燥。' if cross_page else '我们比较和与的差异。电池干燥。')
            if not cross_page:
                areas = sorted((pymupdf.Rect(image['bbox']) for image in output[0].get_image_info()), key=lambda box: (box.y0, box.x0))
                assert len(areas) == 3
                assert all(abs(area.width / area.height - 9 / 7) < 0.01 for area in areas)
    assert len(translator.requests) == (3 if cross_page else 2)
    assert cache.writes == (['batch'] if cross_page else ['batch', 'batch'])


@pytest.mark.parametrize('artwork', ['stencil', 'vector'])
def test_ambiguous_inline_artwork_preserves_only_its_paragraph(tmp_path, caplog, artwork):
    class BodyLayout:
        def handle_document(self, pages, pdf, config, save_debug_image):
            for page in pages:
                yield page, YoloResult({0: 'plain text'}, boxes=[
                    YoloBox(xyxy=np.array(area), conf=np.float64(1), cls=0)
                    for area in ([20., 25., 300., 45.], [20., 75., 300., 100.])
                ])

    source = tmp_path / 'unbound-artwork.pdf'
    left, right = 'Compare the', 'with a reference signal.'
    control = 'The sample is stable.'
    mask_x = 25 + pymupdf.get_text_length(left, fontsize=10) + 4
    vector = pymupdf.Rect(mask_x + 2.5, 34, mask_x + 6.5, 38)
    picture = pymupdf.Rect(302, 115, 322, 135)
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=340, height=180)
        page.insert_text((25, 40), left, fontsize=10)
        page.insert_text((mask_x + 13, 40), right, fontsize=10)
        page.insert_text((25, 90), control, fontsize=10)
        # The paint order cannot tie this artwork to either side of the gap.
        if artwork == 'stencil':
            mask = pdf.get_new_xref()
            pdf.update_object(mask, '<< /Type /XObject /Subtype /Image /Width 8 /Height 8 '
                                    '/BitsPerComponent 1 /ImageMask true >>')
            pdf.update_stream(mask, b'\x0f' * 8)
            resources = int(pdf.xref_get_key(page.xref, 'Resources')[1].split()[0])
            pdf.xref_set_key(resources, 'XObject', f'<< /TestMask {mask} 0 R >>')
            page.insert_text((mask_x, 40), 'x')
            pdf.update_stream(page.get_contents()[-1],
                              f'q 9 0 0 7 {mask_x} 140 cm /TestMask Do Q'.encode())
        else:
            page.draw_rect(vector, color=None, fill=(0, 0, 0))
        pixmap = pymupdf.Pixmap(pymupdf.csRGB, 1, 1, b'\x20\x90\x50', False)
        page.insert_image(picture, pixmap=pixmap)
        pdf.save(source)

    translator = PassageTranslator(lambda row, attempt: '样品保持稳定。')
    result = translate(TranslationConfig(
        translator, source, 'en', 'zh-CN', BodyLayout(), no_dual=True,
        output_dir=tmp_path, working_dir=tmp_path / 'work', pool_max_workers=1,
        auto_extract_glossary=False, use_rich_pbar=False, skip_scanned_detection=True,
    ))
    assert [row['input'] for request in translator.requests for row in request] == [control]
    assert result.quality['translated'] == 1 and result.quality['unresolved'] == 1
    assert result.quality['pages'] == [1]
    assert 'ambiguous_inline_artwork' in caplog.text
    with pymupdf.open(source) as original, pymupdf.open(result.mono_pdf_path) as output:
        assert '样品保持稳定。' in output[0].get_text()
        for words in (left, right):
            assert tuple(output[0].search_for(words)[0]) == pytest.approx(
                tuple(original[0].search_for(words)[0]), abs=0.1,
            )
        actual = sorted(image['bbox'] for image in output[0].get_image_info())
        expected = sorted(image['bbox'] for image in original[0].get_image_info())
        assert len(actual) == len(expected) == (2 if artwork == 'stencil' else 1)
        for image, source_image in zip(actual, expected, strict=True):
            assert image == pytest.approx(source_image, abs=0.01)
        if artwork == 'vector':
            assert any(tuple(drawing['rect']) == pytest.approx(tuple(vector), abs=0.01)
                       for drawing in output[0].get_drawings())


def test_terms_and_body_share_inline_values_but_never_send_display_prose():
    from test_translation_layout import BodyQualityTest, LocalTranslator

    class Recorder(LocalTranslator):
        def __init__(self):
            self.prompts = []

        def llm_translate(self, prompt, **options):
            self.prompts.append(prompt)
            if 'Input Text:' in prompt:
                self.terms = prompt.split('Input Text:')[1].split('```')[1].strip()
                return '[]'
            return super().llm_translate(prompt, **options)

        def translate(self, text, **options):
            self.body = text
            return text.replace('The ratio is', '比率为').replace('according to Equation', '根据方程')

    translator = Recorder()
    sheets = [('The ratio is 0.9808 according to Equation (7).', 'Q = kR for positive currents'.ljust(50) + '(7)')]
    result, text = BodyQualityTest().run_pdf(translator, sheets, layout=EquationLayout(), auto_extract_glossary=True)
    assert result.quality['unresolved'] == 0
    assert translator.terms == translator.body
    assert all('<eq' not in prompt for prompt in translator.prompts)
    values = re.fullmatch(r'The ratio is <f id="([1-9][0-9]*)">0\.9808</f> according to Equation '
                          r'<f id="([1-9][0-9]*)">\(7\)</f>\.', translator.body)
    assert values and values[1] != values[2]
    assert all('positive currents' not in prompt and 'Q=kR' not in ''.join(prompt.split()) for prompt in translator.prompts)
    assert 'Q=kRforpositivecurrents(7)' in ''.join(text.split())


def translate_adjacent_displays(tmp_path, sheets, **options):
    class DisplayLayout:
        def __init__(self):
            self.sheets = iter(sheets)

        def handle_document(self, pages, pdf, config, save_debug_image):
            for page in pages:
                boxes = []
                for line, text, label in next(self.sheets):
                    left = 88. if label else 25.
                    right = 310. if label else min(325., left + max(22., len(text) * 5.))
                    boxes.append(YoloBox(
                        xyxy=np.array([left, line - 12., right, line + 4.]),
                        conf=np.float64(1),
                        cls=int(bool(label)),
                    ))
                yield page, YoloResult({0: 'plain text', 1: 'isolate_formula'}, boxes=boxes)

    source = tmp_path / 'adjacent.pdf'
    with pymupdf.open() as pdf:
        for sheet in sheets:
            page = pdf.new_page(width=340, height=180)
            for line, text, label in sheet:
                page.insert_text((88 if label else 25, line), text, fontsize=10)
                if label:
                    page.insert_text((280, line), label, fontsize=10)
        pdf.save(source)

    class Recorder(PassageTranslator):
        def llm_translate(self, prompt, **kwargs):
            prompts.append(prompt)
            return super().llm_translate(prompt, **kwargs)

    prompts = []
    replies = {
        'where the power is fixed.': '其中功率保持恒定。',
        'where the coefficients are constant.': '其中系数恒定。',
        'The expressions are as follows:': '各式如下。',
        'The experiment ends here.': '计算结果。',
    }
    translator = Recorder(lambda row, _: replies.get(row['input'], '可得'))
    result = translate(TranslationConfig(
        translator, source, 'en', 'zh-CN', DisplayLayout(), no_dual=True,
        output_dir=tmp_path, working_dir=tmp_path / 'work', pool_max_workers=1,
        auto_extract_glossary=False, use_rich_pbar=False, skip_scanned_detection=True, **options,
    ))
    assert result.quality['unresolved'] == 0
    rows = [row for request in translator.requests for row in request]
    assert all('math_context' not in row for row in rows)
    assert all('<eq' not in prompt for prompt in prompts)
    for request in translator.requests:
        assert len({row['id'] for row in request}) == len(request)
    for sheet in sheets:
        for _, expression, label in sheet:
            if label:
                assert expression.replace(' ', '') not in ''.join(prompts).replace(' ', '')
                assert label not in ''.join(prompts)
    return [row['input'] for row in rows]


@pytest.mark.parametrize('invented', ['<eq/>', '<eq />'])
def test_invented_display_marker_is_retried_without_requesting_one(invented):
    from test_translation_layout import BodyQualityTest, LocalTranslator

    class Recorder(LocalTranslator):
        def __init__(self):
            self.prompts = []

        def llm_translate(self, prompt, **kwargs):
            self.prompts.append(prompt)
            return super().llm_translate(prompt, **kwargs)

        def translate(self, text, **kwargs):
            return '校正响应为' + (invented if len(self.prompts) == 1 else '')

    translator = Recorder()
    result, text = BodyQualityTest().run_pdf(
        translator, [('The corrected response is given by:', 'Q = kR')], layout=EquationLayout(),
    )
    assert result.quality['outcome'] == 'complete'
    assert len(translator.prompts) == 2
    assert all('<eq' not in p and 'Q=kR' not in ''.join(p.split()) for p in translator.prompts)
    assert ''.join(text.split()) == '校正响应为Q=kR'


def test_page_final_introduction_reaches_the_first_display_in_the_next_part(tmp_path):
    introduction = 'The corrected response is given by:'
    sheets = [[(150, introduction, '')], [(35, 'Q = kR', '(8)'), (68, 'The experiment ends here.', '')]]
    split = TranslationConfig.create_max_pages_per_part_split_strategy(1)
    rows = translate_adjacent_displays(tmp_path, sheets, split_strategy=split)
    assert introduction in rows
    assert 'The experiment ends here.' in rows


def test_cross_page_condition_can_move_ahead_of_its_main_clause():
    from test_translation_layout import BodyQualityTest

    replies = {
        'First check the sensor.': '先检查传感器。',
        'The signal increases when the temperature rises.': '温度升高时，信号增强。',
        'Turn off the laser.': '关闭激光器。',
    }
    translator = PassageTranslator(lambda row, _: replies[row['input']])
    result, text = BodyQualityTest().run_pdf(translator, [
        ('First check the sensor. The signal increases',),
        ('when the temperature rises. Turn off the laser.',),
    ], page_separator='\f')
    assert [len(batch) for batch in translator.requests] == [1, 1, 1]
    rows = {row['input']: row for (row,) in translator.requests}
    assert rows.keys() == replies.keys()
    assert rows['The signal increases when the temperature rises.']['layout_label'] == 'cross_page_sentence'
    assert all(row['id'] == 0 for row in rows.values())
    assert result.quality['outcome'] == 'complete'
    first, second = (''.join(page.split()) for page in text.split('\f'))
    assert first + second == ''.join(replies.values())
    assert first.startswith('先检查传感器。温度升高时，')
    assert second.endswith('信号增强。关闭激光器。')


@pytest.mark.parametrize('display', [False, True], ids=['prose', 'before-display'])
def test_cross_page_inline_values_can_change_pages_in_a_reordered_clause(display):
    from test_translation_layout import BodyQualityTest

    def reply(row, _):
        first, second = re.findall(r'<f id="\d+">[^<>]+</f>', row['input'])
        return f'实验中波长变为 {second}，原值为 {first}' + ('，可得' if display else '。')

    translator = PassageTranslator(reply)
    tail = ('900 nm in this experiment, giving:', 'W = hP') if display else ('900 nm in this experiment.',)
    result, text = BodyQualityTest().run_pdf(translator, [
        ('The wavelength changes from 400 nm to',), tail,
    ], layout=EquationLayout() if display else None, page_separator='\f')
    assert result.quality['outcome'] == 'complete', translator.requests
    (row,), = translator.requests
    assert row['layout_label'] == 'cross_page_sentence'
    assert '<eq' not in row['input'] and 'W=hP' not in row['input'].replace(' ', '')
    first, second = (''.join(page.split()) for page in text.split('\f'))
    assert first and second
    assert first + second == '实验中波长变为900nm，原值为400nm' + ('，可得W=hP' if display else '。')
    if display:
        assert 'W=hP' in second


@pytest.mark.parametrize('introduction', [
    'Then, the distance between the two processes is obtained as',
    'We fine-tune the model to minimize the loss',
])
def test_page_end_display_anchors_its_next_page_explanation(tmp_path, introduction):
    explanation = 'where the power is fixed.'
    rows = translate_adjacent_displays(tmp_path, [
        [(112, introduction, ''), (138, 'V = hP,', '(7)')],
        [(34, explanation, ''), (66, 'The experiment ends here.', '')],
    ])
    assert rows.count(introduction) == rows.count(explanation) == 1
    with pymupdf.open(next(tmp_path.glob('*mono.pdf'))) as pdf:
        assert ''.join(pdf[0].get_text().split()) == '可得V=hP,(7)'
        assert ''.join(pdf[1].get_text().split()) == '其中功率保持恒定。计算结果。'


def test_page_opening_equation_separates_prose_without_a_where_keyword(tmp_path):
    before, after = 'For this model we minimize the loss', 'with a fixed coefficient.'
    rows = translate_adjacent_displays(tmp_path, [
        [(145, before, '')], [(30, 'Y = aX', '(2)'), (62, after, '')],
    ])
    assert rows == [before, after]


def test_selected_page_with_styled_heading_and_final_display_is_self_contained(tmp_path):
    from test_translation_layout import LocalTranslator

    class Recorder(LocalTranslator):
        def llm_translate(self, prompt, **kwargs):
            assert '<eq' not in prompt
            if 'Input Text:' in prompt:
                self.terms = prompt.split('Input Text:')[1].split('```')[1].strip()
                return '[]'
            return super().llm_translate(prompt, **kwargs)

        def translate(self, text, **kwargs):
            self.body = text
            return text.replace('Sensor response.', '传感器响应。').replace('The output is given by', '输出为')

    source = tmp_path / 'selection.pdf'
    with pymupdf.open() as pdf:
        pdf.new_page(width=340, height=180).insert_text((25, 40), 'Earlier material.')
        page = pdf.new_page(width=340, height=180)
        end = 25 + pymupdf.get_text_length('Sensor response. ', fontname='hebo', fontsize=10)
        page.insert_text((25, 40), 'Sensor response. ', fontname='hebo', fontsize=10)
        page.insert_text((end, 40), 'The output is given by', fontsize=10)
        page.insert_text((95, 90), 'V = hP', fontsize=10)
        pdf.new_page(width=340, height=180).insert_text((25, 40), 'Later material.')
        pdf.save(source)
    translator = Recorder()
    result = translate(TranslationConfig(
        translator, source, 'en', 'zh-CN', EquationLayout(), no_dual=True, pages='2',
        output_dir=tmp_path, working_dir=tmp_path / 'work', pool_max_workers=1,
        auto_extract_glossary=True, use_rich_pbar=False, skip_scanned_detection=True,
        only_include_translated_page=True,
    ))
    for phrase in ('Sensor response.', 'The output is given by'):
        assert phrase in translator.terms and phrase in translator.body
    with pymupdf.open(result.mono_pdf_path) as pdf:
        assert ''.join(pdf[0].get_text().split()) == '传感器响应。输出为V=hP'


def test_finished_sentence_above_display_does_not_gain_a_marker(tmp_path):
    complete = 'The measurement is complete.'
    rows = translate_adjacent_displays(tmp_path, [[
        (36, complete, ''), (62, 'V = hP,', '(7)'), (88, 'The experiment ends here.', ''),
    ]])
    assert rows == [complete, 'The experiment ends here.']


def test_short_introduction_stays_separate_from_the_explanation(tmp_path):
    rows = translate_adjacent_displays(tmp_path, [[
        (26, 'The response depends on two coefficients.', ''),
        (50, 'Then,', ''), (74, 'V = hP', '(4)'), (98, 'where the coefficients are constant.', ''),
    ]])
    assert 'Then,' in rows and 'where the coefficients are constant.' in rows


def test_single_display_keeps_independent_explanation_below_equation(tmp_path):
    introduction = 'Using the measured response and the initial conditions, we obtain:'
    explanation = 'where the power is fixed.'
    rows = translate_adjacent_displays(tmp_path, [[
        (40, introduction, ''), (71, 'V = hP,', '(7)'), (102, explanation, ''),
    ]])
    assert rows == [introduction, explanation]

    with pymupdf.open(next(tmp_path.glob('*mono.pdf'))) as pdf:
        page = pdf[0]
        equation, = page.search_for('V = hP,')
        number, = page.search_for('(7)')
        assert equation.y0 < number.y1 and number.y0 < equation.y1
        above = page.get_text(clip=(0, 0, page.rect.width, equation.y0))
        below = page.get_text(clip=(0, equation.y1, page.rect.width, page.rect.height))
        assert (above.strip(), below.strip()) == ('可得', '其中功率保持恒定。')
        assert '<eq/>' not in page.get_text()


def test_consecutive_displays_keep_the_introduction_and_explanation_separate(tmp_path):
    introduction = 'The expressions are as follows:'
    explanation = 'where the coefficients are constant.'
    rows = translate_adjacent_displays(tmp_path, [
        [(150, 'We first obtain:', '')],
        [(26, introduction, ''), (50, 'U = hR', '(3)'), (74, 'V = hP', '(4)'),
         (98, explanation, ''), (124, 'Z = fS', '(5)')],
    ])
    assert 'We first obtain:' in rows
    assert introduction in rows and explanation in rows
    assert len(rows) == 3
    with pymupdf.open(next(tmp_path.glob('*mono.pdf'))) as pdf:
        page = pdf[1]
        assert page.search_for('各式如下')[0].y1 < page.search_for('U = hR')[0].y0
        assert page.search_for('其中系数恒定')[0].y0 > page.search_for('V = hP')[0].y1
        assert '<eq/>' not in page.get_text()


@pytest.mark.parametrize('numbered', [True, False])
def test_fraction_keeps_an_english_denominator_in_place(tmp_path, numbered):
    class CaptionLayout:
        def handle_document(self, pages, pdf, config, save_debug_image):
            for page in pages:
                areas = [[20., 25., 325., 45.]]
                if numbered:
                    areas.append([275., 80., 303., 99.])
                yield page, YoloResult(
                    {0: 'plain text', 1: 'formula_caption'},
                    boxes=[YoloBox(xyxy=np.array(area), conf=np.float64(1), cls=kind)
                           for kind, area in enumerate(areas)],
                )

    denominator = 'number of events in each group'
    source = tmp_path / 'fraction.pdf'
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=340, height=180)
        introduction = 'Using Equation (8)' if numbered else 'Using this equation'
        page.insert_text((25, 40), introduction + ', we obtain the solution.', fontsize=10)
        page.insert_text((70, 90), 'Q =', fontsize=10)
        width = pymupdf.get_text_length(denominator, fontsize=10)
        left = 91
        for baseline, text in [(82, 'F - 1'), (100, denominator)]:
            start = left + (width - pymupdf.get_text_length(text, fontsize=10)) / 2
            page.insert_text((start, baseline), text, fontsize=10)
        page.draw_line((left, 87), (left + width, 87), width=0.5)
        if numbered:
            page.insert_text((280, 90), '(8)', fontsize=10)
        pdf.save(source)
        original = page.get_pixmap(clip=(60, 70, 305, 108)).samples

    def translate_sentence(row, request_count):
        return (row['input'].replace('Using Equation', '利用方程').replace('Using this equation', '利用该方程')
                .replace(', we obtain the solution.', '，可得解。').replace(denominator, '各组事件数'))

    translator = PassageTranslator(translate_sentence)
    result = translate(TranslationConfig(
        translator, source, 'en', 'zh-CN', CaptionLayout(), no_dual=True,
        output_dir=tmp_path, working_dir=tmp_path / 'work', pool_max_workers=1,
        auto_extract_glossary=False, use_rich_pbar=False, skip_scanned_detection=True,
    ))
    rows = [row for request in translator.requests for row in request]
    assert len(rows) == 1, rows
    assert equation_numbers(rows[0]['input']) == (['(8)'] if numbered else [])
    assert 'math_context' not in rows[0]
    assert denominator not in str(rows)
    with pymupdf.open(result.mono_pdf_path) as pdf:
        assert '可得解' in pdf[0].get_text()
        assert pdf[0].get_pixmap(clip=(60, 70, 305, 108)).samples == original


def test_read_only_display_equation_must_not_reappear_in_the_body():
    from test_translation_layout import BodyCache, BodyQualityTest, LocalTranslator

    class CopiedEquation(LocalTranslator):
        def __init__(self, repeat):
            self.repeat = repeat
            self.prompts = []

        def llm_translate(self, prompt, **options):
            self.prompts.append(prompt)
            return super().llm_translate(prompt, **options)

        def translate(self, text, **options):
            translated = text.replace('Using Equation', '利用方程').replace(', we obtain the solution.', '，可得解。')
            return translated + ' Q=kR' if self.repeat or len(self.prompts) == 1 else translated

    sheets = [('Using Equation (7), we obtain the solution.', 'Q = kR'.ljust(52) + '(7)')]
    for batch in (True, False):
        for repeat in (False, True):
            translator, cache = CopiedEquation(repeat), BodyCache()
            with patch('babeldoc.format.pdf.high_level.translator_supports_llm', return_value=batch):
                result, text = BodyQualityTest().run_pdf(translator, sheets, layout=EquationLayout(), body_cache=cache)
            assert len(translator.prompts) == 2
            for prompt in translator.prompts:
                if '## Here is the input:' in prompt:
                    row, = json.loads(prompt.rsplit('## Here is the input:', 1)[1])
                    body = row['input']
                else:
                    body = prompt.rsplit('Now translate the following text:', 1)[1]
                assert equation_numbers(body) == ['(7)']
                assert 'Q=kR' not in ''.join(prompt.split())
                assert 'math_context' not in prompt
            assert result.quality['unresolved'] == int(repeat)
            assert bool(cache.values) != repeat
            assert all('Q=kR' not in ''.join(output.split()) for output in cache.values.values())
            if not repeat:
                assert ''.join(text.split()).count('Q=kR') == 1
                assert '可得解' in text


def translate_wrapped_reference(first, second, *, between=(), expected_quality=None,
                                expected_pdf=None, excluded=(), **options):
    from test_translation_layout import BodyQualityTest

    def translate_item(row, attempt):
        return (row['input'].replace('Introduction.', '引言。').replace('We calculate using', '我们根据')
                .replace('Equation', '方程').replace('Eq.', '式').replace('trials', '次试验')
                .replace('to obtain the result.', '得到结果。').replace('We stop.', '结束。'))

    prompts = []

    class Recorder(PassageTranslator):
        def llm_translate(self, prompt, **kwargs):
            prompts.append(prompt)
            return super().llm_translate(prompt, **kwargs)

    translator = Recorder(translate_item)
    sheets = [(first,), *between, (second, 'Q = kR'.ljust(52) + '(7)')]
    result, text = BodyQualityTest().run_pdf(
        translator, sheets, layout=EquationLayout(), page_separator='\f', **options,
    )
    for prompt in prompts:
        assert 'math_context' not in prompt and '<eq' not in prompt
        assert 'Q=kR' not in ''.join(prompt.split())
        assert all(phrase not in prompt for phrase in excluded)
    if expected_quality is None:
        assert result.quality['unresolved'] == 0
    else:
        assert result.quality == expected_quality
    if expected_pdf is None:
        assert '得到结果' in text
    else:
        assert [''.join(page.split()) for page in text.split('\f')] == expected_pdf
    return [row for request in translator.requests for row in request]


def test_wrapped_equation_reference_preserves_only_number_across_pages_and_parts():
    split = TranslationConfig.create_max_pages_per_part_split_strategy(1)
    for prefix in ('Eq.', 'Equation'):
        for strategy in (None, split):
            rows = translate_wrapped_reference(
                f'Introduction. We calculate using {prefix}', '(7) to obtain the result. We stop.',
                split_strategy=strategy,
            )
            assert all('math_context' not in row for row in rows)
            reference, = [row for row in rows if equation_numbers(row['input'])]
            assert equation_numbers(reference['input']) == ['(7)']
            assert 'to obtain the result.' in reference['input']
            assert reference['layout_label'] == 'cross_page_sentence'
            assert 'We calculate using' in reference['input']
            assert 'We stop.' not in reference['input']


@pytest.mark.parametrize('split', [False, True], ids=['whole', 'one-page-parts'])
def test_unrelated_trial_number_or_excluded_prefix_has_no_equation_context(split):
    strategy = TranslationConfig.create_max_pages_per_part_split_strategy(1) if split else None
    tail = '(7) trials to obtain the result. We stop.'
    trials = r'\(<f id="[1-9][0-9]*">7</f>\) trials to obtain the result\.'
    display = 'Q=kR(7)'

    rows = translate_wrapped_reference(
        'Introduction. We calculate using', tail, split_strategy=strategy,
        expected_pdf=['引言。我们根据', '(7)次试验得到结果。结束。' + display],
    )
    assert sorted(row['input'] for row in rows if row['layout_label'] != 'cross_page_sentence') == [
        'Introduction.', 'We stop.',
    ]
    joined, = [row for row in rows if row['layout_label'] == 'cross_page_sentence']
    assert re.fullmatch('We calculate using ' + trials, joined['input'])

    # The omitted page ends with the unfinished reference “Eq.”.
    row, = translate_wrapped_reference(
        'We calculate using Eq.', tail, pages='2', split_strategy=strategy,
        excluded=('We calculate using', 'trials'),
        expected_quality={'outcome': 'partial', 'translated': 0, 'unresolved': 1, 'pages': [2]},
        expected_pdf=['WecalculateusingEq.', '(7)trialstoobtaintheresult.结束。' + display],
    )
    assert row['layout_label'] == 'plain text'
    assert row['input'] == 'We stop.'

    # The intervening page ends a sentence. Page 3 starts independently of page 1.
    rows = translate_wrapped_reference(
        'We calculate using Equation', tail, pages='1,3', between=[('Introduction.',)],
        split_strategy=strategy, excluded=('We calculate using', 'Introduction.'),
        expected_quality={'outcome': 'partial', 'translated': 1, 'unresolved': 1, 'pages': [1]},
        expected_pdf=['WecalculateusingEquation', 'Introduction.', '(7)次试验得到结果。结束。' + display],
    )
    assert len(rows) == 2
    assert all(row['layout_label'] == 'plain text' and row['id'] == 0 for row in rows)
    assert sum(bool(re.fullmatch(trials, row['input'])) for row in rows) == 1
    assert sum(row['input'] == 'We stop.' for row in rows) == 1


def test_separate_paragraph_keeps_equation_number_without_sending_the_display():
    from test_translation_layout import BodyQualityTest

    class TrialLayout:
        def handle_document(self, pages, pdf, config, save_debug_image):
            for page in pages:
                yield page, YoloResult(
                    {0: 'plain text', 1: 'isolate_formula'},
                    boxes=[YoloBox(xyxy=np.array([20., top, 325., top + 24.]), conf=np.float64(1), cls=kind)
                           for kind, top in [(0, 25.), (0, 75.), (1, 125.)]],
                )

    def translate_item(row, attempt):
        return (row['input'].replace('We calculate using', '我们使用').replace('Eq.', '式')
                .replace('trials.', '次试验。').replace('to obtain the result.', '得到结果。'))

    translator = PassageTranslator(translate_item)
    sheets = [('We calculate using', '(7) trials.', 'Q = kR'.ljust(52) + '(7)')]
    result, text = BodyQualityTest().run_pdf(translator, sheets, layout=TrialLayout())
    assert result.quality['unresolved'] == 0
    assert '次试验' in text
    assert all('math_context' not in row for request in translator.requests for row in request)

    translator = PassageTranslator(translate_item)
    sheets = [('We calculate using Eq.', '(7) to obtain the result.', 'Q = kR'.ljust(52) + '(7)')]
    result, text = BodyQualityTest().run_pdf(translator, sheets, layout=TrialLayout())
    assert result.quality['unresolved'] == 0
    assert '得到结果' in text
    rows = [row for request in translator.requests for row in request]
    assert all('math_context' not in row for row in rows)
    assert [number for row in rows for number in equation_numbers(row['input'])] == ['(7)']
