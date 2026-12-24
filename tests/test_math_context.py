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
        assert f':{label}}}' in row['input']
        assert 'math_context' not in row
        assert 'Q=kR' not in str(row).replace(' ', '')
        assert 'W=hP' not in str(row).replace(' ', '')
    assert 'W=hP' in ''.join(output[0].split())
    assert 'Q=kR' in ''.join(output[1].split())


def test_unselected_destination_keeps_number_without_unrelated_expression():
    rows, output, page_count = translate_equation_pages(pages='1')
    assert len(rows) == page_count == 1
    assert ':(7)}' in rows[0]['input']
    assert 'equations' not in rows[0].get('math_context', {})
    assert 'Q=kR' in ''.join(output[1].split())


def test_linked_duplicate_label_keeps_both_displays_local():
    rows, output, page_count = translate_equation_pages(linked=True)
    assert len(output) == page_count == 3
    assert ':(7)}' in rows[0]['input']
    assert all('math_context' not in row for row in rows)
    assert 'J=mK(7)' in ''.join(output[2].split())
    assert 'Q=kR(7)' in ''.join(output[1].split())


def test_clipped_copy_and_stencil_formulas_follow_their_pdf_layout(tmp_path):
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

    def reply(row, _):
        marker = re.search(r'\{\d+:formula image\}', row['input'])[0]
        return '比较测得的功率与' + marker.replace('formula image', 'rewritten') + '。'

    translator = PassageTranslator(reply)
    result = translate(TranslationConfig(
        translator, source, 'en', 'zh-CN', EquationLayout(), no_dual=True,
        output_dir=tmp_path, working_dir=tmp_path / 'work', pool_max_workers=1,
        auto_extract_glossary=False, use_rich_pbar=False, skip_scanned_detection=True,
    ))
    rows = [row['input'] for request in translator.requests for row in request]
    assert len(rows) == 1
    assert rows[0].count('formula image') == 1
    assert 'HIDDEN_EQUATION' not in rows[0] and '(8)' not in rows[0]
    assert result.quality['unresolved'] == 0
    with pymupdf.open(result.mono_pdf_path) as pdf:
        page = pdf[0]
        text = page.get_text()
        assert '比较测得的功率与' in text and '(8)' in text
        assert 'HIDDEN_EQUATION' not in text and 'rewritten' not in text
        inline, second, display = sorted(
            (pymupdf.Rect(i['bbox']) for i in page.get_image_info()), key=lambda r: (r.y0, r.x0),
        )
        assert inline.x0 > 70
        assert second.x0 - inline.x0 == pytest.approx(12, abs=0.01)
        assert any(line['rect'].x0 == pytest.approx(inline.x0, abs=0.01) for line in page.get_drawings())
        assert display == pymupdf.Rect(135, 83, 144, 90)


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
    assert re.fullmatch(r'The ratio is \{\d+:0\.9808\} according to Equation \{\d+:\(7\)\}\.', translator.body)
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
    def translate_display(row, attempt):
        if '<eq/>' not in row['input']:
            return '计算结果。'
        if 'where' in row['input']:
            return '各式如下。<eq/>其中系数恒定。'
        return '校正结果如下。<eq/>'

    translator = PassageTranslator(translate_display)
    result = translate(TranslationConfig(
        translator, source, 'en', 'zh-CN', DisplayLayout(), no_dual=True,
        output_dir=tmp_path, working_dir=tmp_path / 'work', pool_max_workers=1,
        auto_extract_glossary=False, use_rich_pbar=False, skip_scanned_detection=True, **options,
    ))
    assert result.quality['unresolved'] == 0
    rows = [row for request in translator.requests for row in request]
    assert all('math_context' not in row for row in rows)
    for sheet in sheets:
        for _, expression, label in sheet:
            if label:
                assert expression.replace(' ', '') not in str(rows).replace(' ', '')
                assert label not in str(rows)
    return [row['input'] for row in rows]


def test_page_final_introduction_reaches_the_first_display_in_the_next_part(tmp_path):
    introduction = 'The corrected response is given by:'
    sheets = [[(150, introduction, '')], [(35, 'Q = kR', '(8)'), (68, 'The experiment ends here.', '')]]
    split = TranslationConfig.create_max_pages_per_part_split_strategy(1)
    rows = translate_adjacent_displays(tmp_path, sheets, split_strategy=split)
    assert introduction + ' <eq/>' in rows
    assert 'The experiment ends here.' in rows


def test_short_introduction_and_centered_display_share_a_sentence(tmp_path):
    rows = translate_adjacent_displays(tmp_path, [[
        (26, 'The response depends on two coefficients.', ''),
        (50, 'Then,', ''), (74, 'V = hP', '(4)'), (98, 'where the coefficients are constant.', ''),
    ]])
    assert 'Then, <eq/> where the coefficients are constant.' in rows


def test_consecutive_displays_share_the_introduction_and_explanation_only(tmp_path):
    introduction = 'The expressions are as follows:'
    explanation = 'where the coefficients are constant.'
    rows = translate_adjacent_displays(tmp_path, [
        [(150, 'We first obtain:', '')],
        [(26, introduction, ''), (50, 'U = hR', '(3)'), (74, 'V = hP', '(4)'),
         (98, explanation, ''), (124, 'Z = fS', '(5)')],
    ])
    assert 'We first obtain:' in rows
    assert f'{introduction} <eq/> {explanation}' in rows
    assert len(rows) == 2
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
    assert (':(8)}' in rows[0]['input']) == numbered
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
                assert ':(7)}' in prompt
                assert 'Q=kR' not in ''.join(prompt.split())
                assert 'math_context' not in prompt
            assert result.quality['unresolved'] == int(repeat)
            assert bool(cache.values) != repeat
            assert all('Q=kR' not in ''.join(output.split()) for output in cache.values.values())
            if not repeat:
                assert ''.join(text.split()).count('Q=kR') == 1
                assert '可得解' in text


def translate_wrapped_reference(first, second, *, between=(), **options):
    from test_translation_layout import BodyQualityTest

    def translate_item(row, attempt):
        return (row['input'].replace('Introduction.', '引言。').replace('We calculate using', '我们根据')
                .replace('Equation', '方程').replace('Eq.', '式').replace('trials', '次试验')
                .replace('to obtain the result.', '得到结果。').replace('We stop.', '结束。'))

    translator = PassageTranslator(translate_item)
    sheets = [(first,), *between, (second, 'Q = kR'.ljust(52) + '(7)')]
    result, text = BodyQualityTest().run_pdf(translator, sheets, layout=EquationLayout(), **options)
    if options.get('pages'):
        assert result.quality['pages'] == [int(page) for page in options['pages'].split(',')]
        assert '(7)trialstoobtaintheresult.结束。' in ''.join(text.split())
    else:
        assert result.quality['unresolved'] == 0
        assert '得到结果' in text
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
            reference, = [row for row in rows if ':(7)}' in row['input']]
            assert ':(7)}' in reference['input']
            assert 'to obtain the result.' in reference['input']
            assert reference['layout_label'] == 'cross_page_sentence'
            assert 'We calculate using' in reference['input']
            assert 'We stop.' not in reference['input']


def test_unrelated_trial_number_or_excluded_prefix_has_no_equation_context():
    split = TranslationConfig.create_max_pages_per_part_split_strategy(1)
    for strategy in (None, split):
        for first, pages, between in [
            ('Introduction. We calculate using', None, ()),
            ('We calculate using Eq.', '2', ()),
            ('We calculate using Equation', '1,3', [('Introduction.',)]),
        ]:
            rows = translate_wrapped_reference(
                first, '(7) trials to obtain the result. We stop.', pages=pages, between=between,
                split_strategy=strategy,
            )
            assert all('math_context' not in row for row in rows)
            if pages:
                assert [row['input'] for row in rows] == ['We stop.']
            else:
                assert any('trials' in row['input'] for row in rows)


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
    assert any(':(7)}' in row['input'] for row in rows)
