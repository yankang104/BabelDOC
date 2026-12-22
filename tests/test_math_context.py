import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pymupdf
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


def test_split_parts_resolve_both_directions_before_translation():
    rows, output, page_count = translate_equation_pages()
    assert len(rows) == page_count == 2
    for row, label, expression in zip(rows, ['(7)', '(3)'], ['Q=kR', 'W=hP'], strict=True):
        assert f':{label}}}' in row['input']
        equation, = row['math_context']['equations']
        assert equation['label'] == label
        assert ''.join(equation['lines']).replace(' ', '') == expression
    assert 'W=hP' in ''.join(output[0].split())
    assert 'Q=kR' in ''.join(output[1].split())


def test_unselected_destination_keeps_number_without_unrelated_expression():
    rows, output, page_count = translate_equation_pages(pages='1')
    assert len(rows) == page_count == 1
    assert ':(7)}' in rows[0]['input']
    assert 'equations' not in rows[0].get('math_context', {})
    assert 'Q=kR' in ''.join(output[1].split())


def test_link_resolves_duplicate_label_in_later_part():
    rows, output, page_count = translate_equation_pages(linked=True)
    assert len(output) == page_count == 3
    equation, = rows[0]['math_context']['equations']
    assert ''.join(equation['lines']).replace(' ', '') == 'J=mK'


def translate_adjacent_displays(tmp_path, sheets, **options):
    class DisplayLayout:
        def __init__(self):
            self.sheets = iter(sheets)

        def handle_document(self, pages, pdf, config, save_debug_image):
            for page in pages:
                boxes = [YoloBox(xyxy=np.array([20., line - 12., 325., line + 4.]),
                                 conf=np.float64(1), cls=int(bool(label)))
                         for line, _, label in next(self.sheets)]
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
    translator = PassageTranslator(lambda row, attempt: '计算结果。')
    result = translate(TranslationConfig(
        translator, source, 'en', 'zh-CN', DisplayLayout(), no_dual=True,
        output_dir=tmp_path, working_dir=tmp_path / 'work', pool_max_workers=1,
        auto_extract_glossary=False, use_rich_pbar=False, skip_scanned_detection=True, **options,
    ))
    assert result.quality['unresolved'] == 0
    return {row['input']: [equation['label'] for equation in row.get('math_context', {}).get('equations', [])]
            for request in translator.requests for row in request}


def test_page_final_introduction_reaches_the_first_display_in_the_next_part(tmp_path):
    introduction = 'The corrected response is given by:'
    sheets = [[(150, introduction, '')], [(35, 'Q = kR', '(8)'), (68, 'The experiment ends here.', '')]]
    split = TranslationConfig.create_max_pages_per_part_split_strategy(1)
    rows = translate_adjacent_displays(tmp_path, sheets, split_strategy=split)
    assert rows[introduction] == ['(8)']
    assert rows['The experiment ends here.'] == []


def test_consecutive_displays_share_the_introduction_and_explanation_only(tmp_path):
    introduction = 'The expressions are as follows:'
    explanation = 'where the coefficients are constant.'
    rows = translate_adjacent_displays(tmp_path, [
        [(150, 'We first obtain:', '')],
        [(26, introduction, ''), (50, 'U = hR', '(3)'), (74, 'V = hP', '(4)'),
         (98, explanation, ''), (124, 'Z = fS', '(5)')],
    ])
    assert rows['We first obtain:'] == []
    assert rows[introduction] == rows[explanation] == ['(3)', '(4)']


def test_numbered_fraction_keeps_an_english_denominator_in_place(tmp_path):
    class CaptionLayout:
        def handle_document(self, pages, pdf, config, save_debug_image):
            for page in pages:
                yield page, YoloResult(
                    {0: 'plain text', 1: 'formula_caption'},
                    boxes=[YoloBox(xyxy=np.array(area), conf=np.float64(1), cls=kind)
                           for kind, area in enumerate(([20., 25., 325., 45.], [275., 80., 303., 99.]))],
                )

    denominator = 'number of events in each group'
    source = tmp_path / 'fraction.pdf'
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=340, height=180)
        page.insert_text((25, 40), 'Using Equation (8), we obtain the solution.', fontsize=10)
        page.insert_text((70, 90), 'Q =', fontsize=10)
        width = pymupdf.get_text_length(denominator, fontsize=10)
        left = 91
        for baseline, text in [(82, 'F - 1'), (100, denominator)]:
            start = left + (width - pymupdf.get_text_length(text, fontsize=10)) / 2
            page.insert_text((start, baseline), text, fontsize=10)
        page.draw_line((left, 87), (left + width, 87), width=0.5)
        page.insert_text((280, 90), '(8)', fontsize=10)
        pdf.save(source)
        original = page.get_pixmap(clip=(60, 70, 305, 108)).samples

    def translate_sentence(row, request_count):
        return (row['input'].replace('Using Equation', '利用方程')
                .replace(', we obtain the solution.', '，可得解。').replace(denominator, '各组事件数'))

    translator = PassageTranslator(translate_sentence)
    result = translate(TranslationConfig(
        translator, source, 'en', 'zh-CN', CaptionLayout(), no_dual=True,
        output_dir=tmp_path, working_dir=tmp_path / 'work', pool_max_workers=1,
        auto_extract_glossary=False, use_rich_pbar=False, skip_scanned_detection=True,
    ))
    rows = [row for request in translator.requests for row in request]
    assert len(rows) == 1, rows
    equation, = rows[0]['math_context']['equations']
    assert equation['label'] == '(8)'
    assert ''.join(equation['lines']).replace(' ', '') == f'Q=(F-1)/({denominator.replace(" ", "")})'
    with pymupdf.open(result.mono_pdf_path) as pdf:
        assert '可得解' in pdf[0].get_text()
        assert pdf[0].get_pixmap(clip=(60, 70, 305, 108)).samples == original


def test_read_only_display_equation_must_not_reappear_in_the_body():
    from test_translation_layout import BodyCache, BodyQualityTest, LocalTranslator

    class CopiedEquation(LocalTranslator):
        def __init__(self, repeat):
            self.repeat = repeat
            self.contexts = []

        def llm_translate(self, prompt, **options):
            if '## Here is the input:' in prompt:
                row, = json.loads(prompt.rsplit('## Here is the input:', 1)[1])
                context = row['math_context']
            else:
                context = json.loads(prompt.split('math_context = ')[1].splitlines()[0])
            self.contexts.append(context)
            return super().llm_translate(prompt, **options)

        def translate(self, text, **options):
            translated = text.replace('Using Equation', '利用方程').replace(', we obtain the solution.', '，可得解。')
            return translated + ' Q=kR' if self.repeat or len(self.contexts) == 1 else translated

    sheets = [('Using Equation (7), we obtain the solution.', 'Q = kR'.ljust(52) + '(7)')]
    for batch in (True, False):
        for repeat in (False, True):
            translator, cache = CopiedEquation(repeat), BodyCache()
            with patch('babeldoc.format.pdf.high_level.translator_supports_llm', return_value=batch):
                result, text = BodyQualityTest().run_pdf(translator, sheets, layout=EquationLayout(), body_cache=cache)
            initial, retry = translator.contexts
            assert initial == retry
            equation, = retry['equations']
            assert equation['label'] == '(7)'
            assert ''.join(equation['lines']).replace(' ', '') == 'Q=kR'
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
    assert result.quality['unresolved'] == 0
    assert '得到结果' in text
    return [row for request in translator.requests for row in request]


def test_wrapped_equation_reference_preserves_number_and_context_across_pages_and_parts():
    split = TranslationConfig.create_max_pages_per_part_split_strategy(1)
    for prefix in ('Eq.', 'Equation'):
        for strategy in (None, split):
            rows = translate_wrapped_reference(
                f'Introduction. We calculate using {prefix}', '(7) to obtain the result. We stop.',
                split_strategy=strategy,
            )
            reference, = [row for row in rows if 'math_context' in row]
            assert ':(7)}' in reference['input']
            assert 'to obtain the result.' in reference['input']
            equation, = reference['math_context']['equations']
            assert equation['label'] == '(7)'
            assert ''.join(equation['lines']).replace(' ', '') == 'Q=kR'
            if strategy is None:
                assert reference['layout_label'] == 'cross_page_sentence'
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
            assert any('trials' in row['input'] for row in rows)


def test_separate_paragraph_requires_an_equation_prefix_to_supply_context():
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
    reference, = [row for request in translator.requests for row in request if 'math_context' in row]
    assert ':(7)}' in reference['input']
    assert reference['math_context']['equations'][0]['label'] == '(7)'
