"""Physical bibliography grouping for direct BabelDOC layout predictions.

The grouping rules originate in zotero-pdf2zh/server/utils/reference_layout.py.
Keep the engine usable on its own, without importing the Zotero server.
"""
from __future__ import annotations

import copy
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from babeldoc.docvision.base_doclayout import YoloBox

REFERENCE_HEADINGS = {
    'references', 'reference list', 'bibliography', 'works cited', 'literature cited',
    'references cited', 'cited literature', 'references and notes', 'further reading',
    'references and links', '参考文献',
}
POST_REFERENCE_HEADINGS = {
    'appendix', 'appendices', 'online appendix', 'web appendix',
    'supplement', 'supplementary material', 'supplementary materials',
    'supplementary information', 'supporting information', 'data availability',
    'data availability statement', 'acknowledgment', 'acknowledgement',
    'acknowledgments', 'acknowledgements', 'author contributions', 'funding',
    'conflict of interest', 'conflicts of interest', 'competing interests',
    'declarations', 'additional information', 'figure legends', 'figure captions',
    'table captions', 'biographies', 'author biographies', 'authors’ biographies',
}
HEADING_LABELS = {
    'title', 'heading', 'section', 'section heading', 'section title',
    'chapter title', 'chapter heading',
}
CAPTION_LABELS = {'table caption', 'figure caption', 'image caption'}
NOISE_LABELS = {
    'header', 'footer', 'page', 'page number', 'page header',
    'page footer', 'page header hybrid', 'page footer hybrid', 'page number hybrid',
}

_NUMBER_MARKER = r'(?:\[\s*\d{1,4}\s*\]|\(\s*\d{1,4}\s*\)|\d{1,4}[.)])'
_NUMBERED_START = re.compile(r'^(?:\[\s*\d{1,4}\s*\]|(?:\(\s*\d{1,4}\s*\)|\d{1,4}[.)])(?:\s|$))')
_NUMBER_MARKER_ONLY = re.compile(_NUMBER_MARKER)
_AUTHOR_START = re.compile(
    r"^(?:[A-Z][\w'’\-]+,\s*[A-Z]|[A-Z][\w'’\-]+\s+et\s+al\."
    r"|[A-Z][\w'’\-]+\s+and\s+[A-Z][\w'’\-]+.*\b(?:19|20)\d{2}[a-z]?\b)"
)
_APPENDIX_HEADING = re.compile(
    r'^(?:appendix|online appendix|web appendix|supplementary|supplement|'
    r'supporting information)\s+[a-z0-9](?:[.:\s]|$)'
)
_LETTER_HEADING = re.compile(r'^[a-z](?:[.)])?\s+[a-z][a-z0-9\s,:()\-]{3,}$')


@dataclass(frozen=True)
class _ReferenceLine:
    unicode: str
    layout_label: str
    bounds: tuple[float, float, float, float]
    baseline: float | None = None
    region: int | None = None


@dataclass
class _ReferenceFragment:
    entry_id: int
    fragment_id: int
    page: int
    column: int
    lines: list[_ReferenceLine]

    @property
    def bounds(self):
        return (
            min(line.bounds[0] for line in self.lines),
            min(line.bounds[1] for line in self.lines),
            max(line.bounds[2] for line in self.lines),
            max(line.bounds[3] for line in self.lines),
        )


@dataclass
class _ReferenceContext:
    active: bool = False
    heading_page: int | None = None
    style: str | None = None
    entry_id: int = 0
    next_fragment_id: int | None = None


def _normalize(text):
    text = re.sub(r'\s+', ' ', text).strip().casefold()
    text = re.sub(r'^(?:section\s+)?\d+(?:\.\d+)*[.)]?\s+', '', text)
    return text.strip(' .:：;；-–—_')


def _noise(line):
    return (
        line.layout_label in NOISE_LABELS
        or bool(re.fullmatch(r'\d{1,7}|[ivxlcdm]{1,7}', line.unicode, re.IGNORECASE))
        or bool(re.fullmatch(r'(?:page\s+)?\d+\s+of\s+\d+', line.unicode, re.IGNORECASE))
    )


def _entry_style(text):
    if _NUMBERED_START.match(text):
        return 'numbered'
    if _AUTHOR_START.match(text):
        return 'author'
    return None


def _ends_reference_list(line, normalized, first_on_next_page):
    return (
        normalized in POST_REFERENCE_HEADINGS
        or bool(_APPENDIX_HEADING.match(normalized))
        or (
            line.layout_label in HEADING_LABELS
            and bool(_LETTER_HEADING.match(normalized))
        )
        or (
            first_on_next_page
            and line.layout_label in HEADING_LABELS | CAPTION_LABELS
        )
    )


def _layout_region(bounds, result):
    x0, y0, x1, y1 = bounds
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    labels = []
    for index, box in enumerate(result.boxes):
        a, b, c, d = map(float, box.xyxy)
        name = str(result.names[box.cls]).lower().replace('_', ' ')
        if a <= cx <= c and b <= cy <= d:
            labels.append((name, index))
    for label, index in labels:
        if label in HEADING_LABELS | CAPTION_LABELS | NOISE_LABELS:
            return label, index
    return labels[0] if labels else ('text', None)


def _records(native, result):
    """Read physical lines and retain the geometry used by the layout model."""
    import pymupdf

    records = []
    flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    height = native.cropbox.height
    for block in native.get_text('dict', flags=flags)['blocks']:
        for line in block.get('lines', []):
            text = ''.join(span.get('text', '') for span in line.get('spans', [])).strip()
            if text:
                bounds = tuple(line['bbox'])
                layout_label, region = ('text', None) if result is None else _layout_region(bounds, result)
                # A printer's mark can fall outside every detected region. Only
                # nominate it for the repeated-position check in _group_entries.
                if region is None and (bounds[3] <= .02 * height or bounds[1] >= .98 * height):
                    layout_label = 'abandon'
                origin = line['spans'][0].get('origin')
                records.append(_ReferenceLine(text, layout_label, bounds, origin[1] if origin else None, region))
    # Resolve all pairs before emitting either half. PDF painting order can
    # put the body before its number or put all numbers in a separate stream.
    joined = {}
    consumed = set()
    for index, marker in enumerate(records):
        if index in consumed or not _NUMBER_MARKER_ONLY.fullmatch(marker.unicode.strip()):
            continue
        target = None
        if marker.baseline is not None:
            options = []
            for other_index, candidate in enumerate(records):
                if other_index == index or other_index in consumed or candidate.baseline is None:
                    continue
                gap = candidate.bounds[0] - marker.bounds[2]
                baseline_gap = abs(candidate.baseline - marker.baseline)
                em = min(marker.bounds[3] - marker.bounds[1], candidate.bounds[3] - candidate.bounds[1])
                if (0 <= gap <= 2 * em and baseline_gap <= .1 * em
                        and not _noise(candidate) and not _NUMBERED_START.match(candidate.unicode)):
                    options.append((baseline_gap, gap, other_index, candidate))
            if options:
                _, _, other_index, target = min(options)
        if target is None:
            continue
        consumed.add(other_index)
        joined[index] = _ReferenceLine(
            f'{marker.unicode} {target.unicode}',
            target.layout_label,
            (marker.bounds[0], min(marker.bounds[1], target.bounds[1]),
             target.bounds[2], max(marker.bounds[3], target.bounds[3])),
            marker.baseline, target.region,
        )
    return [joined.get(i, line) for i, line in enumerate(records) if i not in consumed]


def _has_two_columns(records, width):
    left = [p for p in records if p.bounds[0] < width * .4 and p.bounds[2] < width * .55]
    right = [p for p in records if p.bounds[0] >= width * .45]
    return len(left) >= 2 and len(right) >= 2


def _reading_order(records, width):
    # Font ascenders can place the title above its number even on one line.
    def row(line):
        baseline = getattr(line, 'baseline', None)
        return round(baseline, 1) if baseline is not None else line.bounds[1]

    def column_order(line):
        return line.bounds[0] >= width * .45, row(line), line.bounds[0]

    # Read each column in full within bands separated by full-width blocks.
    if not _has_two_columns(records, width):
        return sorted(records, key=lambda p: (row(p), p.bounds[0]))
    spanning = sorted((p for p in records if p.bounds[0] < width * .4 and p.bounds[2] > width * .6),
                      key=row)
    output, remaining = [], list(records)
    for separator in spanning:
        band = [p for p in remaining if p is not separator and row(p) < row(separator)]
        output.extend(sorted(band, key=column_order))
        output.append(separator)
        removed = {id(p) for p in band} | {id(separator)}
        remaining = [p for p in remaining if id(p) not in removed]
    output.extend(sorted(remaining, key=column_order))
    return output


def _line_position_keys(line, page_number):
    x, y = line.bounds[:2]
    text = ' '.join(line.unicode.split())
    # An author-style running head ("LEE et al.: PAPER TITLE") is also
    # recognized by the author grammar. Its repeated position is decisive.
    if _entry_style(text) and not re.match(r"^[A-Z'’.-]+\s+et\s+al\.:\s+", text):
        return
    yield text, round(x), round(y), None
    # A journal may mirror the running head on facing pages. Require the
    # same baseline and wording, and never match a bare year or short label.
    if len(text) >= 16:
        yield text, None, round(y), None
    # An attached folio advances by exactly the distance between pages.
    # A changing volume, year or page range alone is insufficient evidence.
    prefix, _, suffix = text.rpartition(' ')
    if prefix and suffix.isdecimal() and len(suffix) <= 7:
        yield prefix, round(x), round(y), int(suffix) - page_number
        if len(prefix) >= 12:
            yield prefix, None, round(y), int(suffix) - page_number


def _detached_block(fragment, line, margin):
    """An unnumbered block after a vertical break can be new prose.

    Compare only within one column. Wrapped titles, including those split
    across model regions, normally retain either line spacing or indentation.
    """
    last = fragment.lines[-1]
    if line.region is None or last.region is None or line.region == last.region:
        return False
    height = max(last.bounds[3] - last.bounds[1], line.bounds[3] - line.bounds[1])
    if height <= 0 or line.bounds[1] - last.bounds[3] < .8 * height:
        return False
    if re.match(r'(?i)^(?:doi\s*:|https?\s*:|www\.|10\.\d{4,9}/)', line.unicode):
        return False
    # A return to the number column or a new hanging margin is evidence
    # of an independent block. The text of the article is immaterial.
    return ((margin is not None and line.bounds[0] <= margin + .3 * height)
            or abs(line.bounds[0] - last.bounds[0]) > 2 * height)


def _group_entries(pages, context=None, prior_running=None):
    """Return one list of page/column fragments for each bibliography entry."""
    if context is None:
        context = _ReferenceContext()
    # The detector uses 'abandon' for both running furniture and ordinary text.
    # Only repeated text at the same page position identifies running furniture.
    running = Counter(prior_running)
    for page_number, _, records in pages:
        running.update({
            key for line in records if line.layout_label == 'abandon'
            for key in _line_position_keys(line, page_number)
        })
    entries = []
    entry = None
    for page_number, width, records in pages:
        meaningful = [
            line for line in records
            if not _noise(line)
            and not (line.layout_label == 'abandon' and any(
                running[key] > 1 for key in _line_position_keys(line, page_number)
            ))
        ]
        two_columns = _has_two_columns(meaningful, width)
        entry_margins = {}
        for index, line in enumerate(_reading_order(meaningful, width)):
            normalized = _normalize(line.unicode)
            if normalized in REFERENCE_HEADINGS:
                if context.active and page_number != context.heading_page and index == 0:
                    continue  # Running heading on a continuation page.
                context.active = True
                context.heading_page = page_number
                context.style = None
                context.next_fragment_id = None
                entry = None
                entry_margins.clear()
                continue
            if not context.active:
                continue
            column = int(two_columns and line.bounds[0] >= width * .45)
            candidate = _entry_style(line.unicode)
            margin = entry_margins.get(column)
            starts_entry = candidate is not None and (context.style is None or candidate == context.style)
            # Wrapped entries use hanging indents. A continuation starting
            # with a year or a name can otherwise look like another entry.
            starts_entry = starts_entry and (margin is None or line.bounds[0] <= margin + 3)
            if (
                (line.layout_label in HEADING_LABELS and normalized == 'introduction')
                or (not starts_entry and entry and context.style == 'numbered'
                    and (entry[-1].page, entry[-1].column) == (page_number, column)
                    and _detached_block(entry[-1], line, margin))
                or (not starts_entry and _ends_reference_list(
                    line, normalized, index == 0 and page_number != context.heading_page,
                ))
            ):
                context.active = False
                context.next_fragment_id = None
                continue
            if starts_entry:
                context.style = candidate
                entry_margins[column] = line.bounds[0]
                context.entry_id += 1
                context.next_fragment_id = 0
                entry = None
            if context.next_fragment_id is None:
                continue
            if entry is None:
                entry = []
                entries.append(entry)
            if not entry or (entry[-1].page, entry[-1].column) != (page_number, column):
                entry.append(_ReferenceFragment(
                    context.entry_id, context.next_fragment_id, page_number, column, [],
                ))
                context.next_fragment_id += 1
            entry[-1].lines.append(line)
    return entries


def _continuation_page(lines, width):
    """An isolated selection may start after the bibliography heading.

    Require a consecutive run of numbered authors and publication fields.
    An ordinary list, an isolated citation or a date is insufficient.
    """
    ordered = [line for line in _reading_order(lines, width)
               if line.layout_label != 'abandon' and not _noise(line)]
    numbered = []
    for i, line in enumerate(ordered):
        match = _NUMBERED_START.match(line.unicode)
        if not match:
            continue
        authors = line.unicode[match.end():].lstrip()
        if not re.match(r"(?:[A-Z]\.\s*[A-Z]|[A-Z][\w’'–-]+\s+(?:[A-Z][\w’'–-]+|[A-Z][.,]))", authors):
            return False
        numbered.append((i, int(re.search(r"\d+", match[0])[0])))
        if len(numbered) == 3:
            break
    if len(numbered) < 3 or numbered[0][0] > 4 or numbered[0][1] <= 1:
        return False
    for (i, n), (j, following) in zip(numbered, numbered[1:]):
        citation = ' '.join(line.unicode for line in ordered[i:j])
        if following != n + 1 or not re.search(r"\b(?:19|20)\d{2}\b|10\.\d{4,9}/", citation):
            return False
    return True


def group_reference_regions(predictions, pdf, checkpoint):
    """Tag bibliography entries before paragraph finding, even with translation off.

    Stream ordinary pages immediately. Hold only the tail after a bibliography
    heading so running furniture and cross-page fragments can be distinguished.
    The raw inference results may be cached and must not be mutated.
    """
    pending = []
    records = []
    prior_running = Counter()
    context = _ReferenceContext()
    previous = None
    for page, result in predictions:
        checkpoint()
        native = pdf[page.page_number]
        lines = _records(native, result)
        if previous is not None and page.page_number != previous + 1:
            # Never bind fragments through a gap in the page selection.
            if pending:
                yield from _emit_regions(pending, records, context, prior_running, checkpoint)
                pending, records = [], []
            context = _ReferenceContext(entry_id=context.entry_id)
            previous = None
        heading = any(_normalize(line.unicode) in REFERENCE_HEADINGS for line in lines)
        if previous is None and not heading:
            context.active = _continuation_page(lines, native.cropbox.width)
            if context.active:
                context.style = "numbered"
                context.heading_page = page.page_number
        previous = page.page_number
        if not pending and not context.active and not heading:
            prior_running.update({
                key for line in lines if line.layout_label == 'abandon'
                for key in _line_position_keys(line, page.page_number)
            })
            yield page, result
            continue
        pending.append((page, result))
        records.append((page.page_number, native.cropbox.width, lines))
    yield from _emit_regions(pending, records, context, prior_running, checkpoint)


def _emit_regions(pending, records, context, prior_running, checkpoint):
    regions = defaultdict(list)
    for entry in _group_entries(records, context, prior_running):
        for part in entry:
            label = f"reference_entry:{part.entry_id}:{part.fragment_id}"
            regions[part.page].append((label, part.bounds))

    for page, original in pending:
        checkpoint()
        selected = regions.get(page.page_number)
        if not selected:
            yield page, original
            continue
        result = copy.copy(original)
        result.names = (dict(original.names) if isinstance(original.names, dict)
                        else dict(enumerate(original.names)))
        result.boxes = list(original.boxes)
        for cls, (label, bounds) in enumerate(selected, max(result.names, default=-1) + 1):
            result.names[cls] = label
            result.boxes.append(YoloBox(xyxy=bounds, conf=np.float64(1), cls=cls))
        yield page, result
