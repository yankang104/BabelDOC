import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class SplitPoint:
    """Represents a point where the document should be split"""

    start_page: int
    end_page: int
    estimated_complexity: float = 1.0
    chapter_title: str | None = None


class BaseSplitStrategy:
    """Base class for split strategies"""

    def determine_split_points(self, config) -> list[SplitPoint]:
        raise NotImplementedError


def _margin_keys(block, page):
    """Compare repeated marginal text and folios on facing pages."""
    height = page.cropbox.height
    if block[1] < 0.90 * height and block[3] > 0.10 * height:
        return set()
    # A running title and a separate folio can share a single text block.
    from babeldoc import _rust_il

    lines = block[4].strip().splitlines()
    if len(lines) > 1:
        lines = [line for line in lines if _rust_il.is_translation_boundary_prose(line.strip())]
    words = tuple(" ".join(lines).split())
    if not words:
        return set()
    position = round((block[1] + block[3]) / (2 * height), 2)
    keys = {(position, words, None)}
    # The folio can switch sides. Its offset from the PDF page index must
    # stay constant. Don't erase arbitrary counts from prose near the edge.
    for number, title in ((words[0], words[1:]), (words[-1], words[:-1])):
        if title and number.isdecimal() and not title[-1].endswith((".", "!", "?", "。", "！", "？")):
            keys.add((position, title, int(number) - page.number))
    return keys


def edge_text(page, *, last):
    """Read adjacent prose in source order without sorting across columns."""
    from pymupdf import Rect

    from babeldoc import _rust_il

    blocks = page.get_text("blocks", sort=False)
    candidates = []
    for block in reversed(blocks) if last else blocks:
        text = block[4].strip()
        if block[6] == 0 and any(letter.isalpha() for letter in text) and _rust_il.is_translation_boundary_prose(text):
            candidates.append((block, _margin_keys(block, page)))
    if not candidates:
        return ""

    adjacent = page.number + (1 if last else -1)
    margins = set()
    if 0 <= adjacent < page.parent.page_count and any(keys for _, keys in candidates):
        other = page.parent[adjacent]
        for block in other.get_text("blocks"):
            if block[6] == 0:
                margins.update(_margin_keys(block, other))

    # Only investigate ruled tables when the candidate lies in a drawing.
    # A diagram or horizontal rule on its own is not a reason to skip prose.
    paths = page.get_drawings()
    regions = page.cluster_drawings(drawings=paths) if paths else []
    tables = None
    for block, keys in candidates:
        if not keys.isdisjoint(margins):
            continue
        bounds = Rect(block[:4])
        centre = (bounds.tl + bounds.br) / 2
        if any(centre in area for area in regions):
            if tables is None:
                tables = [Rect(table.bbox) for table in page.find_tables(paths=paths).tables]
            if any(centre in table for table in tables):
                continue
        return block[4].strip()
    return ""


def selection_edges(config):
    """Read only the adjacent source blocks needed at gaps, before splitting."""
    from pymupdf import Document

    if not config.source_page_ranges:
        return {}
    selected = config.should_translate_source_page
    edges = {}
    with Document(str(config.input_file)) as doc:
        for number in range(1, doc.page_count + 1):
            if not selected(number):
                continue
            previous = None
            if number > 1 and not selected(number - 1):
                previous = edge_text(doc[number - 2], last=True)
            omitted_after = number < doc.page_count and not selected(number + 1)
            if previous or omitted_after:
                edges[number] = (previous, omitted_after)
    return edges


class PageCountStrategy(BaseSplitStrategy):
    """Split document based on page count"""

    def __init__(self, max_pages_per_part: int = 20):
        self.max_pages_per_part = max_pages_per_part

    def determine_split_points(self, config) -> list[SplitPoint]:
        from pymupdf import Document

        from babeldoc import _rust_il

        def splits_sentence(boundary):
            if boundary == doc.page_count or not (
                config.should_translate_page(boundary) and config.should_translate_page(boundary + 1)
            ):
                return False
            left = edge_text(doc[boundary - 1], last=True)
            right = edge_text(doc[boundary], last=False)
            return left and right and _rust_il.split_interrupts_sentence(left, right)

        split_points = []
        with Document(str(config.input_file)) as doc:
            start = 0
            while start < doc.page_count:
                target = min(start + self.max_pages_per_part, doc.page_count)
                boundary = target
                while boundary > start and splits_sentence(boundary):
                    boundary -= 1
                if boundary == start:
                    boundary = target + 1
                    while splits_sentence(boundary):
                        boundary += 1
                split_points.append(SplitPoint(start, boundary - 1))
                start = boundary

        return split_points


class SplitManager:
    """Manages document splitting process"""

    def __init__(self, config=None):
        self.strategy = config.split_strategy

    def determine_split_points(self, config) -> list[SplitPoint]:
        """Determine where to split the document"""
        return self.strategy.determine_split_points(config)

    def estimate_part_complexity(self, split_point: SplitPoint) -> float:
        """Estimate the complexity of a document part"""
        # Simple estimation based on page count for now
        return (
            split_point.end_page - split_point.start_page + 1
        ) * split_point.estimated_complexity
