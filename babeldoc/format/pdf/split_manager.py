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


class PageCountStrategy(BaseSplitStrategy):
    """Split document based on page count"""

    def __init__(self, max_pages_per_part: int = 20):
        self.max_pages_per_part = max_pages_per_part

    def determine_split_points(self, config) -> list[SplitPoint]:
        from pymupdf import Document

        from babeldoc import _rust_il

        def edge_text(page, *, last):
            blocks = page.get_text("blocks", sort=True)
            for block in reversed(blocks) if last else blocks:
                text = block[4].strip()
                if (
                    block[6] == 0
                    and any(letter.isalpha() for letter in text)
                    and _rust_il.is_translation_boundary_prose(text)
                ):
                    return text
            return ""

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
