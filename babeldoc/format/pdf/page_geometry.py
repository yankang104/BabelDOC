"""Page bounds shared by text selection and link projection."""

import pymupdf


def visible_page_box(page: pymupdf.Page) -> pymupdf.Rect:
    """Return the displayed area in native, unrotated PDF user space."""
    crop = page.cropbox
    media = page.mediabox
    return pymupdf.Rect(crop.x0, media.y1 - crop.y1, crop.x1, media.y1 - crop.y0) & media


def original_crops(doc: pymupdf.Document) -> dict[int, tuple[float, ...]]:
    """Capture effective clipping before input preparation removes the page boxes."""
    crops = {}
    for page in doc:
        visible = visible_page_box(page)
        if visible != page.mediabox and not visible.is_empty:
            crops[page.number] = tuple(visible)
    return crops
