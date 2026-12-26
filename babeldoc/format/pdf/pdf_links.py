"""Keep PDF link actions and their glyph locations across reflow and page assembly.

All rectangles and destinations in this module use native, unrotated PDF user
space. The writer's actual Form XObject matrices place them in a bilingual spread.
"""

import logging
import math
import re
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urljoin

import pymupdf as pdf

from babeldoc.format.pdf.page_geometry import visible_page_box

logger = logging.getLogger(__name__)
_DEST = re.compile(r"^\[\s*(\d+)(?:\s+\d+\s+R)?\s*/(\w+)(.*?)\]\s*$", re.S)


def _array(doc, item):
    kind, value = item
    if kind == "xref":
        value = doc.xref_object(int(value.split()[0]))
    if not value.startswith("[") or not value.endswith("]"):
        return []
    try:
        values = [float(token) for token in value[1:-1].split()]
        return values if all(map(math.isfinite, values)) else []
    except ValueError:
        return []


@dataclass(frozen=True)
class Destination:
    page: int
    point: tuple[float, float]
    zoom: float
    view: str = ""  # Preserve explicit Fit views on single-panel pages.


@dataclass
class Link:
    area: pdf.Rect
    action: str | Destination
    has_text: bool = False
    inferred: bool = False


def _named_array(doc, name, is_name):
    # resolve_names normalizes /Fit and /FitH to a pair of coordinates. Read
    # the actual destination array to preserve the publisher's view and zoom.
    mu = pdf.mupdf
    target = mu.pdf_lookup_dest(
        mu.pdf_document_from_fz_document(doc),
        mu.pdf_new_name(name) if is_name else mu.pdf_new_text_string(name),
    )
    if target.pdf_is_dict():
        target = mu.pdf_dict_gets(target, "D")
    return mu.pdf_sprint_obj(None, 0, target, 1, 0)[0] if target.pdf_is_array() else ""


def _action(doc, xref, page_numbers, names, uri_base):
    kind = doc.xref_get_key(xref, "A/S")[1]
    if kind == "/URI":
        typ, uri = doc.xref_get_key(xref, "A/URI")
        return urljoin(uri_base, uri) if typ == "string" and uri else None
    if kind not in ("null", "/GoTo"):
        return None
    typ, value = doc.xref_get_key(xref, "A/D" if kind == "/GoTo" else "Dest")
    if typ in ("name", "string"):
        name = value.removeprefix("/") if typ == "name" else value
        key = (typ, name)
        if key not in names:
            names[key] = _named_array(doc, name, typ == "name")
        value = names[key]
    elif typ == "xref":
        value = doc.xref_object(int(value.split()[0]))
    match = _DEST.match(value)
    if not match:
        return None
    ref, mode, rest = match.groups()
    number = page_numbers.get(int(ref)) if " R" in value[: match.start(2)] else int(ref)
    if number is None or not 0 <= number < len(doc):
        return None
    box = doc[number].mediabox
    x, y, zoom = box.x0, box.y1, 0.0
    try:
        args = [
            None if coordinate == "null" else float(coordinate)
            for coordinate in rest.split()
        ]
        if not all(math.isfinite(v) for v in args if v is not None):
            return None
        if mode == "XYZ" and len(args) == 3:
            x, y, zoom = [
                default if n is None else n
                for n, default in zip(args, (x, y, zoom), strict=True)
            ]
        elif mode in ("Fit", "FitB") and not args:
            pass
        elif mode in ("FitH", "FitBH") and len(args) == 1:
            y = y if args[0] is None else args[0]
        elif mode in ("FitV", "FitBV") and len(args) == 1:
            x = x if args[0] is None else args[0]
        elif mode == "FitR" and len(args) == 4 and None not in args:
            x, y = args[0], args[3]
        else:
            return None
    except ValueError:
        return None
    view = f"/{mode}{rest}" if mode != "XYZ" or None in args[:2] else ""
    return Destination(number, (x, y), zoom, view)


def _reference_text(page):
    """Collect line text and layout evidence without materializing glyph boxes."""
    flags = pdf.TEXTFLAGS_RAWDICT & ~pdf.TEXT_PRESERVE_IMAGES
    previous = None
    for block in page.get_text("dict", flags=flags)["blocks"]:
        lines = block.get("lines", ())
        for i, line in enumerate(lines):
            spans = line["spans"]
            text = "".join(span["text"] for span in spans)
            if not text.strip():
                continue
            # Preserve character offsets. A change to smaller title type is
            # informative only if it falls exactly after a complete label.
            label_end = None
            if len(spans) > 1:
                lead, body = spans[:2]
                if (
                    0.65 * lead["size"] <= body["size"] <= 0.9 * lead["size"]
                    and abs(lead["origin"][1] - body["origin"][1]) < 0.25 * lead["size"]
                ):
                    label_end = len(lead["text"].rstrip())
            continuation = False
            if previous and line["dir"] == previous["dir"] == (1.0, 0.0):
                last, first = previous["spans"][-1], spans[0]
                em = max(last["size"], first["size"])
                dy = first["origin"][1] - last["origin"][1]
                continuation = (
                    0.75 * em <= dy <= 1.8 * em
                    and min(last["size"], first["size"]) >= 0.9 * em
                    and abs(line["bbox"][0] - previous["bbox"][0]) <= 2 * em
                )
            previous = line
            # Publishers sometimes paint the caption label and description
            # separately on the same baseline. A trailing tab describes the
            # gap without changing any of the original character offsets.
            if i + 1 < len(lines) and text.rstrip().endswith("."):
                following = lines[i + 1]
                last = line["spans"][-1]
                first = following["spans"][0]
                em = min(last["size"], first["size"])
                gap = following["bbox"][0] - line["bbox"][2]
                if (0 < gap <= 3 * em and
                        abs(last["origin"][1] - first["origin"][1]) <= 0.25 * em):
                    text += "\t"
            yield text, label_end, continuation


def _source_lines(page, *, with_text=False):
    # get_text returns unrotated, crop-relative coordinates. Removing Rotate on
    # this in-memory source also yields the real crop-aware transformation matrix.
    rotation = page.rotation
    try:
        if rotation:
            page.set_rotation(0)
        to_pdf = ~page.transformation_matrix
        flags = pdf.TEXTFLAGS_RAWDICT & ~pdf.TEXT_PRESERVE_IMAGES
        lines = []
        for block in page.get_text("rawdict", flags=flags)["blocks"]:
            for line in block.get("lines", ()):
                if with_text:
                    content = [char for span in line["spans"] for char in span["chars"]]
                    text = "".join(char["c"] for char in content)
                    if text.strip():
                        boxes = [
                            pdf.Rect(char["bbox"]) * to_pdf
                            for char in content for _ in char["c"]
                        ]
                        lines.append((text, boxes))
                    continue
                chars = [
                    pdf.Rect(char["bbox"]) * to_pdf
                    for span in line["spans"]
                    for char in span["chars"]
                    if char["c"].strip() and not pdf.Rect(char["bbox"]).is_empty
                ]
                if chars:
                    lines.append(chars)
        return lines
    finally:
        if rotation:
            page.set_rotation(rotation)


def _target_glyph(point, lines):
    # Publishers commonly put the destination a few points above the first glyph.
    # A destination in a diagram or the middle of a line retains its page point.
    x, y = point
    ranked = []
    for chars in lines:
        first = chars[0]
        dx, dy = abs(x - first.x0), y - first.y1
        if (
            dx <= max(1.5, first.width * 0.45)
            and -first.height * 0.5 <= dy <= first.height
        ):
            ranked.append((math.hypot(dx, dy), first))
    ranked.sort(key=lambda entry: entry[0])
    if not ranked or (len(ranked) > 1 and ranked[1][0] - ranked[0][0] < 0.5):
        return None
    return ranked[0][1]


def _text_coverage(area, lines):
    """Find the strongest glyph overlap, stopping once a majority is covered."""
    area_size = area.get_area()
    strongest = 0.0
    for line_box, chars in lines:
        if not area.intersects(line_box):
            continue
        for char in chars:
            w = min(area.x1, char.x1) - max(area.x0, char.x0)
            h = min(area.y1, char.y1) - max(area.y0, char.y0)
            if w > 0 and h > 0:
                strongest = max(strongest, w * h / min(area_size, char.get_area()))
                if strongest >= 0.5:
                    return strongest
    return strongest


def _graphic_boxes(page):
    rotation = page.rotation
    try:
        if rotation:
            page.set_rotation(0)
        to_pdf = ~page.transformation_matrix
        return [
            pdf.Rect(bounds) * to_pdf
            for kind, bounds in page.get_bboxlog()
            if kind in ("fill-path", "fill-image")
        ]
    finally:
        if rotation:
            page.set_rotation(rotation)


def _hotspots(boxes, centers=()):
    """Group ink by line, then join adjacent letters across ordinary side bearings."""
    rows = []
    # Tall glyphs establish each line before a dot or a comma is assigned to it.
    for box in sorted(map(pdf.Rect, boxes), key=lambda b: (-b.height, -b.y1, b.x0)):
        for envelope, row in rows:
            overlap = min(box.y1, envelope.y1) - max(box.y0, envelope.y0)
            if overlap >= 0.5 * min(box.height, envelope.height):
                row.append(box)
                envelope.include_rect(box)
                break
        else:
            rows.append((pdf.Rect(box), [box]))
    result = []
    for envelope, row in rows:
        run = None
        for box in sorted(row, key=lambda b: b.x0):
            if run is not None:
                gap = box.x0 - run.x1
                if gap <= min(3.0, 0.28 * envelope.height):
                    i = bisect_left(centers, (run.x1 + 0.02,))
                    j = bisect_left(centers, (box.x0 - 0.02,))
                    if not any(
                        envelope.y0 <= c[1] <= envelope.y1 for c in centers[i:j]
                    ):
                        run.include_rect(box)
                        continue
            run = pdf.Rect(box)
            result.append(run)
    return result


def _isolated_stop(area, centers):
    # A translated "Fig." can leave the abbreviation stop after an unrelated
    # citation. Require positive evidence of a stop and no other visible glyph.
    left = bisect_left(centers, (area.x0,))
    right = bisect_left(centers, (area.x1,))
    return {ch for _, y, ch in centers[left:right] if area.y0 <= y <= area.y1} == {"."}


def _auto_cross_references(doc, state, next_id):
    """Bind the Rust resolver's character ranges to native PDF coordinates."""
    from babeldoc._rust_il import resolve_cross_references

    # Retain only strings across pages. A second pass projects requested spans
    # one page at a time, bounding memory even for book-length inputs.
    texts = []
    offsets = []
    label_ends = {}
    continuations = set()
    for page in doc:
        offsets.append(len(texts))
        for text, label_end, continuation in _reference_text(page):
            if label_end is not None:
                label_ends[len(texts)] = label_end
            if continuation:
                continuations.add(len(texts))
            texts.append(text)
    matches = resolve_cross_references(texts, label_ends, continuations)
    requested = defaultdict(set)
    for line, start, end, target, at in matches:
        requested[line].add((start, end))
        requested[target].add((at, at + 1))
    locations = {}
    offsets.append(len(texts))
    for page_number, offset in enumerate(offsets[:-1]):
        if not any(i in requested for i in range(offset, offsets[page_number + 1])):
            continue
        for i, (text, boxes) in enumerate(_source_lines(doc[page_number], with_text=True), offset):
            if i >= offsets[page_number + 1] or texts[i] not in (text, text + "\t"):
                continue
            for start, end in requested.get(i, ()):
                area = pdf.Rect()
                for box in boxes[start:end]:
                    if not box.is_empty:
                        area.include_rect(box)
                if not area.is_empty:
                    locations[i, start, end] = page_number, area
    for line, start, end, target, at in matches:
        source = locations.get((line, start, end))
        dest = locations.get((target, at, at + 1))
        if not source or not dest:
            continue
        number, area = source
        # A publisher may have annotated only the digits inside a longer label.
        if any((area & old.area).get_area() > 0.15 * min(area.get_area(), old.area.get_area())
               for old in state.links.get(number, {}).values()):
            continue
        target_page, glyph = dest
        action = Destination(target_page, (glyph.x0, glyph.y1 + 0.1), 0.0)
        state.links[number][next_id] = Link(area, action, has_text=True, inferred=True)
        next_id += 1
        if action not in state.destinations:
            anchor_id = -len(state.destinations) - 1
            state.destination_anchors[target_page][anchor_id] = glyph
            state.destinations[action] = anchor_id, glyph


def _number(value):
    # PDF numbers have no exponential notation.
    return f"{value:.6f}".rstrip("0").rstrip(".") or "0"


class PdfLinks:
    def __init__(self):
        self.page_count = 0
        self.links = defaultdict(dict)
        self.destinations = {}
        self.destination_anchors = defaultdict(dict)
        self.rendered = defaultdict(set)
        self._part_records = {}
        self.spreads = {}

    @classmethod
    def capture(cls, path):
        state = cls()
        with pdf.open(path) as doc:
            state.page_count = len(doc)
            page_numbers = {doc.page_xref(n): n for n in range(len(doc))}
            base_type, base = doc.xref_get_key(doc.pdf_catalog(), "URI/Base")
            uri_base = base if base_type == "string" else ""
            names = {}
            destinations = defaultdict(set)
            next_id = 1
            for page in doc:
                for xref, typ, _ in page.annot_xrefs():
                    if typ != pdf.PDF_ANNOT_LINK or not xref:
                        continue
                    try:
                        action = _action(doc, xref, page_numbers, names, uri_base)
                    except (ValueError, RuntimeError, pdf.mupdf.FzErrorBase):
                        logger.warning(
                            "Skipping invalid PDF link action at xref %s", xref
                        )
                        continue
                    area = _array(doc, doc.xref_get_key(xref, "Rect"))
                    if action is None or len(area) != 4:
                        continue
                    rect = pdf.Rect(area).normalize() & visible_page_box(page)
                    if rect.is_empty:
                        continue
                    state.links[page.number][next_id] = Link(rect, action)
                    next_id += 1
                    if isinstance(action, Destination) and not action.view:
                        destinations[action.page].add(action)
            for number in sorted(state.links.keys() | destinations.keys()):
                lines = _source_lines(doc[number])
                bounded_lines = []
                for chars in lines:
                    bounds = pdf.Rect(chars[0])
                    for char in chars[1:]:
                        bounds.include_rect(char)
                    bounded_lines.append((bounds, chars))
                graphics = None
                for link in state.links.get(number, {}).values():
                    coverage = _text_coverage(link.area, bounded_lines)
                    link.has_text = coverage > 0.15
                    # A badge beside an author can graze the last letter. Only
                    # scan the display list for ambiguous overlaps, once per page.
                    if link.has_text and coverage < 0.5:
                        if graphics is None:
                            graphics = _graphic_boxes(doc[number])
                        center = (link.area.tl + link.area.br) / 2
                        # Publishers can round the border just inside the artwork.
                        bounds = link.area + (-0.5, -0.5, 0.5, 0.5)
                        if any(center in box and box in bounds for box in graphics):
                            link.has_text = False
                for dest in sorted(
                    destinations.get(number, ()), key=lambda d: (d.point, d.zoom)
                ):
                    glyph = _target_glyph(dest.point, lines)
                    if glyph is not None:
                        # Negative IDs project a destination to its typeset paragraph.
                        anchor_id = -len(state.destinations) - 1
                        state.destination_anchors[number][anchor_id] = glyph
                        state.destinations[dest] = (anchor_id, glyph)
            _auto_cross_references(doc, state, next_id)
        return state

    def internal_destinations(self):
        return {
            anchor: (self.destinations[link.action][0] if link.action in self.destinations else None, link.action.page)
            for links in self.links.values()
            for anchor, link in links.items()
            if link.has_text and isinstance(link.action, Destination)
        }

    def anchors(self, offset, count):
        rows = []
        for number in range(offset, offset + count):
            rows.extend(
                [number - offset, i, *link.area]
                for i, link in self.links.get(number, {}).items()
                if link.has_text
            )
            rows.extend(
                [number - offset, i, *box]
                for i, box in self.destination_anchors.get(number, {}).items()
            )
        return rows

    def record_boxes(self, offset, records):
        # Each callback is the complete result of one writer attempt for this
        # part. A checked-font retry can drop a glyph that the earlier pass drew.
        for key in self._part_records.get(offset, ()):
            self.rendered.pop(key, None)
        keys = set()
        for page, anchor_id, *bounds in records:
            if (
                len(bounds) == 4
                and all(map(math.isfinite, bounds))
                and not pdf.Rect(bounds).is_empty
            ):
                key = (offset + page, anchor_id)
                keys.add(key)
                self.rendered[key].add(tuple(bounds))
        self._part_records[offset] = keys

    def record_spreads(self, doc, pages, translated_first):
        # show_pdf_page inserts an outer Form for each panel with its final PDF-space
        # Matrix. Reading it handles different CropBoxes, rotations and page widths.
        for page, number in zip(doc, pages, strict=True):
            for ref, _, parent, bounds in page.get_xobjects():
                if parent != 0:
                    continue
                left = (bounds[0] + bounds[2]) * 0.5 < page.rect.width * 0.5
                matrix = _array(doc, doc.xref_get_key(ref, "Matrix"))
                self.spreads[number, left == translated_first] = (
                    pdf.Matrix(matrix) if matrix else pdf.Identity,
                    pdf.Rect(bounds),
                )

    def _point(self, action, translated):
        point = pdf.Point(action.point)
        binding = self.destinations.get(action)
        if translated and binding:
            anchor_id, source = binding
            boxes = self.rendered.get((action.page, anchor_id))
            if boxes:
                first = pdf.Rect(max(boxes, key=lambda b: (b[3], -b[0])))
                point += pdf.Point(first.x0 - source.x0, first.y1 - source.y1)
        return point

    def write(self, path, *, mode, pages, translated_pages, translated_first=False):
        if not self.links:
            return
        path = Path(path)
        panels = {}
        for output_index, number in enumerate(pages):
            for translated in (True,) if mode == "mono" else (False, True):
                page = output_index
                matrix = pdf.Identity
                clip = None
                if mode == "alternating":
                    page = output_index * 2 + (translated != translated_first)
                elif mode == "side_by_side":
                    placement = self.spreads.get((number, translated))
                    if placement is None:
                        continue
                    matrix, clip = placement
                panels[number, translated] = (page, matrix, clip)

        doc = pdf.open(path)
        replacement = None
        try:
            expected = len(pages) * (2 if mode == "alternating" else 1)
            if len(doc) != expected:
                raise ValueError(
                    f"Cannot place PDF links: expected {expected} pages in {path}, found {len(doc)}"
                )
            annotations = defaultdict(dict)
            missing = 0
            for (number, translated), (page, matrix, clip) in panels.items():
                visible = clip if clip is not None else visible_page_box(doc[page])
                centers = None
                for anchor_id, link in self.links.get(number, {}).items():
                    action = link.action
                    if isinstance(action, Destination):
                        target = panels.get((action.page, translated))
                        if target is None:  # The user excluded the destination page.
                            continue
                        target_page, target_matrix, _ = target
                        point = (
                            self._point(
                                action, translated and action.page in translated_pages
                            )
                            * target_matrix
                        )
                        view = action.view if mode != "side_by_side" else ""
                        if not view:
                            view = f"/XYZ {_number(point.x)} {_number(point.y)} {_number(action.zoom)}"
                        action_pdf = (
                            f"/S/GoTo/D[{doc.page_xref(target_page)} 0 R{view}]"
                        )
                    else:
                        action_pdf = f"/S/URI/URI{pdf.get_pdf_str(action)}"
                    if translated and number in translated_pages and link.has_text:
                        boxes = self.rendered.get((number, anchor_id), ())
                        if len(boxes) > 1 and centers is None:
                            to_native = ~matrix
                            # Reflow can insert unanchored spaces inside a citation.
                            # Only non-whitespace glyphs should block a short join.
                            centers = sorted(
                                (*(((b.tl + b.br) / 2) * to_native), ch)
                                for text, line in _source_lines(doc[page], with_text=True)
                                for ch, b in zip(text, line, strict=True)
                                if ch.strip() and not b.is_empty
                            )
                        areas = _hotspots(boxes, centers or ())
                        if link.inferred and len(areas) > 1:
                            areas = [a for a in areas if not _isolated_stop(a, centers)]
                        missing += not areas
                    else:
                        areas = (link.area,)
                    for area in areas:
                        area = (area * matrix) & visible
                        if area.is_empty:
                            continue
                        rectangle = " ".join(map(_number, area))
                        annotations[page][rectangle, action_pdf] = None

            if missing:
                logger.warning(
                    "%s translated link(s) had no identifiable glyphs in %s",
                    missing,
                    path.name,
                )
            for page in doc:
                # The pipeline owns source URI and intra-document links. Keep other
                # annotation types and actions, including widgets, untouched.
                for ref, typ, name in page.annot_xrefs():
                    if typ == pdf.PDF_ANNOT_LINK and (
                        doc.xref_get_key(ref, "A/S")[1] in ("/URI", "/GoTo")
                        or doc.xref_get_key(ref, "Dest")[0] != "null"
                    ):
                        page.delete_link({"xref": ref, "id": name})
                added = []
                for rectangle, action_pdf in annotations[page.number]:
                    ref = doc.get_new_xref()
                    doc.update_object(
                        ref,
                        f"<</Type/Annot/Subtype/Link/Rect[{rectangle}]/Border[0 0 0]/A<<{action_pdf}>>>>",
                    )
                    added.append(f"{ref} 0 R")
                if added:
                    kind, current = doc.xref_get_key(page.xref, "Annots")
                    if kind == "xref":
                        current = doc.xref_object(int(current.split()[0]))
                    prefix = current.rstrip()[:-1] if current.startswith("[") else "["
                    doc.xref_set_key(
                        page.xref, "Annots", f"{prefix} {' '.join(added)}]"
                    )
            with NamedTemporaryFile(
                dir=path.parent, suffix=".pdf", delete=False
            ) as tmp:
                replacement = Path(tmp.name)
            doc.save(replacement, encryption=pdf.PDF_ENCRYPT_KEEP, no_new_id=True)
            doc.close()
            replacement.replace(path)
        finally:
            if not doc.is_closed:
                doc.close()
            if replacement is not None:
                replacement.unlink(missing_ok=True)

    def write_outputs(self, result, config):
        if not self.links:
            return
        translated = {
            n for n in range(self.page_count) if config.should_translate_page(n + 1)
        }
        pages = (
            sorted(translated)
            if config.only_include_translated_page
            else range(self.page_count)
        )
        if config.only_parse_generate_pdf:
            translated = set()
        dual_mode = (
            "alternating" if config.use_alternating_pages_dual else "side_by_side"
        )
        seen = set()
        for prefix in ("", "no_watermark_"):
            for kind, mode in (("mono", "mono"), ("dual", dual_mode)):
                path = getattr(result, f"{prefix}{kind}_pdf_path", None)
                if path and path not in seen:
                    self.write(
                        path,
                        mode=mode,
                        pages=pages,
                        translated_pages=translated,
                        translated_first=config.dual_translate_first,
                    )
                    seen.add(path)
