"""Audit numbered references and PDF links without invoking a translator.

Run `python tests/manual_pdf_layout_audit.py source.pdf mono.pdf --dual dual.pdf`.
The optional bilingual file must have two horizontal panels per page. Only
unambiguous bracketed citations with a numbered bibliography get a row check.
The audit reads the finished PDFs independently of the production resolver.
"""

import argparse
import json
import re
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import pymupdf as pdf

_HEADING = re.compile(
    r"(?:\d+(?:\.\d+)*[.)]?\s+)?(?:references(?: and (?:notes|links)| cited)?|"
    r"bibliography|reference list|works cited|literature cited|参考文献)\s*[.:：]?",
    re.I,
)
_END = re.compile(
    r"(?:appendix(?:\s+\w+)?|appendices|acknowledge?ments?|附录)\s*[:：]?", re.I
)
_LABEL = re.compile(r"\[\s*\d+\s*\]|\(\s*\d+\s*\)|\d+[.)](?=\s|$)")


@dataclass
class Entry:
    label: str
    page: int
    box: pdf.Rect

    @property
    def number(self):
        return int(self.label.strip("[].()"))

    @property
    def style(self):
        return re.sub(r"\d+", "", self.label)


def _candidates(doc, panels):
    active = [False] * panels
    entries = [[] for _ in active]
    for page in doc:
        for block in page.get_text(
            "dict", flags=pdf.TEXTFLAGS_DICT & ~pdf.TEXT_PRESERVE_IMAGES
        )["blocks"]:
            for line in block.get("lines", []):
                box = pdf.Rect(line["bbox"])
                side = int(panels == 2 and box.x0 >= page.rect.width / 2)
                text = "".join(s["text"] for s in line["spans"]).strip()
                if _HEADING.fullmatch(text):
                    active[side] = True
                elif _END.fullmatch(text):
                    active[side] = False
                elif active[side] and (match := _LABEL.match(text)):
                    label = "".join(match[0].split())
                    entries[side].append(Entry(label, page.number, box))
    return entries


def _reading_order(candidates, style):
    # Group by column before sorting by baseline. A right-aligned two-digit
    # label can start a digit-width to the left of a single-digit one. Years,
    # volumes and page numbers on continuation lines have the body indent.
    ordered = sorted(
        (e for e in candidates if e.style == style), key=lambda e: (e.page, e.box.x0)
    )
    columns = []
    for entry in ordered:
        if columns and columns[-1][0].page == entry.page:
            first = columns[-1][0].box
            delta = (entry.box.x0 - first.x0) / max(first.height, entry.box.height, 1)
            if delta <= 0.9:
                columns[-1].append(entry)
                continue
            if delta < 4:
                continue
        columns.append([entry])
    result = []
    for column in columns:
        column.sort(key=lambda e: e.box.y0)
        for a, b in zip(column, column[1:], strict=False):
            if b.box.y0 - a.box.y0 < 0.5 * min(a.box.height, b.box.height):
                raise ValueError(
                    f"overlapping reference labels {a.label} and {b.label} on page {b.page + 1}"
                )
        result.extend(column)
    return result


def _internal(links):
    # Named publisher destinations can be serialized as ordinary GoTo actions.
    return Counter(
        link["page"]
        for link in links
        if link["kind"] in (pdf.LINK_GOTO, pdf.LINK_NAMED) and link.get("page", -1) >= 0
    )


def _external(links):
    return Counter(link["uri"] for link in links if link["kind"] == pdf.LINK_URI)


def _check_citation(text, link, entries, unique):
    # A range can have two separate clickable endpoints such as '[3–' and '–5]'.
    numbers = re.findall(r"\d+", text)
    if len(numbers) != 1 or not ("[" in text or "]" in text):
        return 0
    number = int(numbers[0])
    if number not in unique:
        return 0
    point = link["to"]
    nearby = [
        e
        for e in entries
        if e.page == link["page"] and abs(e.box.x0 - point.x) < 2 * e.box.height
    ]
    nearest = min(nearby, key=lambda e: abs(e.box.y0 - point.y), default=None)
    if nearest is None or abs(nearest.box.y0 - point.y) > nearest.box.height:
        raise ValueError(
            f"citation {number} misses the list on page {link['page'] + 1}"
        )
    if nearest.number != number:
        raise ValueError(
            f"citation {number} points to {nearest.label} on page {link['page'] + 1}"
        )
    return 1


def _check_output(source, doc, expected, style, panels):
    if len(doc) != len(source):
        raise ValueError("page count changed")
    lists = [_reading_order(c, style) for c in _candidates(doc, panels)]
    unique = {
        n for n, count in Counter(e.number for e in expected).items() if count == 1
    }
    for side, entries in enumerate(lists):
        labels = [e.label for e in entries]
        if labels != [e.label for e in expected]:
            raise ValueError(f"reference labels changed in panel {side + 1}: {labels}")
    checked = 0
    for page in doc:
        original = source[page.number]
        if panels == 2 and abs(page.rect.width - original.rect.width * 2) > 0.1:
            raise ValueError(f"expected side-by-side panels on page {page.number + 1}")
        page.get_pixmap(matrix=pdf.Matrix(0.65, 0.65))
        before = original.get_links()
        links = page.get_links()
        text_page = page.get_textpage()
        for side, entries in enumerate(lists):
            group = [
                l
                for l in links
                if panels == 1 or (l["from"].x0 >= page.rect.width / 2) == side
            ]
            where = f"page {page.number + 1}, panel {side + 1}"
            if missing := _internal(before) - _internal(group):
                raise ValueError(f"missing internal links on {where}: {missing}")
            if (
                _external(before) - _external(group)
                or _external(group).keys() - _external(before).keys()
            ):
                raise ValueError(f"URI mismatch on {where}")
            for link in group:
                rect = link["from"]
                if not rect.intersects(page.rect):
                    raise ValueError(f"empty or invisible link on {where}")
                if link["kind"] != pdf.LINK_GOTO:
                    continue
                if not 0 <= link["page"] < len(doc):
                    raise ValueError(f"invalid destination on {where}")
                if (
                    panels == 2
                    and (link["to"].x >= doc[link["page"]].rect.width / 2) != side
                ):
                    raise ValueError(f"link to opposite panel on {where}")
                if unique:
                    rect = rect * page.derotation_matrix
                    text = page.get_textbox(
                        rect + (-0.5, -0.8, 0.5, 0.8), textpage=text_page
                    )
                    checked += _check_citation(text, link, entries, unique)
    return checked


def audit(source, mono, dual=None):
    with ExitStack() as stack:
        original = stack.enter_context(pdf.open(source))
        candidates = _candidates(original, 1)[0]
        styles = Counter(e.style for e in candidates)
        style = styles.most_common(1)[0][0] if styles else None
        expected = _reading_order(candidates, style)
        report = {"pages": len(original), "references": len(expected)}
        for key, path, panels in [("mono", mono, 1), ("dual", dual, 2)]:
            if path is not None:
                output = stack.enter_context(pdf.open(path))
                report[f"{key}_citations_checked"] = _check_output(
                    original, output, expected, style, panels
                )
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("mono", type=Path)
    parser.add_argument("--dual", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.source, args.mono, args.dual), indent=2))
