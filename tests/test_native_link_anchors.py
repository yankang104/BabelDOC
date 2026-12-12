import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import pymupdf

from babeldoc import _rust_il


class NativeLinkAnchorTest(TestCase):
    def test_only_glyphs_under_each_source_link_get_its_id(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "links.pdf"
            with pymupdf.open() as pdf:
                page = pdf.new_page(width=260, height=150)
                page.insert_text((25, 50), "Fig. 3(c), see [28] and [28].", fontsize=12)
                rectangles = [page.search_for("3")[0], *page.search_for("28")]
                anchors = [
                    [0, index, rect.x0, 150 - rect.y1, rect.x1, 150 - rect.y0]
                    for index, rect in enumerate(rectangles)
                ]
                pdf.save(path)
            document = _rust_il.parse_prepared_pdf(str(path), json.dumps({"link_anchors": anchors}))
            characters = json.loads(document.parser_artifact_json())["pages"][0]["ungrouped_characters"]
            for index, expected in enumerate(("3", "28", "28")):
                bound = [c["payload"]["SourceGlyph"]["decode"]["Decoded"]["text"]
                         for c in characters if c["link_anchor_id"] == index]
                self.assertEqual("".join(bound), expected)
