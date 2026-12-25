"""Direct layout uses physical bibliography regions before paragraph finding."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from babeldoc.docvision import reference_layout as refs


def line(text, x, y, label="plain text"):
    return refs._ReferenceLine(text, label, (x, y, x + 190, y + 9), y + 7, 1)


def project(rows):
    predictions = [
        (SimpleNamespace(page_number=i), SimpleNamespace(boxes=[], names={0: "plain text"}))
        for i in range(len(rows))
    ]
    pdf = [SimpleNamespace(cropbox=SimpleNamespace(width=600)) for _ in rows]
    with patch.object(refs, "_records", side_effect=rows):
        output = list(refs.group_reference_regions(iter(predictions), pdf, lambda: None))
    assert all(not result.boxes and len(result.names) == 1 for _, result in predictions)
    return [
        [(result.names[box.cls], box.xyxy) for box in result.boxes]
        for _, result in output
    ]


class ReferenceRegionTests(unittest.TestCase):
    def test_alternating_running_headers_do_not_become_reference_continuations(self):
        for first, second in [
            ("Research Journal 2024, 12(3), 4–19", "Research Journal 2024, 12(3), 4–19"),
            ("Vol. 27 | OPTICS 3834", "Vol. 27 | OPTICS 3836"),
            ("LEE et al.: OPTICAL FIBER STRUCTURE", "LEE et al.: OPTICAL FIBER STRUCTURE"),
        ]:
            with self.subTest(first=first):
                result = project([
                    [line(first, 40, 30, "abandon"), line("Methods", 40, 70, "title")],
                    [line("References", 40, 70, "title"), line("1. A. Lee. Some work.", 40, 100)],
                    [line(second, 245, 30, "abandon"), line("https://doi.org/10.1000/abc", 55, 70),
                     line("2. Q. Lee. More work.", 40, 100)],
                ])
                self.assertEqual(result[0], [])
                self.assertEqual(result[2][0], ("reference_entry:1:1", (55, 70, 245, 79)))
                self.assertEqual(result[2][1][0], "reference_entry:2:0")

    def test_heading_does_not_capture_later_appendix_or_ordinary_numbered_prose(self):
        result = project([
            [line("1. Test setup.", 40, 70), line("2. Next step.", 40, 90)],
            [line("References", 40, 70, "title"), line("1. A. Lee. A paper.", 40, 90),
             line("Appendix A", 40, 140, "title"), line("1. New experiment.", 40, 160)],
        ])
        self.assertEqual(result, [[], [("reference_entry:1:0", (40, 90, 230, 99))]])

    def test_continuation_page_selected_without_the_heading(self):
        rows = [line(f"[{i}] A. Miller and L. Doe. A useful method. CVPR, 2020.", 40, y)
                for i, y in enumerate((65, 100, 135), 25)]
        self.assertEqual([k for k, _ in project([rows])[0]],
                         [f"reference_entry:{i}:0" for i in range(1, 4)])

    def test_citation_numbers_in_prose_do_not_establish_a_bibliography(self):
        rows = [line(f"[{i}] argues that the sample is representative.", 40, y)
                for i, y in enumerate((65, 100, 135), 25)]
        self.assertEqual(project([rows]), [[]])
