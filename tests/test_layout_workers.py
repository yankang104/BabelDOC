import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from babeldoc.docvision import doclayout


class LayoutWorkersTest(unittest.TestCase):
    def test_second_page_can_finish_first_without_reordering_or_reading_ahead(self):
        model = doclayout.OnnxModel.__new__(doclayout.OnnxModel)
        model.lock = threading.Lock()
        model.parallel_pages = True
        caller = threading.get_ident()
        rendered = []
        second_ready = threading.Event()

        def raster(number, *_args, **_kwargs):
            self.assertEqual(threading.get_ident(), caller)
            rendered.append(number)
            return SimpleNamespace(image=np.full((1, 1, 3), number))

        def predict(image, geometry):
            self.assertTrue(np.shares_memory(image, geometry.image))
            number = image[0, 0, 0]
            if number == 0:
                self.assertTrue(second_ready.wait(2))
            elif number == 1:
                second_ready.set()
            return [number]

        model.predict = predict
        pages = [SimpleNamespace(page_number=i) for i in range(4)]
        config = SimpleNamespace(raise_if_cancelled=lambda: None)
        with patch.object(doclayout, "with_target_long_edge", raster):
            output = model.handle_document(pages, range(4), config, lambda *_args: None)
            self.assertEqual(next(output), (pages[0], 0))
            self.assertEqual(rendered, [0, 1])
            self.assertEqual(list(output), list(zip(pages[1:], range(1, 4), strict=True)))
