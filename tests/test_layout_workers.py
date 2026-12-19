import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock
from unittest.mock import patch

import numpy as np
from babeldoc.docvision import doclayout
from babeldoc.docvision import rpc_doclayout6
from babeldoc.docvision import rpc_doclayout7
from babeldoc.docvision import rpc_doclayout8
from babeldoc.docvision.base_doclayout import YoloResult
from babeldoc.rust_layout_service import LayoutService
from babeldoc.rust_layout_service import PageProjection
from babeldoc.rust_layout_service import needs_characters
from babeldoc.rust_layout_service import project_result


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


class LayoutInputsTest(unittest.TestCase):
    def test_multiple_boxes_share_one_page_lookup(self):
        pdf = MagicMock()
        pdf.__getitem__.return_value.mediabox_size = SimpleNamespace(x=600, y=800)
        layouts = YoloResult(
            names={0: "body"},
            boxes_data=np.array([[1, 2, 3, 4, 1, 0], [5, 6, 7, 8, 0.5, 0]], dtype=np.float32),
        )
        index, dimensions, boxes = project_result(PageProjection(3), layouts, pdf, 1)
        self.assertEqual((index, dimensions, len(boxes)), (1, (600, 800), 2))
        pdf.__getitem__.assert_called_once_with(3)

    def test_image_only_models_accept_page_numbers(self):
        class ImageModel:
            def handle_document(self, pages, *_):
                yield pages[0], YoloResult(names={}, boxes=[])

        onnx = doclayout.OnnxModel.__new__(doclayout.OnnxModel)
        self.assertFalse(needs_characters(onnx))
        service = LayoutService(SimpleNamespace(doc_layout_model=ImageModel()), None)
        self.assertFalse(service.characters)
        service.begin([(0, None)])
        self.assertIs(type(service.pages[0]), PageProjection)
        self.assertEqual(service.next_page(), (0, None, []))
        service.close()

    def test_rpc7_sends_character_lines_without_font_mapping(self):
        model = rpc_doclayout7.RpcDocLayoutModel()
        service = LayoutService(SimpleNamespace(doc_layout_model=model, debug=False), [None])
        service.flag = SimpleNamespace(checkpoint=lambda: None)
        self.assertTrue(service.characters)
        service.begin([(0, [(True, (1, 2, 6, 9), "A", False)])])
        raster = SimpleNamespace(samples=bytes(12), height=2, width=2)
        with (
            patch.object(rpc_doclayout7, "get_no_rotation_img", return_value=raster),
            patch.object(rpc_doclayout7, "predict_layout", return_value=[]) as predict,
        ):
            self.assertEqual(service.next_page(), (0, None, []))
            self.assertEqual([line.text for line in predict.call_args.kwargs["lines"]], ["A"])
        service.close()
        self.assertFalse(hasattr(model, "font_mapper"))

    def test_rpc8_skips_characters_and_mapping_without_line_extraction(self):
        model = rpc_doclayout8.RpcDocLayoutModel("http://localhost")
        service = LayoutService(SimpleNamespace(doc_layout_model=model), None, object())
        self.assertFalse(service.characters)
        service.begin([(0, None)])

        def predict(pages, *_):
            self.assertIsNone(model.font_mapper)
            yield pages[0], YoloResult(names={}, boxes=[])

        with patch.object(model, "handle_document", predict):
            self.assertEqual(service.next_page(), (0, None, []))
        service.close()
        self.assertIsNone(model.font_mapper)

    def test_font_mapping_is_scoped_to_each_document_and_restored_on_close(self):
        for model in (
            rpc_doclayout6.RpcDocLayoutModel(),
            rpc_doclayout8.RpcDocLayoutModel("http://localhost", requires_line_extraction=True),
        ):
            original_mapper = object()
            model.font_mapper = original_mapper

            def predict(pages, *_):
                yield pages[0], YoloResult(names={}, boxes=[])

            with self.subTest(model=type(model)), patch.object(model, "handle_document", predict):
                for finish in (False, True):
                    document_mapper = object()
                    service = LayoutService(SimpleNamespace(doc_layout_model=model), None, document_mapper)
                    self.assertTrue(service.characters)
                    service.begin([(0, [])])
                    self.assertEqual(service.next_page(), (0, None, []))
                    self.assertIs(model.font_mapper, document_mapper)
                    if finish:
                        self.assertIsNone(service.next_page())
                        self.assertIs(model.font_mapper, original_mapper)
                    service.close()
                    self.assertIs(model.font_mapper, original_mapper)
