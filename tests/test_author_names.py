import asyncio
import json
import threading
import time
import unittest
from types import SimpleNamespace

from babeldoc.rust_translation_service import RustTranslatorService


class Gateway:
    def __init__(self, *replies):
        self.replies = iter(replies)
        self.requests = []
        self.store = {}
        self.cache = SimpleNamespace(get=self.store.get, set=self.store.__setitem__)

    def llm_translate(self, prompt, **kwargs):
        batch = json.loads(prompt.rsplit('## Here is the input:', 1)[1])
        self.requests.append((batch, prompt, kwargs))
        reply = next(self.replies)
        if isinstance(reply, BaseException):
            raise reply
        if callable(reply):
            return reply()
        if isinstance(reply, str):
            return reply
        return json.dumps([{'id': i, 'output': text} for i, text in reply])


class AuthorNamesTest(unittest.TestCase):
    names = ['Claire Pike', 'R. Lane', 'Alex Frost']
    zh = ['克莱尔·派克', '莱恩', '亚历克斯·弗罗斯特']

    def run_group(self, gateway, title='Rainfall patterns', **options):
        service = RustTranslatorService(gateway)
        return service.translate_author_names(self.names, title, 'School of Earth Sciences',
                                              'zh-CN', {}, {}, **options)

    def test_first_middle_last_multiple_or_all_echoed_only_retry_missing_ids(self):
        for bad in [[], [0], [1], [2], [0, 2], [0, 1, 2]]:
            with self.subTest(bad=bad):
                first = [(i, self.names[i] if i in bad else self.zh[i]) for i in reversed(range(3))]
                gateway = Gateway(first, [(i, self.zh[i]) for i in bad])
                self.assertEqual(self.run_group(gateway), self.zh)
                self.assertEqual(len(gateway.requests), 1 + bool(bad))
                if not bad:
                    continue
                batch, prompt, options = gateway.requests[1]
                self.assertEqual([item['id'] for item in batch], bad)
                self.assertIn('School of Earth Sciences', prompt)
                self.assertIn('Rainfall patterns', prompt)
                self.assertTrue(options['ignore_cache'])
                self.assertEqual(self.run_group(gateway), self.zh)
                self.assertEqual(len(gateway.requests), 2)

    def test_manual_precedence_and_no_automatic_constraints_on_repair(self):
        gateway = Gateway([(1, self.names[1])], [(1, self.zh[1])])
        service = RustTranslatorService(gateway)
        result = service.translate_author_names(
            self.names, 'Rainfall patterns', 'North Coast University', 'zh-CN',
            {self.names[0]: self.names[0], self.names[2]: self.zh[2]},
            {self.names[0]: self.names[0], self.names[1]: '蓝恩'},
        )
        self.assertEqual(result, [self.names[0], *self.zh[1:]])
        self.assertEqual([[r['id'] for r in b] for b, _, _ in gateway.requests], [[1], [1]])
        self.assertIn('蓝恩', gateway.requests[0][1])
        self.assertNotIn('蓝恩', gateway.requests[1][1])
        self.assertIn(self.zh[2], gateway.requests[1][1])

    def test_broken_ids_explanations_and_exceptions_fall_back_per_person(self):
        for bad in [[(0, self.zh[0]), (1, '莱恩'), (1, '赖恩'), (2, '')],
                    [(0, self.zh[0]), (False, '忽略'), (7, '忽略'), (2, '译名为李明')],
                    [(0, self.zh[0]), (1, '抱歉无法翻译'), (2, '<b>姓名</b>')]]:
            gateway = Gateway(bad, RuntimeError('offline'))
            self.assertEqual(self.run_group(gateway), [self.zh[0], *self.names[1:]])
            self.assertEqual([i['id'] for i in gateway.requests[-1][0]], [1, 2])
        self.assertEqual(self.run_group(Gateway('not json', None)), self.names)
        self.assertEqual(self.run_group(Gateway(TimeoutError(), '[]')), self.names)

    def test_cache_is_rechecked_and_scoped_to_article(self):
        gateway = Gateway(list(enumerate(self.zh)), [(1, '蓝恩')], list(enumerate(self.zh)))
        self.assertEqual(self.run_group(gateway), self.zh)
        key, = gateway.store
        gateway.store[key] = json.dumps([{'id': i, 'output': self.names[i] if i == 1 else v}
                                         for i, v in enumerate(self.zh)])
        self.assertEqual(self.run_group(gateway), [self.zh[0], '蓝恩', self.zh[2]])
        self.assertEqual(self.run_group(gateway, title='Ocean temperatures'), self.zh)
        self.assertEqual([len(b) for b, _, _ in gateway.requests], [3, 1, 3])

    def test_timeout_cannot_hold_up_output_or_swallow_cancel(self):
        release = threading.Event()
        try:
            gateway = Gateway(lambda: release.wait(4), lambda: release.wait(4))
            start = time.monotonic()
            self.assertEqual(self.run_group(gateway, timeout=0.05), self.names)
            self.assertLess(time.monotonic() - start, 1)
            self.assertEqual(len(gateway.requests), 2)
        finally:
            release.set()
        with self.assertRaises(asyncio.CancelledError):
            self.run_group(Gateway(asyncio.CancelledError()))
