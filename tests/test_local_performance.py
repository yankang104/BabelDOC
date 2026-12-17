import hashlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from babeldoc.assets import assets
from babeldoc.docvision import layout_cache
from babeldoc.docvision.base_doclayout import YoloResult
from babeldoc.docvision.doclayout import OnnxModel
from babeldoc.docvision.layout_cache import LayoutCache


def test_successful_verification_only_reused_inside_job(tmp_path, monkeypatch):
    path = tmp_path / "asset"
    path.write_bytes(b"expected")
    sha = hashlib.sha3_256(b"expected").hexdigest()
    digest = Mock(wraps=hashlib.file_digest)
    monkeypatch.setattr(hashlib, "file_digest", digest)

    async def check():
        return assets.verify_file(path, sha)

    with assets.verification_scope():
        assert assets.verify_file(path, sha)
        assert assets.run_in_another_thread(check())
        assert digest.call_count == 1
        assert not assets.verify_file(path, "wrong")
        replacement = tmp_path / "replacement"
        replacement.write_bytes(b"modified")
        replacement.replace(path)
        assert not assets.verify_file(path, sha)
        assert not assets.verify_file(path, sha)
        assert digest.call_count == 4
        path.write_bytes(b"expected")
        assert assets.verify_file(path, sha)
    assert assets.verify_file(path, sha)
    assert digest.call_count == 6
    path.unlink()
    assert not assets.verify_file(path, sha)


def test_model_input_matches_original_normalization():
    model = OnnxModel.__new__(OnnxModel)
    model._names = {0: "text"}
    model.model = Mock()
    model.model.run.return_value = [np.empty((1, 0, 6), dtype=np.float32)]
    pixels = np.arange(317 * 513 * 3, dtype=np.uint8).reshape((317, 513, 3))[:, :, ::-1]
    model.predict(pixels)
    actual = model.model.run.call_args.args[1]["images"]
    padded = model.resize_and_pad_image(pixels, 1024)
    expected = np.stack([padded.transpose(2, 0, 1).astype(np.float32) / 255.0])
    assert actual.shape == (1, 3, 1024, 1024) and actual.flags.c_contiguous
    np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.fixture
def local_cache(tmp_path, monkeypatch):
    model = SimpleNamespace(_FIXED_IMGSZ=1024, model=SimpleNamespace(get_providers=lambda: ["CPU"]))
    monkeypatch.setenv("ZOTERO_PDF2ZH_LAYOUT_STATE", str(tmp_path))

    def create(library=1, source="a" * 64):
        monkeypatch.setenv("ZOTERO_PDF2ZH_LAYOUT_CACHE", f"{library}-{source}")
        return LayoutCache.for_job(model)

    return create


@pytest.mark.parametrize("names", [{0: "title", 1: "text"}, ["title", "text"]])
def test_cache_round_trip_is_lossless_and_isolated(local_cache, names):
    geometry = SimpleNamespace(
        image=np.zeros((2, 3, 3), dtype=np.uint8), page_width_pt=3, page_height_pt=2, render_dpi=72
    )
    cache = local_cache()
    key = cache.key(3, geometry)
    data = np.array([[1.1234567, 2.0, 3.5, 4.5, 0.937, 1]], dtype=np.float32)
    cache.write(key, YoloResult(names, boxes_data=data))
    box = local_cache().read(key, names).boxes[0]
    np.testing.assert_array_equal(box.xyxy, data[0, :4], strict=True)
    assert box.conf == data[0, 4] and box.cls == 1
    assert cache.read(key, {0: "title"}) is None
    assert local_cache(2).read(key, names) is None
    assert key != local_cache(source="b" * 64).key(3, geometry)
    assert key != LayoutCache(cache.path, "a" * 64, "other-model").key(3, geometry)
    assert key != cache.key(4, geometry)
    geometry.image[0, 0, 0] = 1
    assert key != cache.key(3, geometry)
    geometry.image[0, 0, 0] = 0
    geometry.render_dpi += 1
    assert key != cache.key(3, geometry)


def test_cache_corrupt_busy_or_expired_is_a_miss(local_cache):
    cache = local_cache()
    empty = YoloResult({}, boxes=[])
    cache.write("a", empty)
    cache.write("b", empty)
    with closing(cache.connect()) as db, db:
        db.execute("UPDATE pages SET digest=X'00' WHERE key='a'")
        db.execute("UPDATE pages SET created=0 WHERE key='b'")
    assert cache.read("a", {}) is None and cache.read("b", {}) is None
    with closing(cache.connect()) as db:
        db.execute("BEGIN EXCLUSIVE")
        cache.write("c", empty)
        assert cache.read("a", {}) is None
    assert cache.read("c", {}) is None
    cache.path.write_bytes(b"corrupt database")
    assert local_cache() is None


def test_cache_uses_only_valid_scopes_and_bounds_concurrent_writes(local_cache, monkeypatch):
    assert local_cache("../2") is None
    assert local_cache(0) is None
    assert local_cache(source="bad") is None
    cache = local_cache()
    monkeypatch.setattr(layout_cache, "_MAX_PAGES", 5)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda n: cache.write(str(n), YoloResult({}, boxes=[])), range(12)))
    with closing(cache.connect()) as db:
        assert db.execute("SELECT count(*) FROM pages").fetchone()[0] == 5
    monkeypatch.delenv("ZOTERO_PDF2ZH_LAYOUT_STATE")
    assert local_cache() is None
