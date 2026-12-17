"""Local cache of raw, page-level ONNX detections. Never stores page images or text."""

import hashlib
import os
import re
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import numpy as np

from babeldoc.assets.embedding_assets_metadata import (
    DOCLAYOUT_YOLO_DOCSTRUCTBENCH_IMGSZ1024ONNX_SHA3_256,
)
from babeldoc.docvision.base_doclayout import YoloResult

_SCHEMA = 1
_TTL = 30 * 86400
_MAX_PAGES = 2048
_MAX_BYTES = 128 * 1024 * 1024
# Bound the total payload without summing every page on each insertion.
_ROW_LIMIT = _MAX_BYTES // _MAX_PAGES


class LayoutCache:
    def __init__(self, path, source, signature):
        self.path = path
        self.prefix = (_SCHEMA, source, DOCLAYOUT_YOLO_DOCSTRUCTBENCH_IMGSZ1024ONNX_SHA3_256, signature)

    @classmethod
    def for_job(cls, model):
        token = os.environ.get("ZOTERO_PDF2ZH_LAYOUT_CACHE", "")
        directory = os.environ.get("ZOTERO_PDF2ZH_LAYOUT_STATE")
        if not directory or not re.fullmatch(r"[1-9][0-9]{0,15}-[a-f0-9]{64}", token):
            return None
        from babeldoc.docvision.doclayout import onnxruntime

        library, source = token.split("-")
        path = Path(directory) / f"layout-v{_SCHEMA}-{library}.sqlite3"
        signature = (model._FIXED_IMGSZ, onnxruntime.__version__, model.model.get_providers())
        cache = cls(path, source, signature)
        try:
            with closing(cache.connect()) as db, db:
                db.execute("CREATE TABLE IF NOT EXISTS pages (key TEXT PRIMARY KEY, created INTEGER, data BLOB, digest BLOB)")
                db.execute("CREATE INDEX IF NOT EXISTS pages_created ON pages(created)")
                db.execute("DELETE FROM pages WHERE created < ?", (time.time() - _TTL,))
        except sqlite3.Error:
            return None
        return cache

    def connect(self):
        return sqlite3.connect(self.path, timeout=0.1)

    def key(self, page, geometry):
        # Raster bytes also cover crop, rotation, preprocessing, split-part
        # numbering and any changes made by the PDF repair stage.
        identity = (self.prefix, page, geometry.image.shape, geometry.image.dtype.str, geometry.page_width_pt,
                    geometry.page_height_pt, geometry.render_dpi)
        digest = hashlib.sha256(repr(identity).encode())
        digest.update(np.ascontiguousarray(geometry.image))
        return digest.hexdigest()

    def read(self, key, names):
        try:
            with closing(self.connect()) as db:
                row = db.execute("SELECT data, digest FROM pages WHERE key=? AND created>=? AND length(data)<=?",
                                 (key, time.time() - _TTL, _ROW_LIMIT)).fetchone()
            if row is None or not isinstance(row[0], bytes):
                return None
            data, digest = row
            if hashlib.sha256(key.encode() + data).digest() != digest:
                return None
            values = np.frombuffer(data, dtype="<f4").reshape(-1, 6).copy()
            classes = values[:, 5]
            if not np.isfinite(values).all() or any(
                cls < 0 or cls != int(cls) or (int(cls) not in names if isinstance(names, dict) else cls >= len(names))
                for cls in classes
            ):
                return None
            return YoloResult(names, boxes_data=values)
        except (sqlite3.Error, ValueError, TypeError, OverflowError):
            return None

    def write(self, key, result):
        if len(result.boxes) > _ROW_LIMIT // 24:
            return
        rows = [(*box.xyxy, box.conf, box.cls) for box in result.boxes]
        values = np.asarray(rows) if rows else np.empty((0, 6), dtype=np.float32)
        if values.dtype != np.float32 or not np.isfinite(values).all():
            return
        data = values.astype("<f4", copy=False).tobytes()
        digest = hashlib.sha256(key.encode() + data).digest()
        try:
            with closing(self.connect()) as db, db:
                db.execute("INSERT OR REPLACE INTO pages VALUES (?, ?, ?, ?)", (key, int(time.time()), data, digest))
                db.execute("""DELETE FROM pages WHERE rowid IN (
                    SELECT rowid FROM pages ORDER BY created DESC, rowid DESC LIMIT -1 OFFSET ?)""",
                           (_MAX_PAGES,))
        except sqlite3.Error:
            # A busy, read-only or damaged cache must never break translation.
            return
