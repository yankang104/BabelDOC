"""Persistent identities for occurrences of protected content in a source PDF."""

import hashlib
import sqlite3
from contextlib import closing
from pathlib import Path

SourceKey = tuple[int, int, int, int]
_MAX_ID = (1 << 63) - 1


class InlineFormulaIds:
    """Share the original document version across all of its split parts."""

    def __init__(self, source: Path, cache_folder: Path):
        with source.open("rb") as stream:
            self.source_digest = hashlib.file_digest(stream, "sha256").digest()
        # Bump when paragraph ordering or protected composition boundaries change.
        # A v1 ordinal must never silently claim the ID of a different glyph range.
        self._version = self.source_digest + b"\x00layout-v2"
        self._database = cache_folder / "inline_formula_ids.sqlite3"

    def register(self, keys: list[SourceKey], reserved: list[int]) -> list[int]:
        """Return IDs in input order, including repeated keys, in one transaction."""
        if not keys and not reserved:
            return []
        for key in keys:
            if (
                len(key) != 4
                or any(
                    type(value) is not int or not 0 <= value <= _MAX_ID for value in key
                )
                or key[2] >= key[3]
            ):
                raise ValueError(
                    "Expected a nonnegative source key with a nonempty range"
                )
        if any(type(value) is not int for value in reserved):
            raise ValueError("Reserved formula IDs must be integers")

        self._database.parent.mkdir(parents=True, exist_ok=True)
        # Take the writer lock before looking up any IDs, including on first use.
        # Each callback owns its connection, so no handles cross worker threads.
        with closing(sqlite3.connect(self._database, timeout=30)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""CREATE TABLE IF NOT EXISTS occurrences (
                id INTEGER PRIMARY KEY AUTOINCREMENT CHECK (id > 0),
                version BLOB NOT NULL,
                page INTEGER NOT NULL, paragraph INTEGER NOT NULL,
                start INTEGER NOT NULL, stop INTEGER NOT NULL,
                UNIQUE (version, page, paragraph, start, stop)
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS literal_ids (
                version BLOB NOT NULL, id INTEGER NOT NULL,
                PRIMARY KEY (version, id)
            ) WITHOUT ROWID""")
            db.executemany(
                "INSERT OR IGNORE INTO literal_ids (version, id) VALUES (?, ?)",
                ((self._version, i) for i in set(reserved) if 0 < i <= _MAX_ID),
            )
            excluded = {
                row[0]
                for row in db.execute(
                    "SELECT id FROM literal_ids WHERE version = ?", (self._version,)
                )
            }
            if (
                excluded
                and db.execute(
                    """SELECT 1 FROM literal_ids AS l JOIN occurrences AS o ON o.id = l.id
                   WHERE l.version = ? AND o.version = l.version LIMIT 1""",
                    (self._version,),
                ).fetchone()
            ):
                raise ValueError(
                    "Literal formula ID conflicts with an existing source identity"
                )

            # Explicit IDs let us skip literal tags without storing dummy objects.
            # SQLite maintains the high-water mark even if a row is retired.
            sequence = db.execute(
                "SELECT seq FROM sqlite_sequence WHERE name = 'occurrences'"
            ).fetchone()
            last = sequence[0] if sequence else 0
            result = []
            for key in keys:
                source = (self._version, *key)
                row = db.execute(
                    """SELECT id FROM occurrences WHERE version = ? AND page = ?
                       AND paragraph = ? AND start = ? AND stop = ?""",
                    source,
                ).fetchone()
                if row is not None:
                    result.append(row[0])
                    continue
                last += 1
                while last in excluded:
                    last += 1
                if last > _MAX_ID:
                    raise OverflowError("Inline formula identity space exhausted")
                db.execute(
                    """INSERT INTO occurrences (id, version, page, paragraph, start, stop)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (last, *source),
                )
                result.append(last)
            return result
