"""A stream of gzip members. A model checkpoint commits an exact byte offset."""

import os
from gzip import compress
from io import StringIO
from pathlib import Path
from shutil import copyfileobj
from uuid import uuid4


class Journal:
    def __init__(self, path, committed=0):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        size = self.path.stat().st_size if self.path.exists() else 0
        if committed > size:
            raise ValueError(f"Missing committed training records in {self.path}")
        self.file = self.path.open("ab" if size == committed else "r+b")
        if size > committed:
            # Keep the interrupted attempt separate from the deterministic resumed trajectory.
            self.file.seek(committed)
            interrupted = self.path.with_name(self.path.stem + f".interrupted-{uuid4().hex}.gz")
            with interrupted.open("xb") as archive:
                copyfileobj(self.file, archive)
            self.file.truncate(committed)
            self.file.seek(committed)
        self.buffer = StringIO()

    def write(self, text):
        self.buffer.write(text)
        if self.buffer.tell() >= 256 * 1024:
            self.flush()

    def flush(self):
        if self.buffer.tell():
            self.file.write(compress(self.buffer.getvalue().encode(), compresslevel=1))
            self.buffer.seek(0)
            self.buffer.truncate()
            self.file.flush()

    def commit(self):
        self.flush()
        os.fsync(self.file.fileno())
        return self.file.tell()

    def close(self):
        if not self.file.closed:
            self.flush()
            self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
