"""Lets us use the finished part of a parquet file while the rest is still downloading."""
from __future__ import annotations

import io
from pathlib import Path


class PartialFile(io.RawIOBase):
    """The first bytes come from the unfinished download, the last bytes from a small separate file."""

    def __init__(self, head: Path, tail: Path, size: int) -> None:
        self._head, self._tail, self._size, self._at = head.open("rb"), tail.read_bytes(), size, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._at

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self._at = offset + {io.SEEK_SET: 0, io.SEEK_CUR: self._at, io.SEEK_END: self._size}[whence]
        return self._at

    def read(self, count: int = -1) -> bytes:
        count = self._size - self._at if count < 0 else min(count, self._size - self._at)
        tail_from = self._size - len(self._tail)
        if self._at >= tail_from:
            data = self._tail[self._at - tail_from :][:count]
        else:
            self._head.seek(self._at)
            data = self._head.read(count)
            if len(data) < count:
                raise EOFError("this part has not been downloaded yet")
        self._at += len(data)
        return data
