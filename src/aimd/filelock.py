"""One program at a time: a lock on a file, which the system releases when the program ends, however it ends."""

from __future__ import annotations

import os
from pathlib import Path


class FileLock:
    def __init__(self, path: Path):
        """Raises OSError when another program, or another part of this one, holds it."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(path, "a+b")
        try:
            if os.name == "nt":
                import msvcrt

                self._file.seek(0)
                msvcrt.locking(self._file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self._file.close()
            raise

    def close(self) -> None:
        self._file.close()  # also releases the lock
