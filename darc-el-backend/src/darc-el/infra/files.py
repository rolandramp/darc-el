"""Writing files whole."""

from __future__ import annotations

import os
from pathlib import Path


def write_atomically(path: Path, content: bytes, *, private: bool = False) -> None:
    """Replace the file at path, or leave it as it was when that fails: nobody ever sees half a
    file. A missing folder is created. A private file is readable by its owner only, where the
    system can do that."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_bytes(content)
        if private:
            try:
                os.chmod(temporary, 0o600)
            except OSError:
                pass
        os.replace(temporary, path)
    except BaseException:
        # Not after a success: the next writer may already be using that name.
        temporary.unlink(missing_ok=True)
        raise
