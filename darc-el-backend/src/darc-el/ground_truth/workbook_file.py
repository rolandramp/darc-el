"""The Ground Truth workbook file at its fixed path, and the one version before it.

`GroundTruthFile` replaces, restores and deletes it there, keeping the version it replaced as
`<name>.previous.xlsx`.
"""

from __future__ import annotations

import os
import threading
from datetime import datetime, timezone
from pathlib import Path

from infra.errors import NotFound
from pydantic import BaseModel, Field
from vocabulary import Property

from .workbook import load_ground_truth, read_workbook

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
XLSX_MEDIA_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
_ZIP_MAGIC = b"PK\x03\x04"  # an .xlsx is a zip archive


class GroundTruthVersion(BaseModel):
    uploaded_at: str = Field(description="When this version was stored (file modification time).")
    size_bytes: int


class GroundTruthStatus(BaseModel):
    path: str = Field(description="Where the backend reads the Ground Truth.")
    present: bool
    current: GroundTruthVersion | None = None
    previous: GroundTruthVersion | None = Field(
        default=None, description="The version the last upload replaced; restore swaps it back."
    )
    error: str | None = Field(default=None, description="Why the current workbook cannot be read.")
    paper_count: int = 0
    row_count: int = Field(default=0, description="Material rows over all papers.")
    covered_properties: list[Property] = Field(default_factory=list)
    orphan_rows: list[int] = Field(default_factory=list)
    unparsed_cell_count: int = Field(default=0, description="Non-blank cells that are not numbers.")


def _version(path: Path) -> GroundTruthVersion | None:
    if not path.is_file():
        return None
    stat = path.stat()
    uploaded = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
    return GroundTruthVersion(uploaded_at=uploaded, size_bytes=stat.st_size)


class GroundTruthFile:
    """The Ground Truth workbook at its fixed path, and the one version before it.

    A new version is read in full before it replaces anything, and is swapped in with a
    rename, so the path never holds a half-written or unreadable upload.
    """

    # One server process, many request threads: changes to the files go one at a time.
    _lock = threading.Lock()

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.previous_path = self.path.with_name(f"{self.path.stem}.previous{self.path.suffix}")
        self._upload_path = self.path.with_name(f".{self.path.stem}.upload{self.path.suffix}")
        self._swap_path = self.path.with_name(f".{self.path.stem}.swap{self.path.suffix}")

    def status(self) -> GroundTruthStatus:
        status = GroundTruthStatus(
            path=str(self.path),
            present=self.path.is_file(),
            current=_version(self.path),
            previous=_version(self.previous_path),
        )
        if not status.present:
            return status
        try:
            content = read_workbook(self.path)
        except Exception as exc:  # report it; the Documents page must still load
            status.error = str(exc) or type(exc).__name__
            return status
        truth = content.ground_truth
        rows = [row for doi in truth.dois() for row in truth.materials(doi)]
        status.paper_count = len(truth.dois())
        status.row_count = len(rows)
        status.covered_properties = sorted(content.covered_properties, key=lambda p: p.value)
        status.orphan_rows = content.orphan_rows
        status.unparsed_cell_count = sum(len(row.unparsed) for row in rows)
        return status

    def replace(self, file_name: str, data: bytes) -> GroundTruthStatus:
        """Store `data` as the Ground Truth; the current version becomes the previous one.

        ValueError, and nothing changes, when it is not a readable .xlsx Ground Truth."""
        if Path(file_name).suffix.lower() != ".xlsx":
            raise ValueError(f"{file_name}: the Ground Truth must be an .xlsx workbook")
        if len(data) > MAX_UPLOAD_BYTES:
            raise ValueError(f"{file_name}: larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
        if not data.startswith(_ZIP_MAGIC):
            raise ValueError(f"{file_name}: not an .xlsx workbook")
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._upload_path.write_bytes(data)
            try:
                load_ground_truth(self._upload_path)
            except Exception as exc:
                self._upload_path.unlink(missing_ok=True)
                raise ValueError(f"{file_name}: not a readable Ground Truth: {exc}") from exc
            if self.path.is_file():
                os.replace(self.path, self.previous_path)
            os.replace(self._upload_path, self.path)
        return self.status()

    def restore(self) -> GroundTruthStatus:
        """Swap the current and the previous version, so a restore can itself be undone."""
        with self._lock:
            if not self.previous_path.is_file():
                raise NotFound("There is no previous Ground Truth to restore")
            if self.path.is_file():
                os.replace(self.path, self._swap_path)
                os.replace(self.previous_path, self.path)
                os.replace(self._swap_path, self.previous_path)
            else:
                os.replace(self.previous_path, self.path)
        return self.status()

    def delete(self) -> list[str]:
        """Remove the current and the previous version; the names of the files removed."""
        with self._lock:
            removed = [p for p in (self.path, self.previous_path) if p.is_file()]
            if not removed:
                raise NotFound(f"No Ground Truth at {self.path}")
            for path in removed:
                path.unlink()
        return [path.name for path in removed]
