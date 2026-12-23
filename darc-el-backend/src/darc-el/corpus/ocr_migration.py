"""The one-off migration of the OCR texts written before `ocr_figures` was a Rendition of its own.

They are directly in `ocr/`, and "Read figures" added the Figure Values to them in place. Each is
split into the `ocr` text as it was before, and an `ocr_figures` text. Everything is planned and
checked before anything is written.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from infra.doi import doi_from_file_stem
from infra.errors import Conflict
from vocabulary import Rendition

from .figures import without_figure_blocks
from .records import IndexingRecord
from .renditions import (
    RenditionStore,
    body_hash,
    bytes_fingerprint,
    figures_read,
    old_ocr_copies,
    old_ocr_files,
    rendition_file,
    with_frontmatter,
)

_COMMAND = "migrate-ocr-renditions"  # of analyze_cli.py, and the make target
_ADDED_KEYS = {"figures_read": None, "figure_values": None, "figures_failed": None}
# `text_version` below `extracted_at`: Text Extraction writes it above.
_TEXT_VERSION_AT_THE_END = re.compile(
    r"\A(---\n(?:.+\n)*?)(extracted_at:.*\n)((?:.+\n)*?)(text_version:.*\n)"
)


def unmigrated_ocr(root: Path) -> str | None:
    """What to do about OCR texts still in the old layout; None when there are none."""
    files = old_ocr_files(root)
    if not files:
        return None
    return (
        f"{len(files)} OCR texts in {files[0].parent} are from before OCR with figures was a "
        f"Rendition of its own. Run `analyze_cli.py {_COMMAND}` first (`make "
        f"{_COMMAND}`), otherwise their OCR would be repeated."
    )


def require_migrated_ocr(root: Path) -> None:
    """ValueError while there are OCR texts in the old layout."""
    if message := unmigrated_ocr(root):
        raise ValueError(message)


@dataclass
class _FileSplit:
    source: Path
    original: bytes
    copy: Path
    written: dict[Path, bytes]


@dataclass
class OcrMigration:
    """What the migration would do. `problems` stop it for every file; the other lists, of file
    names, are only reported."""

    files: list[_FileSplit] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    figures_count: int = 0
    not_checked: list[str] = field(default_factory=list)
    stale: list[str] = field(default_factory=list)
    not_in_backup: list[str] = field(default_factory=list)

    def apply(self) -> None:
        """Copy every original, then write the new files of each before it is removed. Repeating
        an interrupted migration finishes it. Conflict when a file was changed since the plan:
        it is kept."""
        if self.problems:
            raise ValueError("the migration has problems")
        for file in self.files:
            _write(file.copy, file.original)
        for file in self.files:
            for target, content in file.written.items():
                _write(target, content)
            if file.source.read_bytes() != file.original:
                raise Conflict(f"{file.source.name} changed during the migration and was kept")
            file.source.unlink()


def _write(target: Path, content: bytes) -> None:
    if target.exists():  # with this content: checked by the plan
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".tmp")
    temp.write_bytes(content)
    os.replace(temp, target)


def plan_ocr_migration(
    renditions: RenditionStore,
    index_states: Mapping[tuple[str, Rendition, str], IndexingRecord],
    backup: Path | None = None,
) -> OcrMigration:
    """Check every file in the old layout against the text its Chunk Sets were cut from, and
    against the file of the same name in `backup`. Nothing is written."""
    stored: dict[str, set[str]] = {}
    for (doi, rendition, _), record in index_states.items():
        if rendition is Rendition.OCR and record.source_hash:
            stored.setdefault(doi, set()).add(record.source_hash)

    plan = OcrMigration()
    for source in old_ocr_files(renditions.root):
        name = source.name
        original = source.read_bytes()
        try:
            hashes = stored.get(doi_from_file_stem(source.stem, renditions.doi_overrides), set())
        except ValueError:  # not named after a DOI
            hashes = set()
        in_backup = None
        if backup is not None:
            if (backup / name).is_file():
                in_backup = (backup / name).read_bytes()
            else:
                plan.not_in_backup.append(name)

        text, newline = _text(original)
        written: dict[Path, bytes] = {}
        plain = original
        if figures_read(text) is not None:
            if _bytes(text, newline) != original:
                plan.problems.append(f"{name}: has both kinds of line ends")
            expected = hashes or ({bytes_fingerprint(in_backup)} if in_backup else set())
            plain, figures = _split(text, newline, expected)
            written[rendition_file(renditions.root, Rendition.OCR_FIGURES, source.stem)] = figures
            plan.figures_count += 1
        written[rendition_file(renditions.root, Rendition.OCR, source.stem)] = plain

        if not hashes:
            plan.not_checked.append(name)
        elif bytes_fingerprint(plain) not in hashes:
            if plain is original:
                plan.stale.append(name)
            else:
                plan.problems.append(
                    f"{name}: the text without Figure Values is not the one its Chunk Sets were "
                    "cut from"
                )
        if in_backup is not None and in_backup != plain:
            plan.problems.append(f"{name}: differs from the file in {backup}")

        copy = old_ocr_copies(renditions.root) / name
        for target, content in {copy: original, **written}.items():
            if target.exists() and target.read_bytes() != content:
                plan.problems.append(f"{name}: {target} exists with other content")
        plan.files.append(_FileSplit(source, original, copy, written))
    return plan


def _text(content: bytes) -> tuple[str, str]:
    """The text with "\\n" line ends, and the line end the file has."""
    text = content.decode("utf-8")
    return text.replace("\r\n", "\n"), "\r\n" if "\r\n" in text else "\n"


def _bytes(text: str, newline: str) -> bytes:
    return text.replace("\n", newline).encode("utf-8")


def _split(text: str, newline: str, expected: set[str]) -> tuple[bytes, bytes]:
    """The `ocr` file, the one with a fingerprint in `expected` if there is one, and the
    `ocr_figures` file."""
    earlier = _earlier_texts(text)
    plain = next(
        (t for t in earlier if bytes_fingerprint(_bytes(t, newline)) in expected), earlier[0]
    )
    figures = with_frontmatter(text, method=Rendition.OCR_FIGURES.value, ocr_text=body_hash(plain))
    return _bytes(plain, newline), _bytes(figures, newline)


def _earlier_texts(text: str) -> list[str]:
    """What the text can have been before its figures were read, the likeliest first.

    "Read figures" put `text_version` at the end of the frontmatter, whether it added it or found
    it above `extracted_at`. Which of the two it was can't be told from the text."""
    restored = with_frontmatter(without_figure_blocks(text), **_ADDED_KEYS)
    if not _TEXT_VERSION_AT_THE_END.match(restored):
        return [restored]
    return [
        _TEXT_VERSION_AT_THE_END.sub(r"\1\2\3", restored),
        _TEXT_VERSION_AT_THE_END.sub(r"\1\4\2\3", restored),
    ]
