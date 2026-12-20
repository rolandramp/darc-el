"""Prompt Sets as files: one `<property>.yaml`, or a zip of them, for download and upload.

An uploaded file is decoded as UTF-8 (a byte order mark is dropped). A zip is checked whole
before anything is saved: every entry must be `<property>.yaml` at its root, once, declaring
that Property, and a valid Prompt Set; any bad entry rejects the zip, and every bad entry is
named.
"""

from __future__ import annotations

import io
import zipfile
from collections.abc import Iterable

from infra.errors import TooLarge
from vocabulary import Property

from .prompt_sets import PromptSetVersion, parse_prompt_set

MAX_FILE_BYTES = 1024 * 1024
MAX_ZIP_BYTES = 5 * 1024 * 1024


class UploadTooLarge(TooLarge):
    """The upload is over its size cap."""


class ArchiveInvalid(ValueError):
    """A zip upload with bad entries; errors maps each entry name to what is wrong with it."""

    def __init__(self, errors: dict[str, str]) -> None:
        self.errors = errors
        lines = "; ".join(f"{name}: {error}" for name, error in errors.items())
        super().__init__(f"the zip was not imported, nothing was saved: {lines}")

    @property
    def response_fields(self) -> dict[str, list[dict[str, str]]]:
        """The 400 answer names every bad entry: `errors: [{file, error}]`."""
        return {"errors": [{"file": name, "error": error} for name, error in self.errors.items()]}


def file_name(prop: Property) -> str:
    return f"{prop.value}.yaml"


def decode_upload(content: bytes, limit: int = MAX_FILE_BYTES) -> str:
    """The text of an uploaded file; UploadTooLarge over limit, ValueError if not UTF-8."""
    if len(content) > limit:
        raise UploadTooLarge(f"the file is over {limit // 1024} KiB")
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"the file is not UTF-8 text: {exc}") from exc


def write_zip(versions: Iterable[PromptSetVersion]) -> bytes:
    """A zip holding `<property>.yaml`, the stored text, for every version given."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for version in versions:
            archive.writestr(file_name(version.property), version.text.encode("utf-8"))
    return buffer.getvalue()


_BY_NAME = {file_name(prop): prop for prop in Property}


def read_zip(content: bytes) -> dict[Property, str]:
    """The text of every Prompt Set in an uploaded zip, in Property order, all checked.
    UploadTooLarge when the zip or an entry unpacked is too large; ArchiveInvalid naming
    every bad entry otherwise."""
    if len(content) > MAX_ZIP_BYTES:
        raise UploadTooLarge(f"the zip is over {MAX_ZIP_BYTES // (1024 * 1024)} MiB")
    try:
        archive = zipfile.ZipFile(io.BytesIO(content))
    except zipfile.BadZipFile as exc:
        raise ValueError(f"the file is not a zip: {exc}") from exc
    errors: dict[str, str] = {}
    texts: dict[Property, str] = {}
    with archive:
        infos = archive.infolist()
        if sum(info.file_size for info in infos) > MAX_ZIP_BYTES:
            raise UploadTooLarge(f"the zip unpacks to over {MAX_ZIP_BYTES // (1024 * 1024)} MiB")
        for info in infos:
            name = info.filename
            prop = _BY_NAME.get(name)
            if prop is None:
                known = ", ".join(_BY_NAME)
                errors[name] = f"not a Prompt Set file name (expected one of {known})"
            elif prop in texts or name in errors:
                errors[name] = "appears more than once"
            else:
                try:
                    texts[prop] = _entry_text(archive, info)
                    parse_prompt_set(texts[prop], prop)
                except ValueError as exc:
                    errors[name] = str(exc)
    if not errors and not texts:
        raise ValueError("the zip holds no Prompt Set")
    if errors:
        raise ArchiveInvalid(errors)
    return {prop: texts[prop] for prop in Property if prop in texts}


def _entry_text(archive: zipfile.ZipFile, info: zipfile.ZipInfo) -> str:
    # The size in the header may lie: read no more than the cap allows.
    with archive.open(info) as entry:
        content = entry.read(MAX_FILE_BYTES + 1)
    try:
        return decode_upload(content)
    except UploadTooLarge as exc:
        raise ValueError(str(exc)) from exc
