"""Prompt Sets as files: one `<property>.yaml`, or a zip of them, for download and upload, and
the History Zip.

An uploaded file is decoded as UTF-8 (a byte order mark is dropped). A zip is checked whole
before anything is saved: every entry must be `<property>.yaml` at its root, once, declaring
that Property, and a valid Prompt Set; any bad entry rejects the zip, and every bad entry is
named.

The History Zip holds Prompt Set Versions: `manifest.json` lists each with its Property, number,
file, date and note, and `<property>/v<number>.yaml` holds its text. It is checked whole too.
"""

from __future__ import annotations

import io
import json
import zipfile
import zlib
from collections import Counter, defaultdict
from collections.abc import Iterable
from datetime import datetime
from typing import Any

from infra.errors import TooLarge
from pydantic import BaseModel, Field, StrictInt, ValidationError, field_validator
from vocabulary import Property

from .prompt_sets import MAX_NUMBER, PromptSetVersion, parse_prompt_set

MAX_FILE_BYTES = 1024 * 1024
MAX_ZIP_BYTES = 5 * 1024 * 1024

MANIFEST = "manifest.json"
HISTORY_FORMAT = 1
MAX_HISTORY_ZIP_BYTES = 20 * 1024 * 1024

# What zipfile raises for a damaged, cut off or encrypted entry.
_UNREADABLE = (zipfile.BadZipFile, zlib.error, EOFError, OverflowError, RuntimeError, ValueError)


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
    return _decode(content, "utf-8-sig")


def _decode(content: bytes, encoding: str) -> str:
    try:
        return content.decode(encoding)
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
    errors: dict[str, str] = {}
    texts: dict[Property, str] = {}
    with _open_zip(content, MAX_ZIP_BYTES) as archive:
        for info in archive.infolist():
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


def _open_zip(content: bytes, limit: int) -> zipfile.ZipFile:
    """The zip, its size and the sizes its entries declare checked against limit."""
    if len(content) > limit:
        raise UploadTooLarge(f"the zip is over {limit // (1024 * 1024)} MiB")
    try:
        archive = zipfile.ZipFile(io.BytesIO(content))
    except (zipfile.BadZipFile, NotImplementedError) as exc:  # the latter: a later zip version
        raise ValueError(f"the file is not a zip: {exc}") from exc
    if sum(info.file_size for info in archive.infolist()) > limit:
        raise UploadTooLarge(f"the zip unpacks to over {limit // (1024 * 1024)} MiB")
    return archive


def _read_capped(archive: zipfile.ZipFile, info: zipfile.ZipInfo, limit: int) -> bytes:
    """At most one byte over limit, which is enough to tell that the entry is too large: the
    size in its header may lie."""
    with archive.open(info) as entry:
        return entry.read(limit + 1)


def _entry_text(archive: zipfile.ZipFile, info: zipfile.ZipInfo) -> str:
    try:
        return decode_upload(_read_capped(archive, info, MAX_FILE_BYTES))
    except UploadTooLarge as exc:
        raise ValueError(str(exc)) from exc


# -- the History Zip ------------------------------------------------------------------------------


def write_history_zip(versions: Iterable[PromptSetVersion]) -> bytes:
    """A History Zip of the versions given. The same versions give the same bytes, in whatever
    order, whenever and on whatever system it is written. TooLarge when read_history_zip would
    refuse it for its size."""
    entries: dict[str, bytes] = {}
    listed: list[dict[str, Any]] = []
    for version in sorted(versions, key=_history_order):
        name = f"{version.property.value}/v{version.number:04d}.yaml"
        entries[name] = version.text.encode("utf-8")
        listed.append(
            {
                "property": version.property.value,
                "number": version.number,
                "file": name,
                "created_at": version.created_at,
                "note": version.note,
            }
        )
    manifest = {"format": HISTORY_FORMAT, "versions": listed}
    manifest_text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in {MANIFEST: manifest_text.encode("utf-8"), **entries}.items():
            # A ZipInfo built by hand has a fixed time (1980) and is stored uncompressed.
            info = zipfile.ZipInfo(name)
            info.create_system = 3  # Unix, or it would be the system this runs on
            archive.writestr(info, content)
    content = buffer.getvalue()
    # Its entries are stored uncompressed, so they unpack to less than the zip itself.
    if len(content) > MAX_HISTORY_ZIP_BYTES:
        raise TooLarge(
            f"the History Zip would be over {MAX_HISTORY_ZIP_BYTES // (1024 * 1024)} MiB, "
            "too large to be imported again"
        )
    return content


def _history_order(version: PromptSetVersion) -> tuple[int, int]:
    return list(Property).index(version.property), version.number


def read_history_zip(content: bytes) -> list[PromptSetVersion]:
    """The versions in a History Zip, by Property, then number, their texts byte for byte as
    written. UploadTooLarge when it is too large, packed or unpacked; ArchiveInvalid naming
    every problem when it is not a valid History Zip."""
    problems: dict[str, list[str]] = defaultdict(list)
    with _open_zip(content, MAX_HISTORY_ZIP_BYTES) as archive:
        # Tools that zip a folder add empty entries for the folders themselves.
        infos = [i for i in archive.infolist() if not (i.is_dir() and i.file_size == 0)]
        names = {info.filename for info in infos}
        contents = _read_entries(archive, infos, problems)
    if MANIFEST not in names:
        problems[MANIFEST].append(_no_manifest(names))
    versions: list[PromptSetVersion] = []
    if MANIFEST in contents:
        entries = _listed_versions(contents[MANIFEST], problems[MANIFEST])
        if entries is not None:
            versions = _check_versions(entries, names, contents, problems)
    errors = {name: "; ".join(found) for name, found in problems.items() if found}
    if errors:
        raise ArchiveInvalid(errors)
    return sorted(versions, key=_history_order)


def _no_manifest(names: set[str]) -> str:
    if names & _BY_NAME.keys():
        return (
            "missing: this is an old zip of the latest Prompt Sets only; "
            "upload its YAML files one by one"
        )
    return "missing, so this is not a History Zip"


def _read_entries(
    archive: zipfile.ZipFile, infos: list[zipfile.ZipInfo], problems: dict[str, list[str]]
) -> dict[str, bytes]:
    """The content of every entry that can be read, by name."""
    contents: dict[str, bytes] = {}
    seen: set[str] = set()
    for info in infos:
        if info.filename in seen:
            problems[info.filename].append("appears more than once in the zip")
            continue
        seen.add(info.filename)
        # zipfile unpacks bzip2 and LZMA without a cap, whatever size is asked for.
        if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            problems[info.filename].append("is compressed with a method other than deflate")
            continue
        try:
            contents[info.filename] = _read_capped(archive, info, info.file_size)
        except _UNREADABLE as exc:
            problems[info.filename].append(f"cannot be read: {str(exc) or 'it is cut off'}")
    return contents


class _ListedVersion(BaseModel):
    """What the manifest says about one version."""

    property: Property
    number: StrictInt = Field(ge=1, le=MAX_NUMBER)
    file: str
    created_at: str
    note: str | None = None

    @field_validator("file", "note")
    @classmethod
    def _is_unicode(cls, value: str | None) -> str | None:
        # JSON can escape half a surrogate pair, which cannot be stored or written again.
        if value is not None:
            value.encode("utf-8")
        return value

    @field_validator("created_at")
    @classmethod
    def _is_iso_time(cls, value: str) -> str:
        # fromisoformat also takes a date alone, and any character before the time.
        try:
            valid = value[10:11] == "T" and datetime.fromisoformat(value).tzinfo is not None
        except ValueError:
            valid = False
        if not valid:
            raise ValueError(f"{value!r} is not an ISO time with its offset from UTC")
        return value


def _listed_versions(content: bytes, problems: list[str]) -> list[Any] | None:
    """The manifest's `versions`, themselves unchecked; None when the manifest is unusable."""
    try:
        manifest = json.loads(content)
    except (ValueError, RecursionError) as exc:
        problems.append(f"not valid JSON: {exc}")
        return None
    if not isinstance(manifest, dict):
        problems.append("not a JSON object")
        return None
    found = manifest.get("format")
    if type(found) is not int or found != HISTORY_FORMAT:  # True == 1
        problems.append(f"unknown format {found!r}, only {HISTORY_FORMAT} can be read")
        return None
    if not isinstance(manifest.get("versions"), list):
        problems.append("`versions` is not a list")
        return None
    return manifest["versions"]


def _check_versions(
    entries: list[Any],
    names: set[str],
    contents: dict[str, bytes],
    problems: dict[str, list[str]],
) -> list[PromptSetVersion]:
    """The versions listed; what is wrong with one is added to problems, and it is left out. A
    wrong field does not hide what else is wrong with the version or its file."""
    versions: list[PromptSetVersion] = []
    numbers: dict[Property, list[int]] = {prop: [] for prop in Property}
    elsewhere: set[int] = set()  # numbers of entries whose Property is invalid
    unknown: Counter[Property | None] = Counter()  # entries whose number is invalid
    files: set[str] = set()
    for place, entry in enumerate(entries, start=1):
        listed, invalid = _valid_fields(entry)
        problems[MANIFEST].extend(f"entry {place}: {problem}" for problem in invalid)
        prop, number, name = (listed.get(key) for key in ("property", "number", "file"))
        if number is None:
            unknown[prop] += 1
        elif prop is None:
            elsewhere.add(number)
        else:
            numbers[prop].append(number)
        if name is None:
            continue
        if name in files:
            problems[name].append("listed more than once in the manifest")
            continue
        files.add(name)
        if name not in names:
            problems[name].append("listed in the manifest, but not in the zip")
        if name not in contents:
            continue
        try:
            # Not utf-8-sig: a byte order mark is part of the stored text.
            text = _decode(contents[name], "utf-8")
            prompt_set = parse_prompt_set(text, prop)
            fingerprint = prompt_set.fingerprint()
        except ValueError as exc:
            problems[name].append(str(exc))
            continue
        if not invalid:
            versions.append(
                PromptSetVersion(
                    property=prop,
                    number=number,
                    text=text,
                    fingerprint=fingerprint,
                    created_at=listed["created_at"],
                    note=listed["note"],
                    prompt_set=prompt_set,
                )
            )
    for prop, found in numbers.items():
        problems[MANIFEST].extend(
            _sequence_problems(prop, found, elsewhere, unknown[prop] + unknown[None])
        )
    for name in sorted(names - files - {MANIFEST}):
        problems[name].append("not listed in the manifest")
    return versions


def _valid_fields(entry: Any) -> tuple[dict[str, Any], list[str]]:
    """The fields of a manifest entry that are valid, and what is wrong with the others."""
    try:
        return dict(_ListedVersion.model_validate(entry)), []
    except ValidationError as exc:
        errors = exc.errors()
    if not isinstance(entry, dict):
        return {}, ["not a JSON object"]
    wrong = {error["loc"][0] for error in errors}
    valid = {key: value for key, value in entry.items() if key not in wrong}
    if "property" in valid:
        valid["property"] = Property(valid["property"])
    return valid, [f"{error['loc'][0]}: {error['msg']}" for error in errors]


def _sequence_problems(
    prop: Property, numbers: list[int], elsewhere: set[int], unknown: int
) -> list[str]:
    """Numbers of one Property that appear twice or are missing between two others. One that an
    invalid entry may stand for is not called missing: a number in elsewhere, listed under an
    invalid Property, or as many as the unknown numbers can fill."""
    problems = [
        f"{prop.value}: version {number} appears more than once"
        for number, count in sorted(Counter(numbers).items())
        if count > 1
    ]
    if not numbers:
        return problems
    first, last = min(numbers), max(numbers)
    present = sorted({*numbers, *(number for number in elsewhere if first < number < last)})
    if last - first + 1 - len(present) <= unknown:
        return problems
    for number, following in zip(present, present[1:]):
        if following == number + 2:
            problems.append(f"{prop.value}: version {number + 1} is missing")
        elif following > number + 2:
            problems.append(f"{prop.value}: versions {number + 1} to {following - 1} are missing")
    return problems
