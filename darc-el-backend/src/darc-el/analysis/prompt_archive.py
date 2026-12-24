"""Prompt Sets as files: one `<property>.yaml` for download and upload, and the History Zip.

An uploaded file is decoded as UTF-8 (a byte order mark is dropped).

The History Zip holds Prompt Set Versions: `manifest.json` lists each with its Property, number,
file, date and note, and `<property>/v<number>.yaml` holds its text. It is checked whole before
anything is saved: any problem rejects the zip, and every problem is named. export_history
writes it to disk without losing versions that only the file there holds. read_seed reads the
one that seeds a fresh database.
"""

from __future__ import annotations

import io
import json
import logging
import zipfile
import zlib
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

from infra.errors import Conflict, TooLarge
from infra.files import write_atomically
from pydantic import BaseModel, Field, StrictInt, ValidationError, field_validator
from vocabulary import Property

from .prompt_sets import (
    MAX_NUMBER,
    ImportConflict,
    PromptSetRepository,
    PromptSetVersion,
    missing_versions,
    parse_prompt_set,
    plan_import,
)

logger = logging.getLogger(__name__)

MAX_FILE_BYTES = 1024 * 1024

MANIFEST = "manifest.json"
HISTORY_FORMAT = 1
MAX_HISTORY_ZIP_BYTES = 20 * 1024 * 1024
# How many more versions than files a manifest may list and still have each problem named.
MAX_WITHOUT_FILE = 1000
# After how much invalid text the remaining texts are not checked: refusing one can take seconds
# per MB. Real Prompt Sets are a few KB each.
MAX_REFUSED_BYTES = 1024 * 1024

# What zipfile raises for a damaged, cut off or encrypted entry.
_UNREADABLE = (zipfile.BadZipFile, zlib.error, EOFError, OverflowError, RuntimeError, ValueError)


class UploadTooLarge(TooLarge):
    """The upload is over its size cap."""


class ArchiveInvalid(ValueError):
    """A zip upload with bad entries; errors maps each entry name to what is wrong with it,
    and problems says the same as one line per entry."""

    def __init__(self, errors: dict[str, str]) -> None:
        self.errors = errors
        self.problems = [f"{name}: {error}" for name, error in errors.items()]
        lines = "; ".join(self.problems)
        super().__init__(f"not a valid History Zip: {lines}")

    @property
    def response_fields(self) -> dict[str, list[dict[str, str]]]:
        """The 400 answer names every bad entry: `errors: [{file, error}]`."""
        return {"errors": [{"file": name, "error": error} for name, error in self.errors.items()]}


def file_name(prop: Property) -> str:
    return f"{prop.value}.yaml"


def decode_upload(content: bytes) -> str:
    """The text of an uploaded file; UploadTooLarge over MAX_FILE_BYTES, ValueError if not
    UTF-8."""
    if len(content) > MAX_FILE_BYTES:
        raise UploadTooLarge(f"the file is over {MAX_FILE_BYTES // 1024} KiB")
    return _decode(content, "utf-8-sig")


def _decode(content: bytes, encoding: str) -> str:
    try:
        return content.decode(encoding)
    except UnicodeDecodeError as exc:
        raise ValueError(f"the file is not UTF-8 text: {exc}") from exc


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
    with _open_zip(content) as archive:
        # Tools that zip a folder add empty entries for the folders themselves.
        infos = [i for i in archive.infolist() if not (i.is_dir() and i.file_size == 0)]
        names = {info.filename for info in infos}
        contents = _read_entries(archive, infos, problems)
    if MANIFEST not in names:
        problems[MANIFEST].append(_no_manifest(names))
    versions: list[PromptSetVersion] = []
    if MANIFEST in contents:
        entries = _listed_versions(contents[MANIFEST], len(names) - 1, problems[MANIFEST])
        if entries is not None:
            versions = _check_versions(entries, names, contents, problems)
    errors = {name: "; ".join(found) for name, found in problems.items() if found}
    if errors:
        raise ArchiveInvalid(errors)
    return sorted(versions, key=_history_order)


def _open_zip(content: bytes) -> zipfile.ZipFile:
    """The zip, its size and the sizes its entries declare checked against
    MAX_HISTORY_ZIP_BYTES."""
    limit = MAX_HISTORY_ZIP_BYTES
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


def _no_manifest(names: set[str]) -> str:
    if names & {file_name(prop) for prop in Property}:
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


def _listed_versions(content: bytes, file_count: int, problems: list[str]) -> list[Any] | None:
    """The manifest's `versions`, themselves unchecked; None when the manifest is unusable.
    file_count is how many other files the zip holds."""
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
    versions = manifest["versions"]
    # Every version has its own file. Far more versions than files are not checked one by one:
    # a zip of a few KB can list millions, each with several problems to name.
    if len(versions) > file_count + MAX_WITHOUT_FILE:
        problems.append(
            f"lists {len(versions)} versions, but the zip holds {file_count} "
            f"{'file' if file_count == 1 else 'files'} for them"
        )
        return None
    return versions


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
    refused_bytes = 0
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
        if refused_bytes > MAX_REFUSED_BYTES:
            problems[name].append("not checked, because too much of the zip is invalid already")
            continue
        try:
            # Not utf-8-sig: a byte order mark is part of the stored text.
            text = _decode(contents[name], "utf-8")
            prompt_set = parse_prompt_set(text, prop)
            fingerprint = prompt_set.fingerprint()
        except ValueError as exc:
            problems[name].append(str(exc))
            refused_bytes += len(contents[name])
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
    return problems + [f"{prop.value}: {gap}" for gap in missing_versions(present)]


# -- the History Zip as a file on disk --------------------------------------------------------------


class NothingToExport(Conflict):
    """The database holds no Prompt Set Versions."""


class ExportRefused(Conflict):
    """An export that would lose what the file at its path holds; problems names it all, and
    importable tells whether importing the file first would keep it."""

    def __init__(self, problems: list[str], *, importable: bool) -> None:
        self.problems = problems
        self.importable = importable
        super().__init__(f"nothing was exported: {'; '.join(problems)}")


def read_history_file(path: Path) -> list[PromptSetVersion]:
    """The versions in the History Zip at path; see read_history_zip for what is refused."""
    with path.open("rb") as file:
        # One byte over the cap is enough to know the file is too large.
        return read_history_zip(file.read(MAX_HISTORY_ZIP_BYTES + 1))


def read_seed(path: Path, wanted: Collection[Property]) -> dict[Property, list[PromptSetVersion]]:
    """The whole history of each Property in wanted, oldest version first, from the History Zip
    that seeds a fresh database. The zip is only read when a Property is wanted. It is no error
    when the zip is missing or invalid or lacks a Property: that is logged, and the Property is
    left out."""
    if not wanted:
        return {}
    try:
        versions = read_history_file(path)
    except (OSError, ValueError, TooLarge) as exc:
        logger.warning("no Prompt Sets seeded, %s cannot be used: %s", path, exc)
        return {}
    history = {prop: [v for v in versions if v.property is prop] for prop in wanted}
    for prop, found in history.items():
        if not found:
            logger.warning("no %s Prompt Set seeded: %s holds none", prop.value, path)
    return {prop: found for prop, found in history.items() if found}


def export_history(
    repository: PromptSetRepository, path: Path, *, force: bool = False
) -> list[PromptSetVersion]:
    """Write every stored version to a History Zip at path, and return them. Nothing is written
    when there is none (NothingToExport), or when a file at path holds versions that are not
    stored (ExportRefused) and force is not set."""
    if path.exists() and not force:
        # Before anything seeds an empty database: the seed could conflict with the file, which
        # could then no longer be imported.
        _check_replaceable(path, repository.all_versions(seed=False))
    versions = repository.all_versions()
    if not versions:
        raise NothingToExport("the database holds no Prompt Set Versions")
    write_atomically(path, write_history_zip(versions))
    return versions


def _check_replaceable(path: Path, versions: list[PromptSetVersion]) -> None:
    """ExportRefused when the file at path holds a version that is not among versions, or that
    has a different text there, or is not a valid History Zip."""
    try:
        in_file = read_history_file(path)
    except ArchiveInvalid as exc:
        problems = ["it is not a valid History Zip", *exc.problems]
        raise ExportRefused(problems, importable=False) from exc
    except (ValueError, TooLarge) as exc:
        problem = f"it is not a valid History Zip: {exc}"
        raise ExportRefused([problem], importable=False) from exc
    stored: dict[Property, dict[int, str]] = {prop: {} for prop in Property}
    for version in versions:
        stored[version.property][version.number] = version.text
    problems = []
    for version in in_file:
        text = stored[version.property].get(version.number)
        name = f"{version.property.value}: version {version.number}"
        if text is None:
            problems.append(f"{name} is not in the database")
        elif text != version.text:
            problems.append(f"{name} has a different text in the database")
    if problems:
        raise ExportRefused(problems, importable=_can_import(stored, in_file))


def _can_import(stored: dict[Property, dict[int, str]], versions: list[PromptSetVersion]) -> bool:
    try:
        plan_import(stored, versions)
    except ImportConflict:
        return False
    return True
