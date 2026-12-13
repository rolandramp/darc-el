"""Load the hand-made Ground Truth spreadsheet.

Layout rules (agreed with the author):
- one row per material;
- a row with a DOI starts a Document; the rows below it, up to the next DOI,
  belong to the same Document;
- a blank cell means the Document does not report that value.

The workbook lives at one fixed path (`GROUND_TRUTH_PATH`). `GroundTruthFile` replaces,
restores and deletes it there, keeping the version it replaced as `<name>.previous.xlsx`.
"""

from __future__ import annotations

import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.property_analysis import PROPERTY_QUANTITIES
from infra.doi import normalize_doi
from infra.errors import NotFound
from pydantic import BaseModel, Field
from vocabulary import Property, Quantity

GROUND_TRUTH_PATH_ENV = "GROUND_TRUTH_PATH"
DEFAULT_GROUND_TRUTH_PATH = "/app/data/ground_truth/ground_truth.xlsx"

DOI_COLUMN = "doi"
MATERIAL_COLUMN = "material"
ECONOMIC_VIABILITY_COLUMN = "economic viability"
# Normalized header -> Quantity. Adding a column to the spreadsheet with one of
# these headers makes its Property scorable without code changes.
QUANTITY_COLUMNS: dict[str, Quantity] = {
    "overpotential (mv)": Quantity.OVERPOTENTIAL_MV,
    "activation energy (kj/mol)": Quantity.ACTIVATION_ENERGY_KJ_MOL,
    "stability test (h)": Quantity.DURATION_H,
    "stability test (cv cycles)": Quantity.CYCLES,
    "performance loss (%)": Quantity.PERFORMANCE_LOSS_PCT,
    "catalyst loss (%)": Quantity.CATALYST_LOSS_PCT,
}


def resolve_ground_truth_path() -> Path:
    return Path(os.getenv(GROUND_TRUTH_PATH_ENV, "").strip() or DEFAULT_GROUND_TRUTH_PATH)


class MaterialRow(BaseModel):
    row_number: int = Field(description="1-based spreadsheet row, for tracing back.")
    material: str | None = None
    values: dict[Quantity, float] = Field(default_factory=dict)
    unparsed: dict[Quantity, str] = Field(
        default_factory=dict,
        description="Non-blank cells that are not a number: reported, but no comparable value.",
    )
    economic_viability: str | None = None

    def reports(self, quantity: Quantity) -> bool:
        return quantity in self.values or quantity in self.unparsed


class ExpectedFinding(BaseModel):
    """What the Ground Truth says about one Property in one Document."""

    doi: str
    property: Property
    known: bool = Field(description="False when the spreadsheet has no column for the Property.")
    reported: bool | None = None
    values: dict[Quantity, list[float]] = Field(default_factory=dict)


class GroundTruth(BaseModel):
    source: str
    papers: dict[str, list[MaterialRow]]
    covered_properties: set[Property]
    orphan_rows: list[int] = Field(
        default_factory=list, description="Rows with data above the first DOI row."
    )

    def dois(self) -> list[str]:
        return list(self.papers)

    def expected(self, doi: str, prop: Property) -> ExpectedFinding:
        doi = normalize_doi(doi)
        rows = self.papers[doi]
        if prop not in self.covered_properties:
            return ExpectedFinding(doi=doi, property=prop, known=False)
        if prop is Property.ECONOMIC_VIABILITY:
            reported = any(row.economic_viability for row in rows)
            return ExpectedFinding(doi=doi, property=prop, known=True, reported=reported)
        values: dict[Quantity, list[float]] = {}
        reported = False
        for quantity in PROPERTY_QUANTITIES[prop]:
            for row in rows:
                if row.reports(quantity):
                    reported = True
                if quantity in row.values:
                    values.setdefault(quantity, []).append(row.values[quantity])
        return ExpectedFinding(doi=doi, property=prop, known=True, reported=reported, values=values)

    def missing_from(self, available_dois: set[str]) -> list[str]:
        """Ground Truth Documents that have no counterpart in `available_dois`."""
        available = {normalize_doi(d) for d in available_dois}
        return [doi for doi in self.papers if doi not in available]


def _normalize_header(value: Any) -> str:
    return " ".join(str(value or "").split()).lower()


def _text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _number(value: Any) -> float | str | None:
    """A float, the original text if it isn't a number, or None if blank."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text.replace(",", "."))
    except ValueError:
        return text


def parse_ground_truth_rows(rows: list[tuple[Any, ...]], source: str = "") -> GroundTruth:
    """Build the Ground Truth from spreadsheet rows; the first row is the header."""
    if not rows:
        raise ValueError(f"{source or 'Ground Truth'}: the sheet is empty")
    header = {_normalize_header(name): index for index, name in enumerate(rows[0]) if name}
    for required in (DOI_COLUMN, MATERIAL_COLUMN):
        if required not in header:
            raise ValueError(f"{source or 'Ground Truth'}: missing column {required!r}")

    quantity_columns = {q: header[h] for h, q in QUANTITY_COLUMNS.items() if h in header}
    economic_column = header.get(ECONOMIC_VIABILITY_COLUMN)
    covered = {
        prop
        for prop, quantities in PROPERTY_QUANTITIES.items()
        if any(q in quantity_columns for q in quantities)
    }
    if economic_column is not None:
        covered.add(Property.ECONOMIC_VIABILITY)

    def cell(row: tuple[Any, ...], index: int | None) -> Any:
        return row[index] if index is not None and index < len(row) else None

    papers: dict[str, list[MaterialRow]] = {}
    current: str | None = None
    orphans: list[int] = []
    for row_number, row in enumerate(rows[1:], start=2):
        if all(_text(value) is None for value in row):
            continue
        raw_doi = _text(cell(row, header[DOI_COLUMN]))
        if raw_doi:
            current = normalize_doi(raw_doi)
            papers.setdefault(current, [])
        material_row = MaterialRow(
            row_number=row_number,
            material=_text(cell(row, header[MATERIAL_COLUMN])),
            economic_viability=_text(cell(row, economic_column)),
        )
        for quantity, index in quantity_columns.items():
            parsed = _number(cell(row, index))
            if isinstance(parsed, float):
                material_row.values[quantity] = parsed
            elif isinstance(parsed, str):
                material_row.unparsed[quantity] = parsed
        if current is None:
            orphans.append(row_number)
            continue
        papers[current].append(material_row)

    return GroundTruth(
        source=source, papers=papers, covered_properties=covered, orphan_rows=orphans
    )


def load_ground_truth(path: str | Path, sheet: str | None = None) -> GroundTruth:
    from openpyxl import load_workbook

    path = Path(path)
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        worksheet = workbook[sheet] if sheet else workbook.worksheets[0]
        rows = [tuple(row) for row in worksheet.iter_rows(values_only=True)]
    finally:
        workbook.close()
    return parse_ground_truth_rows(rows, source=str(path))


# -- the workbook file --------------------------------------------------------------------------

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
            truth = load_ground_truth(self.path)
        except Exception as exc:  # report it; the Documents page must still load
            status.error = str(exc) or type(exc).__name__
            return status
        rows = [row for material_rows in truth.papers.values() for row in material_rows]
        status.paper_count = len(truth.papers)
        status.row_count = len(rows)
        status.covered_properties = sorted(truth.covered_properties, key=lambda p: p.value)
        status.orphan_rows = truth.orphan_rows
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
