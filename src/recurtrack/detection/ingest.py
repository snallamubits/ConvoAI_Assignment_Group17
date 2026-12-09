"""Read a statement CSV (bundled sample or upload) into validated transactions (owner: M2).

Ingestion never raises on bad *content*. Every problem is reported in
``IngestResult`` so the dialogue can tell the user exactly what went wrong (FR1, FR9).
It raises only on programming errors (e.g. a wrong argument type).
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field
from pathlib import Path

from recurtrack.detection.validate import RowError, missing_columns, validate_row
from recurtrack.schemas import Transaction

MAX_UPLOAD_BYTES = 2_000_000  # ~20k rows; bigger files are rejected, not truncated
MAX_ROWS = 20_000


@dataclass(frozen=True)
class IngestResult:
    """Outcome of reading one statement.

    Attributes:
        source: File name shown to the user.
        transactions: Valid rows, sorted by (date, txn_id).
        row_errors: Rejected rows, in file order.
        fatal_error: Set when the whole file is unusable (wrong columns, empty, too big,
            not UTF-8). In that case ``transactions`` is empty.
    """

    source: str
    transactions: tuple[Transaction, ...] = ()
    row_errors: tuple[RowError, ...] = ()
    fatal_error: str | None = None
    missing: tuple[str, ...] = field(default=())

    @property
    def ok(self) -> bool:
        """True when at least one valid transaction was loaded."""
        return self.fatal_error is None and bool(self.transactions)


def load_statement_path(path: Path) -> IngestResult:
    """Load a statement from disk (bundled samples)."""
    try:
        data = path.read_bytes()
    except OSError as exc:
        return IngestResult(source=path.name, fatal_error=f"cannot open file: {exc.strerror}")
    return load_statement_bytes(data, source=path.name)


def load_statement_bytes(data: bytes, source: str = "upload.csv") -> IngestResult:
    """Load a statement from raw bytes (Streamlit uploads, API).

    Args:
        data: File content.
        source: Display name.

    Returns:
        ``IngestResult``. Check ``ok`` and ``fatal_error`` before using it.
    """
    if len(data) > MAX_UPLOAD_BYTES:
        return IngestResult(source, fatal_error=f"file is larger than {MAX_UPLOAD_BYTES} bytes")
    try:
        text = data.decode("utf-8-sig")  # tolerate an Excel BOM
    except UnicodeDecodeError:
        return IngestResult(source, fatal_error="file is not UTF-8 text (is it really a CSV?)")
    return parse_csv_text(text, source)


def parse_csv_text(text: str, source: str) -> IngestResult:
    """Parse CSV text: check the header, validate each row, collect errors."""
    reader = csv.DictReader(io.StringIO(text))
    missing = missing_columns(reader.fieldnames)
    if reader.fieldnames is None:
        return IngestResult(source, fatal_error="file is empty")
    if missing:
        return IngestResult(
            source,
            fatal_error=f"missing required columns: {', '.join(missing)}",
            missing=tuple(missing),
        )

    transactions: list[Transaction] = []
    errors: list[RowError] = []
    seen: set[str] = set()
    for index, raw in enumerate(reader):
        if index >= MAX_ROWS:
            return IngestResult(source, fatal_error=f"more than {MAX_ROWS} rows")
        row = {(k or "").strip().lower(): (v or "") for k, v in raw.items()}
        result = validate_row(row, line=index + 2, seen_ids=seen)  # +1 header, +1 1-based
        if isinstance(result, RowError):
            errors.append(result)
        else:
            transactions.append(result)

    if not transactions:
        reason = "no valid transactions" if errors else "statement has no transactions"
        return IngestResult(source, row_errors=tuple(errors), fatal_error=reason)
    transactions.sort(key=lambda t: (t.date, t.txn_id))
    return IngestResult(source, transactions=tuple(transactions), row_errors=tuple(errors))
