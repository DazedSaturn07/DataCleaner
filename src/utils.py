"""
Utility functions for the Hybrid Intelligent Dataset Cleaner.
Provides logging, file I/O, and common helper functions.
"""

import logging
import zipfile
import csv
import os
import sys
import tempfile
import xml.etree.ElementTree as ET
import chardet
from dataclasses import dataclass, field, asdict
from pathlib import Path
from datetime import datetime
from typing import Optional, Union, Tuple, Dict, Any, Literal, List, Set

import numpy as np
import pandas as pd
from rich.console import Console
from rich.logging import RichHandler
from rich.progress import (
    Progress,
    SpinnerColumn,
    TextColumn,
    BarColumn,
    TaskProgressColumn,
)

# Ensure UTF-8 console output on Windows legacy code pages (cp1252), so emitting
# glyphs like the success checkmark never crashes with UnicodeEncodeError when
# stdout/stderr is piped or redirected.
for _std_stream in (sys.stdout, sys.stderr):
    try:
        _std_stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        pass

# ============================================================================
# CONSTANTS
# ============================================================================
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
LOGS_DIR = PROJECT_ROOT / "logs"
ARCHIVE_DIR = PROJECT_ROOT / "Archive"

# Supported file extensions
SUPPORTED_EXTENSIONS = {
    ".csv",
    ".xlsx",
    ".xls",  # Standard formats
    ".parquet",
    ".pq",  # Parquet
    ".feather",
    ".ftr",  # Feather
    ".json",
    ".jsonl",
    ".ndjson",  # JSON records
    ".tsv",
    ".txt",
    ".xes",
    ".xes.gz",  # Delimited tables / event logs
}

# Maximum file size for full loading (500MB)
MAX_FILE_SIZE_MB = 500

# Chunk size for large file processing
CHUNK_SIZE = 50000

# Console for rich output
console = Console()


def discover_dataset_files(root, extensions=None, excluded_dirs=()):
    """Find active dataset inputs without descending into archived artifacts."""
    root = Path(root)
    allowed = set(extensions or SUPPORTED_EXTENSIONS)

    def supported(path):
        extension = (
            ".xes.gz" if path.name.lower().endswith(".xes.gz") else path.suffix.lower()
        )
        return path.is_file() and extension in allowed

    if root.is_file():
        return [root] if supported(root) else []
    if not root.is_dir():
        return []
    excluded = [
        ARCHIVE_DIR.resolve(),
        *(Path(path).resolve() for path in excluded_dirs),
    ]

    def inactive(path):
        return any(path.resolve().is_relative_to(folder) for folder in excluded)

    if inactive(root):
        return []
    files = []
    for directory, subdirs, names in os.walk(root, followlinks=False):
        current = Path(directory)
        subdirs[:] = [name for name in subdirs if not inactive(current / name)]
        files.extend(
            current / name
            for name in names
            if supported(current / name) and not inactive(current / name)
        )
    return sorted(files)


SPREADSHEET_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
PACKAGE_REL_NS = "{http://schemas.openxmlformats.org/package/2006/relationships}"
OFFICE_REL_ID = (
    "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
)


# ============================================================================
# LOAD DIAGNOSTICS
# ============================================================================
@dataclass
class LoadDiagnostics:
    """
    Structured, evidence-backed record of how a dataset was ingested.

    Attached to the cleaning result so reports can show *honest* provenance
    (what encoding/delimiter was used, how many malformed lines were recovered
    or skipped, and whether the file failed and why) instead of optimistic
    quality claims.
    """

    file_path: str = ""
    extension: str = ""
    encoding_used: Optional[str] = None
    encoding_confidence: Optional[float] = None
    delimiter_used: Optional[str] = None
    delimiter_confidence: Optional[float] = None
    parser_engine: Optional[str] = None  # 'c' | 'python' | 'manual' | engine name
    total_lines: Optional[int] = None  # raw non-empty lines in the source (CSV)
    parsed_rows: Optional[int] = None  # rows in the final DataFrame
    recovered_rows: int = 0  # rows kept after malformed-line recovery
    skipped_rows: int = 0  # malformed lines dropped during recovery
    had_nul_bytes: bool = False
    control_bytes_stripped: int = 0
    encoding_fallback_used: bool = False
    recovery_used: bool = False
    # None means "loaded cleanly". Otherwise a short machine-readable reason.
    failure_class: Optional[str] = (
        None  # 'encoding'|'delimiter'|'parse'|'empty'|'io'|'unsupported'
    )
    notes: List[str] = field(default_factory=list)

    def add_note(self, message: str) -> None:
        if message and message not in self.notes:
            self.notes.append(message)

    @property
    def succeeded(self) -> bool:
        return self.failure_class is None

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DatasetLoadError(Exception):
    """Raised when a dataset cannot be loaded even after recovery attempts."""

    def __init__(self, message: str, diagnostics: Optional[LoadDiagnostics] = None):
        super().__init__(message)
        self.diagnostics = diagnostics


# Delimiter byte (NUL) and control chars to strip during CSV sanitisation.
# Keep tab (\t), newline (\n), carriage return (\r); drop the rest below 0x20.
_ALLOWED_CONTROL_BYTES = {0x09, 0x0A, 0x0D}


# ============================================================================
# LOGGING SETUP
# ============================================================================
def setup_logging(
    log_level: int = logging.INFO, log_to_file: bool = True, log_name: str = "cleaner"
) -> logging.Logger:
    """
    Configure logging with both console and file handlers.

    Args:
        log_level: Logging level (default: INFO)
        log_to_file: Whether to also log to file
        log_name: Name for the log file

    Returns:
        Configured logger instance
    """
    # Ensure logs directory exists
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    # Create logger
    logger = logging.getLogger("hybrid_cleaner")
    logger.setLevel(log_level)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    # Rich console handler for beautiful output
    console_handler = RichHandler(
        console=console, show_time=True, show_path=False, markup=True
    )
    console_handler.setLevel(log_level)
    console_format = logging.Formatter("%(message)s")
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)

    # File handler for persistent logs
    if log_to_file:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = LOGS_DIR / f"{log_name}_{timestamp}.log"
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(log_level)
        file_format = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        file_handler.setFormatter(file_format)
        logger.addHandler(file_handler)

    return logger


def get_logger() -> logging.Logger:
    """Get or create the application logger."""
    logger = logging.getLogger("hybrid_cleaner")
    if not logger.handlers:
        return setup_logging()
    return logger


# ============================================================================
# FILE I/O UTILITIES
# ============================================================================
def detect_encoding(file_path: Union[str, Path]) -> str:
    """
    Detect file encoding using chardet.

    Args:
        file_path: Path to the file

    Returns:
        Detected encoding string
    """
    encoding, _confidence = detect_encoding_with_confidence(file_path)
    return encoding


def detect_encoding_with_confidence(file_path: Union[str, Path]) -> Tuple[str, float]:
    """
    Detect file encoding and return the chardet confidence alongside it.

    Returns:
        Tuple of (encoding, confidence in 0..1). Confidence reflects the raw
        chardet detection even when we fall back to utf-8 for safety.
    """
    file_path = Path(file_path)

    # Read a sample of the file for detection
    with open(file_path, "rb") as f:
        raw_data = f.read(100000)  # Read first 100KB

    result = chardet.detect(raw_data)
    encoding = result.get("encoding", "utf-8")
    confidence = float(result.get("confidence", 0) or 0.0)

    logger = get_logger()
    logger.debug(f"Detected encoding: {encoding} (confidence: {confidence:.2%})")

    # Fallback to utf-8 if detection failed or low confidence.
    # chardet often reports "ascii" when the first sample is ASCII-only,
    # even if later rows contain valid UTF-8 characters.
    if encoding is None or confidence < 0.5:
        encoding = "utf-8"
    elif encoding.lower() in {"ascii", "us-ascii"}:
        encoding = "utf-8"

    return encoding, confidence


def _csv_encoding_candidates(file_path: Union[str, Path]) -> List[str]:
    """Return ordered CSV encodings to try.

    Prefer UTF variants and Windows-1252 before low-confidence single-byte
    guesses such as MacRoman, which can decode dirty Western exports without
    errors but corrupt characters like "Ê" and "ë".
    """
    detected = detect_encoding(file_path)
    candidates = [
        *([detected] if detected.lower().startswith(("utf-16", "utf-32")) else []),
        "utf-8",
        "utf-8-sig",
        "cp1252",
        detected,
        "latin1",
    ]

    unique_candidates: List[str] = []
    seen = set()
    for encoding in candidates:
        key = encoding.lower()
        if key not in seen:
            unique_candidates.append(encoding)
            seen.add(key)

    return unique_candidates


def _trim_trailing_empty_fields(row: List[str]) -> List[str]:
    """Return row fields without delimiter-only trailing empties."""
    trimmed = list(row)
    while trimmed and str(trimmed[-1]).strip() == "":
        trimmed.pop()
    return trimmed


def _detect_csv_delimiter(file_path: Union[str, Path], encoding: str) -> str:
    """Return the most likely CSV delimiter (back-compat wrapper)."""
    delimiter, _confidence = _detect_csv_delimiter_with_confidence(file_path, encoding)
    return delimiter


def _detect_csv_delimiter_with_confidence(
    file_path: Union[str, Path], encoding: str
) -> Tuple[str, float]:
    """
    Detect CSV delimiter using field-count consistency and width.

    csv.Sniffer is easily fooled by dirty exports with trailing commas while
    the real separator is semicolon. Prefer the delimiter that produces the
    widest consistently shaped rows.

    Returns:
        Tuple of (delimiter, confidence in 0..1). Confidence is the share of
        sampled rows that match the winning delimiter's modal field count.
    """
    candidates = [",", ";", "\t", "|"]
    sample_rows: List[str] = []
    try:
        with open(file_path, "r", encoding=encoding, errors="replace", newline="") as f:
            for _ in range(50):
                line = f.readline()
                if not line:
                    break
                if line.strip():
                    sample_rows.append(line)
    except UnicodeError:
        return ",", 0.0

    if not sample_rows:
        return ",", 0.0

    best_delimiter = ","
    best_score = (-1.0, -1.0, -1.0)
    best_consistency = 0.0

    for delimiter in candidates:
        counts: List[int] = []
        for row in csv.reader(sample_rows, delimiter=delimiter):
            counts.append(len(_trim_trailing_empty_fields(row)))

        useful_counts = [count for count in counts if count > 1]
        if not useful_counts:
            continue

        mode_count = max(set(useful_counts), key=useful_counts.count)
        consistency = useful_counts.count(mode_count) / len(useful_counts)
        median_width = sorted(useful_counts)[len(useful_counts) // 2]
        header_width = useful_counts[0]

        score = (consistency, float(median_width), float(header_width))
        if score > best_score:
            best_score = score
            best_delimiter = delimiter
            best_consistency = consistency

    return best_delimiter, round(best_consistency, 4)


def _file_has_nul_bytes(
    file_path: Union[str, Path], sample_size: int = 1_000_000
) -> bool:
    """Cheaply check whether a file contains NUL bytes in its first chunk."""
    try:
        with open(file_path, "rb") as f:
            return b"\x00" in f.read(sample_size)
    except OSError:
        return False


def _sanitize_text_file(file_path, encoding, diag=None):
    src = Path(file_path)
    fd, name = tempfile.mkstemp(suffix=src.suffix, prefix="cleaniq_sanitized_")
    os.close(fd)
    path = Path(name)
    stripped = 0
    had_nul = False
    delete_chars = {i: None for i in range(32) if i not in _ALLOWED_CONTROL_BYTES}
    delete_chars[127] = None
    try:
        with (
            src.open(encoding=encoding, errors="strict", newline="") as source,
            path.open("w", encoding="utf-8", newline="") as target,
        ):
            while chunk := source.read(65536):
                had_nul = had_nul or "\x00" in chunk
                cleaned = chunk.translate(delete_chars)
                stripped += len(chunk) - len(cleaned)
                target.write(cleaned)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    if diag:
        diag.had_nul_bytes = had_nul
        diag.control_bytes_stripped = stripped
        diag.recovery_used = stripped > 0
        diag.add_note(
            f"Decoded source as {encoding}; parsed a UTF-8 copy with {stripped} control characters removed"
        )
    return path


def _count_csv_lines(file_path: Union[str, Path], encoding: str) -> Optional[int]:
    """Count non-empty raw lines for row reconciliation. Best-effort."""
    try:
        total = 0
        with open(file_path, "r", encoding=encoding, errors="replace", newline="") as f:
            for line in f:
                if line.strip():
                    total += 1
        return total
    except (OSError, UnicodeError):
        return None


def _read_csv_with_recovery(
    file_path: Union[str, Path],
    read_kwargs: Dict[str, Any],
    diag: LoadDiagnostics,
    chunksize: Optional[int] = None,
    nrows: Optional[int] = None,
) -> pd.DataFrame:
    """Validate record shape before parsing; retain every field in ragged tables."""
    base = dict(read_kwargs)
    if nrows is not None:
        base["nrows"] = nrows

    def _concat_chunks(reader) -> pd.DataFrame:
        parts = list(reader)
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    # Check shape before pandas can silently reinterpret excess fields as an index.
    encoding = base.get("encoding", "utf-8")
    delimiter = base.get("sep", ",")
    with open(file_path, encoding=encoding, newline="") as stream:
        reader = csv.reader(stream, delimiter=delimiter, strict=True)
        header = next(reader, [])
        if not header:
            raise ValueError("The input file is empty")
        record_count = 0
        ragged = False
        width = len(header)
        for record in reader:
            if not record:
                continue
            if nrows is not None and record_count >= nrows:
                break
            width = max(width, len(record))
            ragged = ragged or len(record) != len(header)
            record_count += 1
    if ragged or len(set(header)) != len(header):
        names = header + [
            f"recovered_field_{i + 1}" for i in range(width - len(header))
        ]
        with open(file_path, encoding=encoding, newline="") as stream:
            reader = csv.reader(stream, delimiter=delimiter, strict=True)
            next(reader)
            normalized = []
            for row in reader:
                if not row:
                    continue
                if nrows is not None and len(normalized) >= nrows:
                    break
                normalized.append(row + [None] * (width - len(row)))
        df = pd.DataFrame(normalized, columns=names).replace("", None)
        diag.parser_engine = "manual"
        diag.recovery_used = True
        diag.recovered_rows = len(df)
        diag.add_note(
            "Preserved ragged records: padded missing fields and retained extra fields; review schema before Power BI import"
        )
        return df
    base.update(dtype=object, keep_default_na=False, na_values=[""], index_col=False)
    if chunksize is not None:
        df = _concat_chunks(pd.read_csv(file_path, **base, chunksize=chunksize))
    else:
        df = pd.read_csv(file_path, **base)
    diag.parser_engine = "c"
    return df


def _local_xml_name(tag: str) -> str:
    """Return an XML local name without its namespace."""
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _xlsx_sheet_path(zf: zipfile.ZipFile, sheet_name: Union[str, int]) -> Optional[str]:
    """Resolve a workbook sheet name/index to its internal .xlsx XML path."""
    workbook = ET.fromstring(zf.read("xl/workbook.xml"))
    rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))

    rel_targets = {
        rel.attrib.get("Id"): rel.attrib.get("Target", "")
        for rel in rels.findall(f"{PACKAGE_REL_NS}Relationship")
    }

    sheets = workbook.findall(f".//{SPREADSHEET_NS}sheet")
    if not sheets:
        return None

    if isinstance(sheet_name, str):
        selected = next(
            (sheet for sheet in sheets if sheet.attrib.get("name") == sheet_name), None
        )
    else:
        selected = sheets[sheet_name] if 0 <= sheet_name < len(sheets) else None

    if selected is None:
        return None

    rel_id = selected.attrib.get(OFFICE_REL_ID)
    target = rel_targets.get(rel_id, "")
    if not target:
        return None

    target = target.replace("\\", "/")
    if target.startswith("/"):
        return target.lstrip("/")
    if target.startswith("xl/"):
        return target
    return f"xl/{target}"


def _xlsx_column_index(cell_ref: Optional[str], fallback: int) -> int:
    """Convert an Excel cell reference like AB1 to a zero-based column index."""
    if not cell_ref:
        return fallback

    index = 0
    found_letter = False
    for char in cell_ref:
        if not char.isalpha():
            break
        found_letter = True
        index = index * 26 + (ord(char.upper()) - ord("A") + 1)

    return index - 1 if found_letter else fallback


def _xlsx_shared_strings(
    zf: zipfile.ZipFile, needed_indices: Set[int]
) -> Dict[int, str]:
    """Read only the shared strings needed by the header row."""
    if not needed_indices or "xl/sharedStrings.xml" not in zf.namelist():
        return {}

    values: Dict[int, str] = {}
    current_index = -1
    text_parts: List[str] = []

    with zf.open("xl/sharedStrings.xml") as shared_xml:
        for event, elem in ET.iterparse(shared_xml, events=("start", "end")):
            name = _local_xml_name(elem.tag)

            if event == "start" and name == "si":
                current_index += 1
                text_parts = []
            elif event == "end" and name == "t":
                text_parts.append(elem.text or "")
            elif event == "end" and name == "si":
                if current_index in needed_indices:
                    values[current_index] = "".join(text_parts)
                    if len(values) == len(needed_indices):
                        break
                elem.clear()

    return values


def _read_xlsx_header_fast(
    file_path: Union[str, Path], sheet_name: Union[str, int] = 0
) -> Optional[List[str]]:
    """Read the first row of an .xlsx sheet without loading the workbook."""
    try:
        with zipfile.ZipFile(file_path) as zf:
            sheet_path = _xlsx_sheet_path(zf, sheet_name)
            if sheet_path is None or sheet_path not in zf.namelist():
                return None

            cells: Dict[int, Any] = {}
            shared_indices: Set[int] = set()
            in_first_row = False
            cell_ref: Optional[str] = None
            cell_type: Optional[str] = None
            cell_value = ""
            fallback_col = 0

            with zf.open(sheet_path) as sheet_xml:
                for event, elem in ET.iterparse(sheet_xml, events=("start", "end")):
                    name = _local_xml_name(elem.tag)

                    if event == "start" and name == "row":
                        if in_first_row:
                            break
                        in_first_row = True
                    elif in_first_row and event == "start" and name == "c":
                        cell_ref = elem.attrib.get("r")
                        cell_type = elem.attrib.get("t")
                        cell_value = ""
                    elif in_first_row and event == "end" and name in {"v", "t"}:
                        cell_value = elem.text or ""
                    elif in_first_row and event == "end" and name == "c":
                        col_idx = _xlsx_column_index(cell_ref, fallback_col)
                        fallback_col = max(fallback_col + 1, col_idx + 1)
                        if cell_type == "s":
                            try:
                                shared_index = int(cell_value)
                                shared_indices.add(shared_index)
                                cells[col_idx] = ("shared", shared_index)
                            except ValueError:
                                cells[col_idx] = cell_value
                        else:
                            cells[col_idx] = cell_value
                    elif in_first_row and event == "end" and name == "row":
                        break

                    if event == "end":
                        elem.clear()

            if not cells:
                return []

            shared_values = _xlsx_shared_strings(zf, shared_indices)
            max_col = max(cells) + 1
            columns: List[str] = []
            for idx in range(max_col):
                value = cells.get(idx)
                if isinstance(value, tuple) and value[0] == "shared":
                    value = shared_values.get(value[1], "")
                columns.append(
                    str(value) if value not in {None, ""} else f"Unnamed_{idx}"
                )

            return columns
    except Exception:
        return None


def _reset_file_progress(
    progress: Optional[Progress],
    progress_task_id: Optional[int],
    description: str,
    total: int,
) -> bool:
    """Show/reset the active file-loading progress task."""
    if progress is None or progress_task_id is None:
        return False

    progress.update(
        progress_task_id,
        description=description,
        total=max(total, 1),
        completed=0,
        visible=True,
    )
    progress.refresh()
    return True


def _update_file_progress(
    progress: Optional[Progress],
    progress_task_id: Optional[int],
    completed: int,
    total: int,
    force: bool = False,
) -> None:
    """Advance the active file-loading progress task."""
    if progress is None or progress_task_id is None:
        return

    progress.update(progress_task_id, completed=min(completed, max(total, 1)))
    if force:
        progress.refresh()


def _hide_file_progress(
    progress: Optional[Progress], progress_task_id: Optional[int]
) -> None:
    """Hide the active file-loading task after a file finishes."""
    if progress is None or progress_task_id is None:
        return

    progress.update(progress_task_id, visible=False)
    progress.refresh()


def _read_xlsx_with_progress(
    file_path: Union[str, Path],
    sheet_name: Union[str, int],
    max_rows: Optional[int],
    progress: Optional[Progress],
    progress_task_id: Optional[int],
    progress_description: str,
) -> pd.DataFrame:
    """Stream an .xlsx sheet while updating row-based file progress."""
    from openpyxl import load_workbook

    wb = load_workbook(file_path, read_only=True, data_only=True)
    try:
        ws = (
            wb[sheet_name] if isinstance(sheet_name, str) else wb.worksheets[sheet_name]
        )
        # ws.max_row can be None for xlsx files without dimension/extent metadata
        ws_max_row: int = ws.max_row if ws.max_row is not None else 0
        safe_data_rows = max(ws_max_row - 1, 0)
        row_limit = max_rows if max_rows is not None else safe_data_rows
        total_rows = (
            min(safe_data_rows, row_limit) if row_limit is not None else safe_data_rows
        )
        total_rows = max(total_rows, 1)

        show_progress = _reset_file_progress(
            progress, progress_task_id, progress_description, total_rows
        )

        rows_iter = ws.iter_rows(values_only=True)
        header = next(rows_iter, None)
        if header is None:
            _update_file_progress(
                progress, progress_task_id, total_rows, total_rows, force=True
            )
            return pd.DataFrame()

        columns = [
            str(value) if value is not None else f"Unnamed_{idx}"
            for idx, value in enumerate(header)
        ]

        records = []
        loaded_rows = 0
        refresh_every = 5000

        for row in rows_iter:
            if max_rows is not None and loaded_rows >= max_rows:
                break

            records.append(row)
            loaded_rows += 1

            if show_progress and loaded_rows % refresh_every == 0:
                _update_file_progress(
                    progress, progress_task_id, loaded_rows, total_rows
                )

        _update_file_progress(
            progress, progress_task_id, total_rows, total_rows, force=True
        )
        return pd.DataFrame(records, columns=columns)
    finally:
        wb.close()


def get_file_info(file_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Get file information including size and type.

    Args:
        file_path: Path to the file

    Returns:
        Dictionary with file information
    """
    p = Path(file_path)

    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")

    size_bytes = p.stat().st_size
    size_mb = size_bytes / (1024 * 1024)

    return {
        "path": str(p.absolute()),
        "name": p.name,
        "extension": p.suffix.lower(),
        "size_bytes": size_bytes,
        "size_mb": round(size_mb, 2),
        "is_large": size_mb > MAX_FILE_SIZE_MB,
    }


def load_dataset(
    file_path: Union[str, Path],
    sheet_name: Union[str, int] = 0,
    use_chunks: bool = False,
    max_rows: Optional[int] = None,
    silent: bool = False,
    progress: Optional[Progress] = None,
    progress_task_id: Optional[int] = None,
    progress_description: Optional[str] = None,
    diagnostics: Optional[LoadDiagnostics] = None,
    delimiter: Optional[str] = None,
    encoding: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load a dataset from CSV, Excel, or Parquet file with encoding detection.
    Supports smart sampling for large files.

    Args:
        file_path: Path to the input file
        sheet_name: Sheet name or index for Excel files
        use_chunks: Whether to load in chunks for large files
        max_rows: Maximum rows to load (samples if file is larger)
        silent: Whether to suppress user-facing load messages
        progress: Optional Rich progress instance for per-file load progress
        progress_task_id: Optional task id to reuse for per-file load progress
        progress_description: Optional display label for the file progress task

    Returns:
        Loaded DataFrame
    """
    file_path = Path(file_path)
    logger = get_logger()
    if max_rows is not None and max_rows < 0:
        raise ValueError("max_rows must be non-negative")
    if delimiter is not None and len(delimiter) != 1:
        raise ValueError("Delimiter must be one character")
    if sheet_name is None or isinstance(sheet_name, list):
        raise ValueError(
            "Select one Excel sheet by name or index; concatenating sheets can change the table grain"
        )
    requested_delimiter, requested_encoding = delimiter, encoding

    # Validate file
    file_info = get_file_info(file_path)
    extension = (
        ".xes.gz"
        if file_path.name.lower().endswith(".xes.gz")
        else file_info["extension"]
    )

    if diagnostics is not None:
        diagnostics.file_path = str(file_path)
        diagnostics.extension = extension

    if extension not in SUPPORTED_EXTENSIONS:
        if diagnostics is not None:
            diagnostics.failure_class = "unsupported"
        raise ValueError(
            f"Unsupported file type: {extension}. "
            f"Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    msg = f"Loading file: {file_info['name']} ({file_info['size_mb']} MB)"
    if max_rows is not None:
        msg += f" [Max Rows: {max_rows:,}]"

    if not silent:
        logger.info(msg)
    else:
        logger.debug(msg)

    try:
        df = None
        file_progress_label = progress_description or f"Loading {file_info['name']}"
        use_file_progress = (
            not silent and progress is not None and progress_task_id is not None
        )

        if extension in {".csv", ".tsv", ".txt"}:
            # --- Diagnostics: encoding + delimiter confidence ---
            _enc_guess, _enc_conf = detect_encoding_with_confidence(file_path)
            _enc_guess = requested_encoding or _enc_guess
            csv_source_path: Path = file_path
            sanitized_tmp: Optional[Path] = None

            # Sanitize NUL/control bytes up-front so the parser never chokes.
            if _file_has_nul_bytes(file_path):
                try:
                    sanitized_tmp = _sanitize_text_file(
                        file_path, _enc_guess, diagnostics
                    )
                    csv_source_path = sanitized_tmp
                    if not silent:
                        logger.warning(
                            "Stripped NUL/control bytes from CSV before parsing"
                        )
                except (OSError, UnicodeError) as e:
                    logger.debug(f"NUL sanitisation failed, parsing original: {e}")

            if diagnostics is not None:
                diagnostics.encoding_confidence = round(_enc_conf, 4)
                diagnostics.total_lines = _count_csv_lines(
                    csv_source_path, "utf-8" if sanitized_tmp else _enc_guess
                )

            def read_csv_with_encoding(encoding: str) -> pd.DataFrame:
                delimiter, delim_conf = _detect_csv_delimiter_with_confidence(
                    csv_source_path, encoding
                )
                if diagnostics is not None:
                    diagnostics.delimiter_used = delimiter
                    diagnostics.delimiter_confidence = delim_conf
                read_csv_kwargs = {
                    "encoding": encoding,
                    "sep": delimiter,
                    "low_memory": False,
                }
                if requested_delimiter is not None or extension == ".tsv":
                    delimiter = requested_delimiter or "\t"
                    read_csv_kwargs["sep"] = delimiter
                    if diagnostics is not None:
                        diagnostics.delimiter_used = delimiter
                local_diag = (
                    diagnostics if diagnostics is not None else LoadDiagnostics()
                )

                if use_chunks or file_info["is_large"] or max_rows is not None:
                    if max_rows is not None:
                        if not silent:
                            logger.info(f"Loading up to {max_rows:,} rows from CSV")
                        if use_file_progress:
                            _reset_file_progress(
                                progress,
                                progress_task_id,
                                file_progress_label,
                                max_rows,
                            )
                        df_local = _read_csv_with_recovery(
                            csv_source_path, read_csv_kwargs, local_diag, nrows=max_rows
                        )
                        if use_file_progress:
                            _update_file_progress(
                                progress,
                                progress_task_id,
                                max_rows,
                                max_rows,
                                force=True,
                            )
                        return df_local

                    if not silent:
                        logger.info(f"Using chunked loading (chunk_size={CHUNK_SIZE})")
                    df_local = _read_csv_with_recovery(
                        csv_source_path,
                        read_csv_kwargs,
                        local_diag,
                        chunksize=CHUNK_SIZE,
                    )
                    if not silent:
                        logger.warning(
                            "Large file loading without max_rows target. Loading all rows, which may require significant memory."
                        )
                    return df_local

                return _read_csv_with_recovery(
                    csv_source_path, read_csv_kwargs, local_diag
                )

            last_decode_error: Optional[UnicodeDecodeError] = None
            try:
                candidates = (
                    ["utf-8"]
                    if sanitized_tmp
                    else [requested_encoding]
                    if requested_encoding
                    else _csv_encoding_candidates(csv_source_path)
                )
                for index, encoding in enumerate(candidates):
                    try:
                        df = read_csv_with_encoding(encoding)
                        if diagnostics is not None:
                            diagnostics.encoding_used = encoding
                            diagnostics.encoding_fallback_used = index > 0
                        if index > 0 and not silent:
                            logger.info(
                                f"Loaded CSV using fallback encoding: {encoding}"
                            )
                        break
                    except UnicodeDecodeError as e:
                        _hide_file_progress(progress, progress_task_id)
                        last_decode_error = e
                        if not silent:
                            logger.warning(
                                f"CSV decode failed with {encoding}; trying fallback encoding"
                            )

                if df is None and last_decode_error is not None:
                    if diagnostics is not None:
                        diagnostics.failure_class = "encoding"
                        diagnostics.add_note(
                            f"All encodings failed: {last_decode_error}"
                        )
                    raise last_decode_error
            finally:
                if sanitized_tmp is not None:
                    try:
                        sanitized_tmp.unlink(missing_ok=True)
                    except OSError:
                        pass

        elif extension in {".xlsx", ".xls"}:
            # Fast path for headers-only read on Excel
            if max_rows == 0 and extension == ".xlsx":
                try:
                    columns = _read_xlsx_header_fast(file_path, sheet_name)
                    if columns is not None:
                        df = pd.DataFrame(columns=columns)
                except Exception as e:
                    logger.debug(
                        f"Fast Excel header read failed, falling back to openpyxl: {e}"
                    )
                    df = None

                if df is None:
                    try:
                        from openpyxl import load_workbook

                        wb = load_workbook(file_path, read_only=True, data_only=True)
                        ws = (
                            wb[sheet_name]
                            if isinstance(sheet_name, str)
                            else wb.worksheets[sheet_name]
                        )
                        # Get only the first row for headers
                        columns = []
                        for row in ws.iter_rows(min_row=1, max_row=1, values_only=True):
                            columns = [
                                str(c) if c is not None else f"Unnamed_{i}"
                                for i, c in enumerate(row)
                            ]
                            break
                        df = pd.DataFrame(columns=columns)
                        wb.close()
                    except Exception as e:
                        logger.debug(f"openpyxl header read failed, falling back: {e}")
                        df = None

            if df is None:
                engine: Literal["openpyxl", "xlrd"] = (
                    "openpyxl" if extension == ".xlsx" else "xlrd"
                )
                from typing import cast as _cast

                # Use nrows if supported and max_rows is set
                if extension == ".xlsx" and use_file_progress and max_rows != 0:
                    df = _read_xlsx_with_progress(
                        file_path,
                        sheet_name,
                        max_rows,
                        progress,
                        progress_task_id,
                        file_progress_label,
                    )
                    raw = df
                else:
                    if use_file_progress:
                        _reset_file_progress(
                            progress, progress_task_id, file_progress_label, 100
                        )

                    read_kwargs = {
                        "sheet_name": sheet_name,
                        "engine": engine,
                        "dtype": object,
                        "keep_default_na": False,
                        "na_values": [""],
                    }
                    if max_rows is not None:
                        read_kwargs["nrows"] = max_rows

                    raw = pd.read_excel(file_path, **read_kwargs)
                    if use_file_progress:
                        _update_file_progress(
                            progress, progress_task_id, 100, 100, force=True
                        )

                if isinstance(raw, pd.DataFrame):
                    df = raw
                else:
                    sheets: Dict[Any, pd.DataFrame] = _cast(
                        Dict[Any, pd.DataFrame], _cast(object, raw)
                    )
                    df = pd.concat(list(sheets.values()), ignore_index=True)
                    if max_rows is not None and len(df) > max_rows:
                        df = df.iloc[:max_rows]

        elif extension in {".parquet", ".pq"}:
            logger.info("Loading Parquet file")
            try:
                import pyarrow.parquet as pq  # type: ignore[import-untyped]

                if max_rows is not None:
                    pf = pq.ParquetFile(file_path)
                    if max_rows == 0:
                        df = pd.DataFrame(columns=pf.schema.names)
                    else:
                        import pyarrow as pa

                        batches, count = [], 0
                        for batch in pf.iter_batches(batch_size=max(1, max_rows)):
                            batches.append(batch)
                            count += len(batch)
                            if count >= max_rows:
                                break
                        df = (
                            pa.Table.from_batches(batches)
                            .slice(0, max_rows)
                            .to_pandas()
                            if batches
                            else pd.DataFrame(columns=pf.schema.names)
                        )
                else:
                    df = pd.read_parquet(file_path)
            except ImportError:
                df = pd.read_parquet(file_path)
                if max_rows is not None and len(df) > max_rows:
                    df = df.iloc[:max_rows]

        elif extension in {".feather", ".ftr"}:
            logger.info("Loading Feather file")
            df = pd.read_feather(file_path)
            if max_rows is not None and len(df) > max_rows:
                df = df.iloc[:max_rows]

        elif extension in {".json", ".jsonl", ".ndjson"}:
            from .file_formats import json_table

            df = json_table(file_path, lines=extension != ".json", max_rows=max_rows)
        elif extension in {".xes", ".xes.gz"}:
            from .file_formats import xes_table

            df = xes_table(file_path, max_rows=max_rows)
            if diagnostics is not None:
                diagnostics.add_note(
                    "XES flattened to one row per event; case attributes prefixed case:, trace/event order retained"
                )

        if df is None:
            raise ValueError(f"Failed to load data from {file_path}")

        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"Expected DataFrame, got {type(df).__name__}")

        # Nested Parquet/Feather cells remain one cell as structured JSON text.
        import json

        for col_index in range(len(df.columns)):
            series = df.iloc[:, col_index]
            complex_mask = series.map(
                lambda v: isinstance(v, (dict, list, tuple, np.ndarray))
            )
            if complex_mask.any():
                df.isetitem(
                    col_index,
                    series.map(
                        lambda v: (
                            json.dumps(
                                v.tolist() if isinstance(v, np.ndarray) else v,
                                ensure_ascii=False,
                                default=str,
                            )
                            if isinstance(v, (dict, list, tuple, np.ndarray))
                            else v
                        )
                    ),
                )
                if diagnostics:
                    diagnostics.add_note(
                        f"Nested cells in column {series.name} retained as JSON text"
                    )

        if diagnostics is not None:
            diagnostics.parsed_rows = int(len(df))
            if not diagnostics.recovery_used and not diagnostics.recovered_rows:
                diagnostics.recovered_rows = int(len(df))
            if len(df) == 0:
                diagnostics.add_note("Loaded file produced zero data rows")

        if not silent:
            logger.info(
                f"Loaded successfully: {df.shape[0]:,} rows × {df.shape[1]} columns"
            )
        _hide_file_progress(progress, progress_task_id)
        return df

    except (OSError, ValueError, TypeError, csv.Error, ET.ParseError, ImportError) as e:
        _hide_file_progress(progress, progress_task_id)
        if diagnostics is not None and diagnostics.failure_class is None:
            if isinstance(e, pd.errors.ParserError):
                diagnostics.failure_class = "parse"
            elif isinstance(e, OSError):
                diagnostics.failure_class = "io"
            else:
                diagnostics.failure_class = "parse"
            diagnostics.add_note(f"Load failed: {e}")
        logger.error(f"Failed to load file: {e}")
        raise


def load_dataset_with_diagnostics(
    file_path: Union[str, Path], **kwargs: Any
) -> Tuple[pd.DataFrame, LoadDiagnostics]:
    """
    Resilient loader that returns the DataFrame together with structured
    LoadDiagnostics describing exactly how ingestion went (encoding, delimiter,
    recovered/skipped rows, sanitisation, and failure class).

    On unrecoverable input this re-raises DatasetLoadError carrying the
    populated diagnostics so callers can route the file to review with a
    clear, honest reason instead of a raw tokenizer traceback.
    """
    diagnostics = LoadDiagnostics()
    try:
        df = load_dataset(file_path, diagnostics=diagnostics, **kwargs)
        return df, diagnostics
    except (
        OSError,
        ValueError,
        TypeError,
        csv.Error,
        ET.ParseError,
        ImportError,
    ) as exc:
        if diagnostics.failure_class is None:
            diagnostics.failure_class = "parse"
            diagnostics.add_note(f"Load failed: {exc}")
        raise DatasetLoadError(str(exc), diagnostics) from exc


def save_dataset(
    df: pd.DataFrame,
    output_path: Union[str, Path],
    include_excel: bool = True,
    include_csv: bool = True,
    excel_enable_filters: bool = False,
) -> Tuple[Optional[Path], Optional[Path]]:
    """
    Save dataset to CSV and optionally Excel with professional formatting.

    Args:
        df: DataFrame to save
        output_path: Base output path (without extension)
        include_excel: Whether to also save as Excel
        include_csv: Whether to save CSV output
        excel_enable_filters: Whether to add autofilter dropdowns in headers

    Returns:
        Tuple of (CSV path or None, Excel path or None)
    """
    out = Path(output_path)
    logger = get_logger()

    # Ensure output directory exists
    out.parent.mkdir(parents=True, exist_ok=True)

    if not include_csv and not include_excel:
        raise ValueError("At least one output format must be enabled")

    if include_excel and (len(df) > 1_048_575 or len(df.columns) > 16_384):
        raise ValueError("Excel worksheet limits exceeded; choose CSV output")

    # Save CSV
    csv_path = None
    if include_csv:
        csv_path = Path(str(out) + ".csv")
        df.to_csv(csv_path, index=False, encoding="utf-8")
        logger.info(f"Saved CSV: {csv_path}")

    # Save Excel with professional formatting
    excel_path = None
    if include_excel:
        excel_path = Path(str(out) + ".xlsx")
        _save_formatted_excel(df, excel_path, enable_filters=excel_enable_filters)
        logger.info(f"Saved Excel: {excel_path}")

    return csv_path, excel_path


def _save_formatted_excel(
    df: pd.DataFrame, excel_path: Path, enable_filters: bool = False
):
    """
    Save DataFrame to Excel with comprehensive formatting.
    Equivalent to Excel operations: Alt+H+O (Format), Alt+H+A (Align), etc.

    Features:
    - Auto-fit column widths (Alt+H+O+I)
    - Auto-fit row heights (Alt+H+O+A)
    - Center align headers (Alt+H+A+C)
    - Left align data cells (Alt+H+A+L)
    - Wrap text for long content (Alt+H+W)
    - Freeze header row (View > Freeze Panes)
    - Add auto-filter (Ctrl+Shift+L)
    - Number formatting for numeric columns
    - Date formatting for date columns
    - Proper borders
    """
    from openpyxl import Workbook
    from openpyxl.styles import Font, Border, Side, Alignment
    from openpyxl.utils.dataframe import dataframe_to_rows
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    ws = wb.active
    assert ws is not None, "Workbook has no active worksheet"
    ws.title = "Cleaned Data"

    # Define styles
    header_font = Font(bold=True, size=11, name="Calibri")
    data_font = Font(size=11, name="Calibri")
    thin_border = Border(
        left=Side(style="thin", color="D0D0D0"),
        right=Side(style="thin", color="D0D0D0"),
        top=Side(style="thin", color="D0D0D0"),
        bottom=Side(style="thin", color="D0D0D0"),
    )
    header_alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    left_alignment = Alignment(horizontal="left", vertical="center", wrap_text=False)
    right_alignment = Alignment(horizontal="right", vertical="center")
    center_alignment = Alignment(horizontal="center", vertical="center")

    # Determine column types for formatting
    col_types = {}
    for col_idx, col_name in enumerate(df.columns):
        dtype = df.iloc[:, col_idx].dtype
        if pd.api.types.is_numeric_dtype(dtype):
            col_types[col_idx] = "numeric"
        elif pd.api.types.is_datetime64_any_dtype(dtype):
            col_types[col_idx] = "datetime"
        else:
            col_types[col_idx] = "text"

    excel_df = df.astype(object).where(pd.notna(df), None)
    for col_idx in range(len(df.columns)):
        excel_df.iloc[:, col_idx] = excel_df.iloc[:, col_idx].map(
            lambda value: (
                value.isoformat()
                if isinstance(value, pd.Timestamp) and value.tzinfo is not None
                else value
            )
        )

    # Write data
    for r_idx, row in enumerate(
        dataframe_to_rows(excel_df, index=False, header=True), 1
    ):
        for c_idx, value in enumerate(row, 1):
            if (
                isinstance(value, int)
                and not isinstance(value, bool)
                and len(str(abs(value))) > 15
            ):
                value = str(value)
            cell = ws.cell(row=r_idx, column=c_idx, value=value)
            if isinstance(value, str):
                cell.data_type = "s"  # Source text must never become an Excel formula.
            cell.border = thin_border
            cell.font = data_font

            if r_idx == 1:  # Header row
                cell.font = header_font
                cell.alignment = header_alignment
            else:
                # Apply formatting based on column type
                col_type = col_types.get(c_idx - 1, "text")

                if col_type == "numeric":
                    cell.alignment = right_alignment
                    # Format numbers with commas
                    if isinstance(value, (int, float)) and pd.notna(value):
                        if isinstance(value, float) and value != int(value):
                            cell.number_format = "#,##0.00"
                        else:
                            cell.number_format = "#,##0"
                elif col_type == "datetime":
                    cell.alignment = center_alignment
                    cell.number_format = "YYYY-MM-DD"
                else:
                    cell.alignment = left_alignment
                    # Wrap text if content is long
                    if isinstance(value, str) and len(value) > 50:
                        cell.alignment = Alignment(
                            horizontal="left", vertical="center", wrap_text=True
                        )

    # Auto-fit column widths (Alt+H+O+I equivalent)
    for col_idx, column in enumerate(df.columns, 1):
        max_length = len(str(column)) + 2  # Header with padding

        # Sample rows to determine width
        for row_idx in range(min(200, len(excel_df))):
            cell_value = excel_df.iloc[row_idx, col_idx - 1]
            if cell_value is not None and pd.notna(cell_value):
                # For numbers, account for formatting
                if isinstance(cell_value, float):
                    cell_len = len(f"{cell_value:,.2f}")
                elif isinstance(cell_value, int):
                    cell_len = len(f"{cell_value:,}")
                else:
                    cell_len = len(str(cell_value))
                max_length = max(max_length, min(cell_len, 60))

        # Set column width with reasonable bounds
        adjusted_width = max(8, min(max_length + 2, 60))
        ws.column_dimensions[get_column_letter(col_idx)].width = adjusted_width

    # Auto-fit row heights (Alt+H+O+A equivalent)
    ws.row_dimensions[1].height = 22  # Header row

    # Set default row height for data rows
    for row_idx in range(2, min(len(df) + 2, 10000)):
        ws.row_dimensions[row_idx].height = 18

    # Freeze header row (View > Freeze Panes > Freeze Top Row)
    ws.freeze_panes = "A2"

    # Add auto-filter (Ctrl+Shift+L equivalent) only if configured
    if enable_filters and len(df.columns) > 0 and len(df) > 0:
        last_col = get_column_letter(len(df.columns))
        ws.auto_filter.ref = f"A1:{last_col}{len(df) + 1}"

    # Set print area and page setup
    ws.print_title_rows = "1:1"  # Repeat header row when printing
    ws.page_setup.orientation = "landscape" if len(df.columns) > 6 else "portrait"
    ws.page_setup.fitToPage = True
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0

    wb.save(excel_path)


# ============================================================================
# DATA TYPE UTILITIES
# ============================================================================
def infer_column_type(series: pd.Series) -> str:
    """
    Infer the semantic type of a column.

    Args:
        series: Pandas Series to analyze

    Returns:
        Type string: 'numeric', 'categorical', 'datetime', 'text', 'boolean', 'mixed'
    """
    # Drop nulls for analysis
    non_null = series.dropna()

    if len(non_null) == 0:
        return "empty"

    # Check if already typed
    if pd.api.types.is_bool_dtype(series):
        return "boolean"

    if pd.api.types.is_numeric_dtype(series):
        return "numeric"

    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"

    from .parsing import is_identifier, parse_number, looks_like_date

    if is_identifier(series.name, series):
        return "text"
    sample = non_null.head(1000).astype(str).str.strip()
    if sample.map(lambda v: parse_number(v) is not None).all():
        return "numeric"
    if sample.map(looks_like_date).mean() >= 0.7 or any(
        t in str(series.name).lower() for t in ("date", "timestamp", "released")
    ):
        return "datetime"
    boolean_values = {"true", "false", "yes", "no", "t", "f", "y", "n"}
    if set(sample.str.lower()).issubset(boolean_values):
        return "boolean"

    # Check cardinality for categorical vs text
    unique_ratio = len(non_null.unique()) / len(non_null)
    avg_length = non_null.astype(str).str.len().mean()

    if unique_ratio < 0.05 or (unique_ratio < 0.2 and len(non_null.unique()) < 50):
        return "categorical"

    if avg_length > 50:
        return "text"

    return "categorical"


def get_column_profile(series: pd.Series) -> Dict[str, Any]:
    """
    Generate a statistical profile for a column.

    Args:
        series: Pandas Series to profile

    Returns:
        Dictionary with column statistics
    """
    total = len(series)
    missing = series.isna().sum()
    non_null = series.dropna()

    profile = {
        "name": series.name,
        "dtype": str(series.dtype),
        "inferred_type": infer_column_type(series),
        "total_count": total,
        "missing_count": missing,
        "missing_pct": round(missing / total * 100, 2) if total > 0 else 0,
        "unique_count": series.nunique(),
        "unique_pct": round(series.nunique() / total * 100, 2) if total > 0 else 0,
    }

    # Type-specific statistics
    if profile["inferred_type"] == "numeric":
        numeric = pd.Series(pd.to_numeric(non_null, errors="coerce")).dropna()
        if len(numeric) > 0:
            numeric_values = numeric.to_numpy(dtype=float)
            std_value = (
                float(np.std(numeric_values, ddof=1))
                if len(numeric_values) > 1
                else 0.0
            )
            profile.update(
                {
                    "mean": round(float(np.mean(numeric_values)), 4),
                    "std": round(std_value, 4),
                    "min": float(np.min(numeric_values)),
                    "max": float(np.max(numeric_values)),
                    "median": float(np.median(numeric_values)),
                    "q1": float(np.quantile(numeric_values, 0.25)),
                    "q3": float(np.quantile(numeric_values, 0.75)),
                }
            )

    elif profile["inferred_type"] in {"categorical", "text"}:
        if len(non_null) > 0:
            value_counts = non_null.value_counts()
            length_values = non_null.astype(str).str.len().to_numpy(dtype=float)
            profile.update(
                {
                    "top_values": value_counts.head(5).to_dict(),
                    "avg_length": round(float(np.mean(length_values)), 2),
                }
            )

    return profile


# ============================================================================
# MEMORY UTILITIES
# ============================================================================
def optimize_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Optimize DataFrame memory usage by downcasting numeric types.

    Args:
        df: Input DataFrame

    Returns:
        Optimized DataFrame
    """
    logger = get_logger()
    initial_memory = df.memory_usage(deep=True).sum() / (1024 * 1024)

    for col in df.columns:
        col_type = df[col].dtype

        if pd.api.types.is_integer_dtype(col_type):
            df[col] = pd.to_numeric(df[col], downcast="integer")
        elif pd.api.types.is_float_dtype(col_type):
            df[col] = pd.to_numeric(df[col], downcast="float")
        elif col_type == "object":
            # Convert low-cardinality strings to category
            if df[col].nunique() / len(df) < 0.5:
                df[col] = df[col].astype("category")

    final_memory = df.memory_usage(deep=True).sum() / (1024 * 1024)
    reduction = (1 - final_memory / initial_memory) * 100 if initial_memory > 0 else 0

    logger.debug(
        f"Memory optimized: {initial_memory:.2f}MB -> {final_memory:.2f}MB ({reduction:.1f}% reduction)"
    )

    return df


# ============================================================================
# VALIDATION UTILITIES
# ============================================================================
def validate_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Validate a DataFrame and return quality metrics.

    Args:
        df: DataFrame to validate

    Returns:
        Validation results dictionary
    """
    total_cells = df.shape[0] * df.shape[1]
    missing_cells = df.isna().sum().sum()
    duplicate_rows = df.duplicated().sum()

    return {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "total_cells": total_cells,
        "missing_cells": missing_cells,
        "missing_pct": round(missing_cells / total_cells * 100, 2)
        if total_cells > 0
        else 0,
        "duplicate_rows": duplicate_rows,
        "duplicate_pct": round(duplicate_rows / df.shape[0] * 100, 2)
        if df.shape[0] > 0
        else 0,
        "memory_mb": round(df.memory_usage(deep=True).sum() / (1024 * 1024), 2),
        "column_types": df.dtypes.value_counts().to_dict(),
    }


def create_progress_bar(description: str = "Processing") -> Progress:
    """Create a rich progress bar with custom styling."""
    return Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(bar_width=40),
        TaskProgressColumn(),
        console=console,
    )


# ============================================================================
# PATH UTILITIES
# ============================================================================
def ensure_directories():
    """Ensure all required directories exist."""
    directories = [
        DATA_DIR / "raw",
        DATA_DIR / "training",
        DATA_DIR / "synthetic_dirty",
        DATA_DIR / "clean_reference",
        MODELS_DIR / "classical",
        MODELS_DIR / "deep_learning",
        REPORTS_DIR,
        LOGS_DIR,
    ]

    for dir_path in directories:
        dir_path.mkdir(parents=True, exist_ok=True)
