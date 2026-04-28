"""
Utility functions for the Hybrid Intelligent Dataset Cleaner.
Provides logging, file I/O, and common helper functions.
"""

import logging
import chardet
from pathlib import Path
from datetime import datetime
from typing import Optional, Union, Tuple, Dict, Any, Literal

import numpy as np
import pandas as pd
from rich.console import Console
from rich.logging import RichHandler
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

# ============================================================================
# CONSTANTS
# ============================================================================
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
LOGS_DIR = PROJECT_ROOT / "logs"

# Supported file extensions
SUPPORTED_EXTENSIONS = {
    '.csv', '.xlsx', '.xls',           # Standard formats
    '.parquet', '.pq',                  # Parquet
    '.h5', '.hdf5', '.hdf',             # HDF5
    '.feather', '.ftr',                 # Feather
    '.pkl', '.pickle',                  # Pickle
    '.json',                            # JSON
}

# Maximum file size for full loading (500MB)
MAX_FILE_SIZE_MB = 500

# Chunk size for large file processing
CHUNK_SIZE = 50000

# Console for rich output
console = Console()

# ============================================================================
# LOGGING SETUP
# ============================================================================
def setup_logging(
    log_level: int = logging.INFO,
    log_to_file: bool = True,
    log_name: str = "cleaner"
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
    logger.handlers = []  # Clear existing handlers

    # Rich console handler for beautiful output
    console_handler = RichHandler(
        console=console,
        show_time=True,
        show_path=False,
        markup=True
    )
    console_handler.setLevel(log_level)
    console_format = logging.Formatter("%(message)s")
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)

    # File handler for persistent logs
    if log_to_file:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = LOGS_DIR / f"{log_name}_{timestamp}.log"
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(log_level)
        file_format = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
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
    file_path = Path(file_path)

    # Read a sample of the file for detection
    with open(file_path, 'rb') as f:
        raw_data = f.read(100000)  # Read first 100KB

    result = chardet.detect(raw_data)
    encoding = result.get('encoding', 'utf-8')
    confidence = result.get('confidence', 0)

    logger = get_logger()
    logger.debug(f"Detected encoding: {encoding} (confidence: {confidence:.2%})")

    # Fallback to utf-8 if detection failed or low confidence
    if encoding is None or confidence < 0.5:
        encoding = 'utf-8'

    return encoding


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
        'path': str(p.absolute()),
        'name': p.name,
        'extension': p.suffix.lower(),
        'size_bytes': size_bytes,
        'size_mb': round(size_mb, 2),
        'is_large': size_mb > MAX_FILE_SIZE_MB
    }


def load_dataset(
    file_path: Union[str, Path],
    sheet_name: Union[str, int] = 0,
    use_chunks: bool = False,
    max_rows: Optional[int] = None
) -> pd.DataFrame:
    """
    Load a dataset from CSV, Excel, or Parquet file with encoding detection.
    Supports smart sampling for large files.

    Args:
        file_path: Path to the input file
        sheet_name: Sheet name or index for Excel files
        use_chunks: Whether to load in chunks for large files
        max_rows: Maximum rows to load (samples if file is larger)

    Returns:
        Loaded DataFrame
    """
    file_path = Path(file_path)
    logger = get_logger()

    # Validate file
    file_info = get_file_info(file_path)
    extension = file_info['extension']

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type: {extension}. "
            f"Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    msg = f"Loading file: {file_info['name']} ({file_info['size_mb']} MB)"
    if max_rows:
        msg += f" [Max Rows: {max_rows:,}]"
    logger.info(msg)

    try:
        df = None
        if extension == '.csv':
            encoding = detect_encoding(file_path)

            if (use_chunks or file_info['is_large']) and max_rows:
                # Optimized sampling for large CSV
                logger.info(f"Sampling {max_rows:,} rows from large CSV")
                # Read specific number of rows or use chunked sampling
                if file_info['size_mb'] < 2000: # Files < 2GB
                    df = pd.read_csv(file_path, encoding=encoding, nrows=max_rows)
                else:
                    # Very large file: take a chunk from the middle/end too?
                    # For now, just take first N rows as it's fastest
                    df = pd.read_csv(file_path, encoding=encoding, nrows=max_rows)

            elif use_chunks or file_info['is_large']:
                logger.info(f"Using chunked loading (chunk_size={CHUNK_SIZE})")
                chunks = pd.read_csv(
                    file_path,
                    encoding=encoding,
                    chunksize=CHUNK_SIZE,
                    low_memory=True
                )
                logger.warning("Large file loading without max_rows target. Loading all rows, which may require significant memory.")
                chunk_list = list(chunks)
                df = pd.concat(chunk_list) if chunk_list else pd.DataFrame()
            else:
                df = pd.read_csv(file_path, encoding=encoding)
                if max_rows and len(df) > max_rows:
                    df = df.sample(n=max_rows, random_state=42)

        elif extension in {'.xlsx', '.xls'}:
            engine: Literal['openpyxl', 'xlrd'] = 'openpyxl' if extension == '.xlsx' else 'xlrd'
            from typing import cast as _cast
            raw = pd.read_excel(file_path, sheet_name=sheet_name, engine=engine)
            if isinstance(raw, pd.DataFrame):
                df = raw
            else:
                sheets: Dict[Any, pd.DataFrame] = _cast(Dict[Any, pd.DataFrame], _cast(object, raw))
                df = pd.concat(list(sheets.values()), ignore_index=True)
            if max_rows and len(df) > max_rows:
                df = df.sample(n=max_rows, random_state=42)

        elif extension in {'.parquet', '.pq'}:
            logger.info("Loading Parquet file")
            try:
                import pyarrow.parquet as pq  # type: ignore[import-untyped]
                if max_rows:
                    pf = pq.ParquetFile(file_path)
                    df = next(pf.iter_batches(batch_size=max_rows)).to_pandas()
                else:
                    df = pd.read_parquet(file_path)
            except ImportError:
                df = pd.read_parquet(file_path)
                if max_rows and len(df) > max_rows:
                    df = df.sample(n=max_rows, random_state=42)

        elif extension in {'.h5', '.hdf5', '.hdf'}:
            logger.info("Loading HDF5 file")
            df = pd.read_hdf(file_path)
            if max_rows and len(df) > max_rows:
                df = df.sample(n=max_rows, random_state=42)

        elif extension in {'.feather', '.ftr'}:
            logger.info("Loading Feather file")
            df = pd.read_feather(file_path)
            if max_rows and len(df) > max_rows:
                df = df.sample(n=max_rows, random_state=42)

        elif extension in {'.pkl', '.pickle'}:
            logger.info("Loading Pickle file")
            df = pd.read_pickle(file_path)
            if not isinstance(df, pd.DataFrame):
                df = pd.DataFrame(df)
            if max_rows and len(df) > max_rows:
                df = df.sample(n=max_rows, random_state=42)

        elif extension == '.json':
            logger.info("Loading JSON file")
            # For JSON, chunked reading is harder, just load and sample
            df = pd.read_json(file_path)
            if max_rows and len(df) > max_rows:
                df = df.sample(n=max_rows, random_state=42)

        if df is None:
            raise ValueError(f"Failed to load data from {file_path}")

        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"Expected DataFrame, got {type(df).__name__}")

        logger.info(f"Loaded successfully: {df.shape[0]:,} rows × {df.shape[1]} columns")
        return df

    except (OSError, ValueError, TypeError) as e:
        logger.error(f"Failed to load file: {e}")
        raise


def save_dataset(
    df: pd.DataFrame,
    output_path: Union[str, Path],
    include_excel: bool = True
) -> Tuple[Path, Optional[Path]]:
    """
    Save dataset to CSV and optionally Excel with professional formatting.

    Args:
        df: DataFrame to save
        output_path: Base output path (without extension)
        include_excel: Whether to also save as Excel

    Returns:
        Tuple of (CSV path, Excel path or None)
    """
    out = Path(output_path)
    logger = get_logger()

    # Ensure output directory exists
    out.parent.mkdir(parents=True, exist_ok=True)

    # Save CSV
    csv_path = out.with_suffix('.csv')
    df.to_csv(csv_path, index=False, encoding='utf-8')
    logger.info(f"Saved CSV: {csv_path}")

    # Save Excel with professional formatting
    excel_path = None
    if include_excel:
        excel_path = out.with_suffix('.xlsx')
        _save_formatted_excel(df, excel_path)
        logger.info(f"Saved Excel: {excel_path}")

    return csv_path, excel_path


def _save_formatted_excel(df: pd.DataFrame, excel_path: Path):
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
    header_font = Font(bold=True, size=11, name='Calibri')
    data_font = Font(size=11, name='Calibri')
    thin_border = Border(
        left=Side(style='thin', color='D0D0D0'),
        right=Side(style='thin', color='D0D0D0'),
        top=Side(style='thin', color='D0D0D0'),
        bottom=Side(style='thin', color='D0D0D0')
    )
    header_alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
    left_alignment = Alignment(horizontal='left', vertical='center', wrap_text=False)
    right_alignment = Alignment(horizontal='right', vertical='center')
    center_alignment = Alignment(horizontal='center', vertical='center')

    # Determine column types for formatting
    col_types = {}
    for col_idx, col_name in enumerate(df.columns):
        dtype = df[col_name].dtype
        if pd.api.types.is_numeric_dtype(dtype):
            col_types[col_idx] = 'numeric'
        elif pd.api.types.is_datetime64_any_dtype(dtype):
            col_types[col_idx] = 'datetime'
        else:
            col_types[col_idx] = 'text'

    # Write data
    for r_idx, row in enumerate(dataframe_to_rows(df, index=False, header=True), 1):
        for c_idx, value in enumerate(row, 1):
            cell = ws.cell(row=r_idx, column=c_idx, value=value)
            cell.border = thin_border
            cell.font = data_font

            if r_idx == 1:  # Header row
                cell.font = header_font
                cell.alignment = header_alignment
            else:
                # Apply formatting based on column type
                col_type = col_types.get(c_idx - 1, 'text')

                if col_type == 'numeric':
                    cell.alignment = right_alignment
                    # Format numbers with commas
                    if isinstance(value, (int, float)) and pd.notna(value):
                        if isinstance(value, float) and value != int(value):
                            cell.number_format = '#,##0.00'
                        else:
                            cell.number_format = '#,##0'
                elif col_type == 'datetime':
                    cell.alignment = center_alignment
                    cell.number_format = 'YYYY-MM-DD'
                else:
                    cell.alignment = left_alignment
                    # Wrap text if content is long
                    if isinstance(value, str) and len(value) > 50:
                        cell.alignment = Alignment(horizontal='left', vertical='center', wrap_text=True)

    # Auto-fit column widths (Alt+H+O+I equivalent)
    for col_idx, column in enumerate(df.columns, 1):
        max_length = len(str(column)) + 2  # Header with padding

        # Sample rows to determine width
        for row_idx in range(min(200, len(df))):
            cell_value = df.iloc[row_idx, col_idx - 1]
            if pd.notna(cell_value):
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
    ws.freeze_panes = 'A2'

    # Add auto-filter (Ctrl+Shift+L equivalent)
    if len(df.columns) > 0 and len(df) > 0:
        last_col = get_column_letter(len(df.columns))
        ws.auto_filter.ref = f"A1:{last_col}{len(df) + 1}"

    # Set print area and page setup
    ws.print_title_rows = '1:1'  # Repeat header row when printing
    ws.page_setup.orientation = 'landscape' if len(df.columns) > 6 else 'portrait'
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
        return 'empty'

    # Check if already typed
    if pd.api.types.is_bool_dtype(series):
        return 'boolean'

    if pd.api.types.is_numeric_dtype(series):
        return 'numeric'

    if pd.api.types.is_datetime64_any_dtype(series):
        return 'datetime'

    # For object types, try to infer
    sample = non_null.head(1000).astype(str)

    # Try parsing as datetime
    try:
        pd.to_datetime(sample)
        return 'datetime'
    except (ValueError, TypeError):
        pass

    # Try parsing as numeric
    try:
        pd.to_numeric(sample.str.replace(',', '').str.strip())
        return 'numeric'
    except (ValueError, TypeError):
        pass

    # Check for boolean-like values
    unique_lower = set(non_null.astype(str).str.lower().str.strip())
    boolean_values = {'true', 'false', 'yes', 'no', '1', '0', 't', 'f', 'y', 'n'}
    if unique_lower.issubset(boolean_values) and len(unique_lower) <= 2:
        return 'boolean'

    # Check cardinality for categorical vs text
    unique_ratio = len(non_null.unique()) / len(non_null)
    avg_length = non_null.astype(str).str.len().mean()

    if unique_ratio < 0.05 or (unique_ratio < 0.2 and len(non_null.unique()) < 50):
        return 'categorical'

    if avg_length > 50:
        return 'text'

    return 'categorical'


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
        'name': series.name,
        'dtype': str(series.dtype),
        'inferred_type': infer_column_type(series),
        'total_count': total,
        'missing_count': missing,
        'missing_pct': round(missing / total * 100, 2) if total > 0 else 0,
        'unique_count': series.nunique(),
        'unique_pct': round(series.nunique() / total * 100, 2) if total > 0 else 0
    }

    # Type-specific statistics
    if profile['inferred_type'] == 'numeric':
        numeric = pd.Series(pd.to_numeric(non_null, errors='coerce')).dropna()
        if len(numeric) > 0:
            numeric_values = numeric.to_numpy(dtype=float)
            std_value = float(np.std(numeric_values, ddof=1)) if len(numeric_values) > 1 else 0.0
            profile.update({
                'mean': round(float(np.mean(numeric_values)), 4),
                'std': round(std_value, 4),
                'min': float(np.min(numeric_values)),
                'max': float(np.max(numeric_values)),
                'median': float(np.median(numeric_values)),
                'q1': float(np.quantile(numeric_values, 0.25)),
                'q3': float(np.quantile(numeric_values, 0.75))
            })

    elif profile['inferred_type'] in {'categorical', 'text'}:
        if len(non_null) > 0:
            value_counts = non_null.value_counts()
            length_values = non_null.astype(str).str.len().to_numpy(dtype=float)
            profile.update({
                'top_values': value_counts.head(5).to_dict(),
                'avg_length': round(float(np.mean(length_values)), 2)
            })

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
            df[col] = pd.to_numeric(df[col], downcast='integer')
        elif pd.api.types.is_float_dtype(col_type):
            df[col] = pd.to_numeric(df[col], downcast='float')
        elif col_type == 'object':
            # Convert low-cardinality strings to category
            if df[col].nunique() / len(df) < 0.5:
                df[col] = df[col].astype('category')

    final_memory = df.memory_usage(deep=True).sum() / (1024 * 1024)
    reduction = (1 - final_memory / initial_memory) * 100 if initial_memory > 0 else 0

    logger.debug(f"Memory optimized: {initial_memory:.2f}MB → {final_memory:.2f}MB ({reduction:.1f}% reduction)")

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
        'rows': df.shape[0],
        'columns': df.shape[1],
        'total_cells': total_cells,
        'missing_cells': missing_cells,
        'missing_pct': round(missing_cells / total_cells * 100, 2) if total_cells > 0 else 0,
        'duplicate_rows': duplicate_rows,
        'duplicate_pct': round(duplicate_rows / df.shape[0] * 100, 2) if df.shape[0] > 0 else 0,
        'memory_mb': round(df.memory_usage(deep=True).sum() / (1024 * 1024), 2),
        'column_types': df.dtypes.value_counts().to_dict()
    }


def create_progress_bar(description: str = "Processing") -> Progress:
    """Create a rich progress bar with custom styling."""
    return Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(bar_width=40),
        TaskProgressColumn(),
        console=console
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
        LOGS_DIR
    ]

    for dir_path in directories:
        dir_path.mkdir(parents=True, exist_ok=True)


# Initialize directories on import
ensure_directories()
