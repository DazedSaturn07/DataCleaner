"""
Model Trainer for the Hybrid Intelligent Dataset Cleaner.
Handles training of ML and DL models on clean reference data.

SaaS-Grade Training Pipeline:
- Recursively discovers all datasets in training/ subfolders
- Stratified sampling for diverse data representation
- Enhanced synthetic corruption with 10+ real-world patterns
- High-capacity DL training for production accuracy
"""

import re
import string
import random
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Set

import numpy as np
import pandas as pd
from rich.progress import (
    Progress,
    SpinnerColumn,
    TextColumn,
    BarColumn,
    TaskProgressColumn,
)

from .utils import get_logger, load_dataset, console, DATA_DIR, MODELS_DIR
from .profiler import DataProfiler
from .classical_ml import ClassicalMLCleaner
from .deep_learning import DeepAnomalyDetector, PatternLearner


# ============================================================================
# SYNTHETIC DATA GENERATOR
# ============================================================================
class SyntheticDirtyGenerator:
    """
    Generates synthetic dirty data from clean datasets for training.
    Enhanced with 10 real-world corruption patterns for SaaS-grade accuracy.
    """

    def __init__(self, seed: int = 42):
        """
        Initialize the generator.

        Args:
            seed: Random seed for reproducibility
        """
        self.logger = get_logger()
        self.seed = seed
        random.seed(seed)
        np.random.seed(seed)

    def _get_text_columns(self, df: pd.DataFrame) -> List[str]:
        """Return columns that can safely accept string/text corruption."""
        text_cols: List[str] = []
        for col in df.columns:
            dtype = df[col].dtype
            if (
                pd.api.types.is_object_dtype(dtype)
                or pd.api.types.is_string_dtype(dtype)
                or isinstance(dtype, pd.CategoricalDtype)
            ):
                text_cols.append(col)
        return text_cols

    def _safe_assign(self, df: pd.DataFrame, row: int, col: str, value: Any) -> bool:
        """Assign a value while gracefully handling strict dtype columns."""
        try:
            df.at[row, col] = value
            return True
        except (TypeError, ValueError):
            try:
                # Last-resort fallback that remains broadly compatible.
                fallback = (
                    pd.NaT if pd.api.types.is_datetime64_any_dtype(df[col]) else np.nan
                )
                df.at[row, col] = fallback
                return True
            except (TypeError, ValueError):
                return False

    def generate_dirty_version(
        self,
        df: pd.DataFrame,
        missing_rate: float = 0.15,
        duplicate_rate: float = 0.05,
        format_corruption_rate: float = 0.1,
        outlier_rate: float = 0.03,
        typo_rate: float = 0.05,
        encoding_corruption_rate: float = 0.03,
        inconsistent_casing_rate: float = 0.08,
        delimiter_injection_rate: float = 0.02,
        whitespace_variant_rate: float = 0.06,
        near_duplicate_rate: float = 0.03,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Generate a dirty version of a clean dataset with comprehensive
        real-world corruption patterns for SaaS-grade model training.

        Args:
            df: Clean DataFrame
            missing_rate: Rate of missing value injection (NaN, empty, whitespace-only)
            duplicate_rate: Rate of exact duplicate injection
            format_corruption_rate: Rate of whitespace/case corruption
            outlier_rate: Rate of statistical outlier injection
            typo_rate: Rate of character-level typo injection
            encoding_corruption_rate: Rate of encoding artifact injection
            inconsistent_casing_rate: Rate of inconsistent casing injection
            delimiter_injection_rate: Rate of stray delimiter injection
            whitespace_variant_rate: Rate of mixed whitespace variant injection
            near_duplicate_rate: Rate of near-duplicate (off-by-one) injection

        Returns:
            Tuple of (dirty DataFrame, corruption log)
        """
        self.logger.info(
            "[bold cyan]Synthetic Generator:[/] Creating dirty data (enhanced SaaS mode)"
        )

        dirty = df.copy()

        # Category and string dtypes reject unseen values/assignment; cast once so text corruption is safe.
        for col in dirty.columns:
            if str(dirty[col].dtype) in [
                "category",
                "string",
                "string[pyarrow]",
                "string[python]",
            ]:
                dirty[col] = dirty[col].astype("object")

        corruption_log = {
            "missing_injected": 0,
            "duplicates_injected": 0,
            "formats_corrupted": 0,
            "outliers_injected": 0,
            "typos_injected": 0,
            "encoding_corrupted": 0,
            "inconsistent_casing": 0,
            "delimiters_injected": 0,
            "whitespace_variants": 0,
            "near_duplicates_injected": 0,
        }

        # Core corruptions
        dirty, count = self._inject_missing(dirty, missing_rate)
        corruption_log["missing_injected"] = count

        dirty, count = self._inject_duplicates(dirty, duplicate_rate)
        corruption_log["duplicates_injected"] = count

        dirty, count = self._corrupt_formats(dirty, format_corruption_rate)
        corruption_log["formats_corrupted"] = count

        dirty, count = self._inject_outliers(dirty, outlier_rate)
        corruption_log["outliers_injected"] = count

        # Advanced real-world corruptions
        dirty, count = self._inject_typos(dirty, typo_rate)
        corruption_log["typos_injected"] = count

        dirty, count = self._inject_encoding_artifacts(dirty, encoding_corruption_rate)
        corruption_log["encoding_corrupted"] = count

        dirty, count = self._inject_inconsistent_casing(dirty, inconsistent_casing_rate)
        corruption_log["inconsistent_casing"] = count

        dirty, count = self._inject_delimiter_noise(dirty, delimiter_injection_rate)
        corruption_log["delimiters_injected"] = count

        dirty, count = self._inject_whitespace_variants(dirty, whitespace_variant_rate)
        corruption_log["whitespace_variants"] = count

        dirty, count = self._inject_near_duplicates(dirty, near_duplicate_rate)
        corruption_log["near_duplicates_injected"] = count

        dirty, count = self._inject_currency_and_percentages(dirty, 0.05)
        corruption_log["currency_percentages_injected"] = count

        dirty, count = self._inject_mixed_dates(dirty, 0.05)
        corruption_log["mixed_dates_injected"] = count

        dirty, count = self._inject_merged_blanks(dirty, 0.02)
        corruption_log["merged_blanks_injected"] = count

        dirty, count = self._inject_contact_mistakes(dirty, 0.05)
        corruption_log["contact_mistakes_injected"] = count

        total = sum(corruption_log.values())
        self.logger.info(f"  Total corruptions applied: {total:,}")
        self.logger.debug(f"  Breakdown: {corruption_log}")

        return dirty, corruption_log

    # ========================================================================
    # CORE CORRUPTION METHODS
    # ========================================================================

    def _inject_missing(
        self, df: pd.DataFrame, rate: float
    ) -> Tuple[pd.DataFrame, int]:
        """Inject missing values with variety: NaN, empty string, whitespace-only, sentinels."""
        if df.empty:
            return df, 0

        total_cells = df.shape[0] * df.shape[1]
        n_missing = int(total_cells * rate)
        if n_missing == 0:
            return df, 0

        string_missing_variants = [
            np.nan,
            "",
            " ",
            "  ",
            "N/A",
            "n/a",
            "null",
            "NULL",
            "None",
            "-",
        ]
        count = 0

        n_missing_per_col = max(1, int(df.shape[0] * rate))

        for col in df.columns:
            series = df[col]
            n_target = min(n_missing_per_col, len(df))
            indices = np.random.choice(df.index, size=n_target, replace=False)

            if pd.api.types.is_datetime64_any_dtype(series):
                df.loc[indices, col] = pd.NaT
            elif pd.api.types.is_bool_dtype(series):
                df[col] = df[col].astype("boolean")
                df.loc[indices, col] = pd.NA
            elif pd.api.types.is_numeric_dtype(series):
                df.loc[indices, col] = np.nan
            else:
                choices = np.random.choice(string_missing_variants, size=n_target)
                df.loc[indices, col] = choices
            count += n_target

        return df, count

    def _inject_duplicates(
        self, df: pd.DataFrame, rate: float
    ) -> Tuple[pd.DataFrame, int]:
        """Inject exact duplicate rows."""
        n_duplicates = int(len(df) * rate)

        if n_duplicates > 0 and len(df) > 0:
            sample_indices = np.random.choice(df.index, size=n_duplicates, replace=True)
            duplicates = df.loc[sample_indices].copy()
            df = pd.concat([df, duplicates], ignore_index=True)

        return df, n_duplicates

    def _corrupt_formats(
        self, df: pd.DataFrame, rate: float
    ) -> Tuple[pd.DataFrame, int]:
        """Corrupt data formats (add whitespace, change case, tabs, newlines)."""
        count = 0
        object_cols = self._get_text_columns(df)

        for col in object_cols:
            n_corrupt = int(len(df) * rate)
            if n_corrupt == 0:
                continue

            valid_mask = df[col].notna() & (df[col] != "")
            valid_indices = df[valid_mask].index
            if len(valid_indices) == 0:
                continue

            indices = np.random.choice(
                valid_indices, size=min(n_corrupt, len(valid_indices)), replace=False
            )
            subset = df.loc[indices, col].astype(str)

            def corrupt(val):
                op = random.choice(
                    [
                        lambda x: f"  {x}",
                        lambda x: f"{x}  ",
                        lambda x: f" {x} ",
                        lambda x: x.upper(),
                        lambda x: x.lower(),
                        lambda x: x.title(),
                        lambda x: f"\t{x}",
                        lambda x: f"{x}\n",
                    ]
                )
                return op(str(val))

            df.loc[indices, col] = subset.apply(corrupt)
            count += len(indices)

        return df, count

    def _inject_outliers(
        self, df: pd.DataFrame, rate: float
    ) -> Tuple[pd.DataFrame, int]:
        """Inject outlier values in numeric columns with varied magnitudes."""
        count = 0
        numeric_cols = [
            col
            for col in df.select_dtypes(include=[np.number]).columns
            if not pd.api.types.is_bool_dtype(df[col])
        ]

        for col in numeric_cols:
            series = df[col]
            if isinstance(series, pd.DataFrame):
                series = next(iter(series.items()))[1]

            non_null = pd.Series(pd.to_numeric(series, errors="coerce")).dropna()
            if len(non_null) == 0:
                continue

            n_outliers = int(len(df) * rate)
            if n_outliers == 0:
                continue

            indices = np.random.choice(
                non_null.index, size=min(n_outliers, len(non_null)), replace=False
            )
            numeric_values = non_null.to_numpy(dtype=float)
            mean = float(np.mean(numeric_values))
            std = (
                float(np.std(numeric_values, ddof=1))
                if len(numeric_values) > 1
                else 0.0
            )
            if std == 0:
                std = abs(mean) * 0.1 if mean != 0 else 1.0

            multipliers = np.random.uniform(3, 10, size=len(indices))
            signs = np.random.choice([-1, 1], size=len(indices))
            outliers = mean + (signs * multipliers * std)

            df.loc[indices, col] = outliers
            count += len(indices)

        return df, count

    # ========================================================================
    # ADVANCED CORRUPTION METHODS (SaaS-grade patterns)
    # ========================================================================

    def _inject_typos(self, df: pd.DataFrame, rate: float) -> Tuple[pd.DataFrame, int]:
        """Inject character-level typos: swaps, insertions, deletions, replacements."""
        count = 0
        object_cols = self._get_text_columns(df)

        for col in object_cols:
            n_corrupt = int(len(df) * rate)
            if n_corrupt == 0:
                continue

            valid_mask = df[col].notna() & (df[col].astype(str).str.len() >= 2)
            valid_indices = df[valid_mask].index
            if len(valid_indices) == 0:
                continue

            indices = np.random.choice(
                valid_indices, size=min(n_corrupt, len(valid_indices)), replace=False
            )
            subset = df.loc[indices, col].astype(str)

            def make_typo(val):
                val = str(val)
                if len(val) < 2:
                    return val
                typo_type = random.choice(["swap", "insert", "delete", "replace"])
                pos = random.randint(0, len(val) - 1)

                if typo_type == "swap" and pos < len(val) - 1:
                    chars = list(val)
                    chars[pos], chars[pos + 1] = chars[pos + 1], chars[pos]
                    return "".join(chars)
                elif typo_type == "insert":
                    return val[:pos] + random.choice(string.ascii_lowercase) + val[pos:]
                elif typo_type == "delete":
                    return val[:pos] + val[pos + 1 :]
                elif typo_type == "replace":
                    return (
                        val[:pos]
                        + random.choice(string.ascii_lowercase)
                        + val[pos + 1 :]
                    )
                return val

            df.loc[indices, col] = subset.apply(make_typo)
            count += len(indices)

        return df, count

    def _inject_encoding_artifacts(
        self, df: pd.DataFrame, rate: float
    ) -> Tuple[pd.DataFrame, int]:
        """Inject encoding artifacts (mojibake, replacement chars, BOM)."""
        count = 0
        artifacts = [
            "\u00c3\u00a9",
            "\u00c3\u00a4",
            "\u00c3\u00b6",
            "\u00c3\u00bc",
            "\u00e2\u0080\u0099",
            "\u00e2\u0080\u0094",
            "\u00e2\u0080\u009c",
            "\u00c2\u00a3",
            "\u00c2\u00a9",
            "\ufeff",
            "\ufffd",
        ]
        object_cols = self._get_text_columns(df)

        for col in object_cols:
            n_corrupt = int(len(df) * rate)
            if n_corrupt == 0:
                continue

            valid_mask = df[col].notna() & (df[col] != "")
            valid_indices = df[valid_mask].index
            if len(valid_indices) == 0:
                continue

            indices = np.random.choice(
                valid_indices, size=min(n_corrupt, len(valid_indices)), replace=False
            )
            subset = df.loc[indices, col].astype(str)

            def inject_artifact(val):
                val = str(val)
                if not val:
                    return val
                art = random.choice(artifacts)
                pos = random.randint(0, len(val))
                return val[:pos] + art + val[pos:]

            df.loc[indices, col] = subset.apply(inject_artifact)
            count += len(indices)

        return df, count

    def _inject_inconsistent_casing(
        self, df: pd.DataFrame, rate: float
    ) -> Tuple[pd.DataFrame, int]:
        """Inject inconsistent casing within categorical columns."""
        count = 0
        object_cols = self._get_text_columns(df)

        for col in object_cols:
            n_corrupt = int(len(df) * rate)
            if n_corrupt == 0:
                continue

            valid_mask = df[col].notna() & (df[col] != "")
            valid_indices = df[valid_mask].index
            if len(valid_indices) == 0:
                continue

            indices = np.random.choice(
                valid_indices, size=min(n_corrupt, len(valid_indices)), replace=False
            )
            subset = df.loc[indices, col].astype(str)

            def corrupt_case(val):
                val = str(val)
                casings = [
                    lambda x: x.upper(),
                    lambda x: x.lower(),
                    lambda x: x.title(),
                    lambda x: x.swapcase(),
                    lambda x: x[:1].lower() + x[1:] if len(x) > 1 else x,
                ]
                return random.choice(casings)(val)

            df.loc[indices, col] = subset.apply(corrupt_case)
            count += len(indices)

        return df, count

    def _inject_delimiter_noise(
        self, df: pd.DataFrame, rate: float
    ) -> Tuple[pd.DataFrame, int]:
        """Inject stray delimiters and separators."""
        count = 0
        delimiters = [",", ";", "|", "\t", '"', "'"]
        object_cols = self._get_text_columns(df)

        for col in object_cols:
            n_corrupt = int(len(df) * rate)
            if n_corrupt == 0:
                continue

            valid_mask = df[col].notna() & (df[col] != "")
            valid_indices = df[valid_mask].index
            if len(valid_indices) == 0:
                continue

            indices = np.random.choice(
                valid_indices, size=min(n_corrupt, len(valid_indices)), replace=False
            )
            subset = df.loc[indices, col].astype(str)

            def inject_delim(val):
                val = str(val)
                pos = random.randint(0, len(val))
                return val[:pos] + random.choice(delimiters) + val[pos:]

            df.loc[indices, col] = subset.apply(inject_delim)
            count += len(indices)

        return df, count

    def _inject_whitespace_variants(
        self, df: pd.DataFrame, rate: float
    ) -> Tuple[pd.DataFrame, int]:
        """Inject various whitespace variants (tabs, non-breaking spaces, zero-width chars)."""
        count = 0
        ws_variants = ["\t", "\xa0", "\u200b", "  ", "   ", "\r\n", "\r"]
        object_cols = self._get_text_columns(df)

        for col in object_cols:
            n_corrupt = int(len(df) * rate)
            if n_corrupt == 0:
                continue

            valid_mask = df[col].notna() & (df[col] != "")
            valid_indices = df[valid_mask].index
            if len(valid_indices) == 0:
                continue

            indices = np.random.choice(
                valid_indices, size=min(n_corrupt, len(valid_indices)), replace=False
            )
            subset = df.loc[indices, col].astype(str)

            def inject_ws(val):
                val = str(val)
                ws = random.choice(ws_variants)
                pos = random.choice(["prefix", "suffix", "middle"])
                if pos == "prefix":
                    return ws + val
                elif pos == "suffix":
                    return val + ws
                elif pos == "middle" and len(val) > 1:
                    idx = random.randint(1, len(val) - 1)
                    return val[:idx] + ws + val[idx:]
                return ws + val

            df.loc[indices, col] = subset.apply(inject_ws)
            count += len(indices)

        return df, count

    def _inject_near_duplicates(
        self, df: pd.DataFrame, rate: float
    ) -> Tuple[pd.DataFrame, int]:
        """Inject near-duplicates: rows with 1-2 field differences."""
        n_near_dups = int(len(df) * rate)
        count = n_near_dups

        if n_near_dups > 0 and len(df) > 0:
            sample_indices = np.random.choice(df.index, size=n_near_dups, replace=True)
            near_dups = df.loc[sample_indices].copy().reset_index(drop=True)

            for i in range(len(near_dups)):
                n_changes = random.randint(1, 2)
                change_cols = random.sample(
                    list(near_dups.columns), min(n_changes, len(near_dups.columns))
                )

                for col in change_cols:
                    val = near_dups.at[i, col]
                    if pd.notna(val):
                        if isinstance(val, (int, float, np.integer, np.floating)):
                            near_dups.at[i, col] = val * random.uniform(0.99, 1.01)
                        elif isinstance(val, str) and len(val) > 0:
                            near_dups.at[i, col] = val.strip() + " "

            df = pd.concat([df, near_dups], ignore_index=True)

        return df, count

    def _inject_currency_and_percentages(
        self, df: pd.DataFrame, rate: float
    ) -> Tuple[pd.DataFrame, int]:
        count = 0
        numeric_cols = [
            col
            for col in df.select_dtypes(include=[np.number]).columns
            if not pd.api.types.is_bool_dtype(df[col])
        ]
        for col in numeric_cols:
            n_corrupt = int(len(df) * rate)
            if n_corrupt == 0:
                continue

            # Cast column to object to allow string injection
            df[col] = df[col].astype("object")
            valid_mask = df[col].notna()
            valid_indices = df[valid_mask].index
            if len(valid_indices) == 0:
                continue

            indices = np.random.choice(
                valid_indices, size=min(n_corrupt, len(valid_indices)), replace=False
            )
            subset = df.loc[indices, col]

            def inject_fmt(val):
                val_str = str(val)
                fmt_type = random.choice(["currency", "percent", "comma_decimal"])
                if fmt_type == "currency":
                    return f"${val_str}" if random.random() > 0.5 else f"€ {val_str}"
                elif fmt_type == "percent":
                    return f"{val_str}%"
                else:
                    return val_str.replace(".", ",")

            df.loc[indices, col] = subset.apply(inject_fmt)
            count += len(indices)
        return df, count

    def _inject_mixed_dates(
        self, df: pd.DataFrame, rate: float
    ) -> Tuple[pd.DataFrame, int]:
        count = 0
        date_cols = [
            col
            for col in df.columns
            if "date" in col.lower() or pd.api.types.is_datetime64_any_dtype(df[col])
        ]
        for col in date_cols:
            n_corrupt = int(len(df) * rate)
            if n_corrupt == 0:
                continue

            df[col] = df[col].astype("object")
            valid_mask = df[col].notna()
            valid_indices = df[valid_mask].index
            if len(valid_indices) == 0:
                continue

            indices = np.random.choice(
                valid_indices, size=min(n_corrupt, len(valid_indices)), replace=False
            )
            subset = df.loc[indices, col]

            formats = ["%m/%d/%Y", "%d-%m-%Y", "%Y.%m.%d", "%B %d, %Y"]

            def inject_date(val):
                try:
                    dt = pd.to_datetime(val)
                    return dt.strftime(random.choice(formats))
                except (ValueError, TypeError, OverflowError):
                    return str(val)

            df.loc[indices, col] = subset.apply(inject_date)
            count += len(indices)
        return df, count

    def _inject_merged_blanks(
        self, df: pd.DataFrame, rate: float
    ) -> Tuple[pd.DataFrame, int]:
        count = 0
        object_cols = self._get_text_columns(df)
        for col in object_cols:
            n_blocks = max(1, int(len(df) * rate / 3))
            for _ in range(n_blocks):
                if len(df) < 3:
                    continue
                start_idx = random.randint(0, len(df) - 3)
                block_size = random.randint(2, 5)
                end_idx = min(start_idx + block_size, len(df))

                # Make subsequent rows None to simulate merged cell
                indices = df.index[start_idx + 1 : end_idx]
                df.loc[indices, col] = None
                count += len(indices)
        return df, count

    def _inject_contact_mistakes(
        self, df: pd.DataFrame, rate: float
    ) -> Tuple[pd.DataFrame, int]:
        count = 0
        for col in df.columns:
            is_email = "email" in col.lower()
            is_phone = "phone" in col.lower() or "mobile" in col.lower()

            if not (is_email or is_phone):
                continue

            n_corrupt = int(len(df) * rate)
            if n_corrupt == 0:
                continue

            df[col] = df[col].astype("object")
            valid_mask = df[col].notna()
            valid_indices = df[valid_mask].index
            if len(valid_indices) == 0:
                continue

            indices = np.random.choice(
                valid_indices, size=min(n_corrupt, len(valid_indices)), replace=False
            )
            subset = df.loc[indices, col].astype(str)

            def inject_mistake(val):
                if is_email:
                    return (
                        val.replace("@", " at ").replace(".", " dot ")
                        if random.random() > 0.5
                        else val + " "
                    )
                else:
                    return (
                        val + " (home)"
                        if random.random() > 0.5
                        else val.replace("-", "")
                    )

            df.loc[indices, col] = subset.apply(inject_mistake)
            count += len(indices)
        return df, count


# ============================================================================
# MODEL TRAINER
# ============================================================================
class ModelTrainer:
    """
    Orchestrates training of all models (Classical ML + Deep Learning).
    SaaS-grade: recursively scans subfolders, high-capacity training.
    """

    def __init__(
        self,
        training_data_dir: Optional[Path] = None,
        models_dir: Optional[Path] = None,
    ):
        """
        Initialize the trainer.

        Args:
            training_data_dir: Directory containing clean training data
            models_dir: Directory for saving trained models
        """
        self.logger = get_logger()
        self.training_data_dir = (
            Path(training_data_dir) if training_data_dir else DATA_DIR / "training"
        )
        self.models_dir = Path(models_dir) if models_dir else MODELS_DIR

        self.training_data_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)

        # Components
        self.profiler = DataProfiler()
        self.dirty_generator = SyntheticDirtyGenerator()
        self.ml_cleaner = ClassicalMLCleaner(model_dir=self.models_dir / "classical")
        self.dl_detector = DeepAnomalyDetector(
            model_dir=self.models_dir / "deep_learning"
        )
        self.pattern_learner = PatternLearner()

    def train_all(
        self,
        generate_synthetic: bool = True,
        max_rows_per_file: int = 500000,
        max_rows_per_schema: int = 100000,
        max_files: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Train all models on available training data.

        SaaS-grade training:
        - Recursively discovers all files (including subfolders)
        - Samples up to 500K rows per file for memory efficiency
        - Trains with high-capacity DL architecture
        - Generates comprehensive synthetic corruptions

        Args:
            generate_synthetic: Whether to generate synthetic dirty data
            max_rows_per_file: Maximum rows to sample from each file
            max_rows_per_schema: Maximum total rows to keep per schema for training
            max_files: Optional cap on number of files to process

        Returns:
            Training results dictionary
        """
        self.logger.info("=" * 60)
        self.logger.info("[bold magenta]OPTIONAL MODEL TRAINING[/]")
        self.logger.info("=" * 60)

        results = {
            "datasets_processed": 0,
            "datasets_skipped": 0,
            "total_rows_trained": 0,
            "total_files_found": 0,
            "schema_diversity": 0,
            "rows_per_schema_cap": max_rows_per_schema,
            "classical_ml_trained": False,
            "deep_learning_trained": False,
            "patterns_learned": False,
            "errors": [],
        }

        # Find training datasets (recursive!)
        training_files = self._find_training_files()

        if not training_files:
            self.logger.error(
                "No clean reference files found; provide representative data before training"
            )
            results["errors"].append("No clean reference training data available")
            return results

        if max_files is not None and max_files > 0:
            training_files = training_files[:max_files]
            self.logger.info(f"Limiting training to first {len(training_files)} files")

        results["total_files_found"] = len(training_files)

        # Calculate total size for logging
        total_size_gb = sum(f.stat().st_size for f in training_files) / (1024**3)

        self.logger.info(
            f"Found [bold]{len(training_files)}[/] training files ({total_size_gb:.2f} GB total)"
        )
        self.logger.info(
            f"[dim]Max rows per file: {'All' if max_rows_per_file is None else f'{max_rows_per_file:,}'} (memory-efficient sampling)[/]"
        )
        self.logger.info(
            f"[dim]Max rows per schema: {'All' if max_rows_per_schema is None else f'{max_rows_per_schema:,}'}[/]"
        )
        self.logger.info("[dim]Scanning all subfolders recursively[/]")

        # Group training data by schema while capping rows per schema.
        schema_groups: Dict[str, List[pd.DataFrame]] = {}
        schema_rows: Dict[str, int] = {}
        seen_schemas: Set[str] = set()

        with Progress(
            SpinnerColumn(),
            TextColumn("[bold blue]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=console,
        ) as progress:
            task = progress.add_task(
                f"Processing {len(training_files)} training files...",
                total=len(training_files),
            )
            file_task = progress.add_task("Loading file...", total=100, visible=False)

            for file_path in training_files:
                try:
                    # Show relative path for subfolder files
                    try:
                        rel_path = file_path.relative_to(self.training_data_dir)
                    except ValueError:
                        rel_path = file_path.name
                    self.logger.info(f"\n  Loading: {rel_path}")

                    # Headers alone cannot identify the post-cleaning model schema.
                    load_limit = max_rows_per_file

                    clean_df = load_dataset(
                        file_path,
                        max_rows=load_limit,
                        progress=progress,
                        progress_task_id=file_task,
                        progress_description=f"Loading {rel_path}",
                    )

                    if clean_df.empty or len(clean_df) < 2:  # Lowered minimum row count
                        self.logger.warning(
                            f"  Skipping {rel_path}: too few rows ({len(clean_df)})"
                        )
                        results["datasets_skipped"] += 1
                        progress.advance(task)
                        continue

                    from .rule_engine import RuleEngine
                    from .parsing import schema_fingerprint

                    clean_df = RuleEngine().clean(clean_df).cleaned_df
                    schema_hash = schema_fingerprint(clean_df)
                    current_rows = schema_rows.get(schema_hash, 0)
                    if max_rows_per_schema is not None:
                        remaining = max(0, max_rows_per_schema - current_rows)
                        clean_df = clean_df.iloc[:remaining]
                    if len(clean_df) < 2:
                        results["datasets_skipped"] += 1
                        progress.advance(task)
                        continue
                    seen_schemas.add(schema_hash)
                    schema_groups.setdefault(schema_hash, []).append(clean_df)
                    schema_rows[schema_hash] = current_rows + len(clean_df)
                    results["total_rows_trained"] += len(clean_df)
                    results["datasets_processed"] += 1

                    self.logger.debug(
                        f"    -> {len(clean_df):,} rows x {len(clean_df.columns)} cols"
                    )

                    # Generate synthetic dirty version for validation/comparison
                    if generate_synthetic and len(clean_df) <= 100000:
                        dirty_df, corruption_log = (
                            self.dirty_generator.generate_dirty_version(clean_df.copy())
                        )
                        safe_rel_name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(rel_path))
                        dirty_path = (
                            DATA_DIR
                            / "synthetic_dirty"
                            / f"{safe_rel_name}_{schema_hash}_dirty.csv"
                        )
                        dirty_path.parent.mkdir(parents=True, exist_ok=True)
                        dirty_df.to_csv(dirty_path, index=False)

                except Exception as e:
                    self.logger.error(f"Error processing {file_path.name}: {e}")
                    results["errors"].append(f"{file_path.name}: {str(e)[:100]}")
                    results["datasets_skipped"] += 1

                progress.advance(task)

        results["schema_diversity"] = len(seen_schemas)
        self.logger.info(
            f"\n  Schema diversity: {len(seen_schemas)} unique column layouts"
        )

        # Combine datasets for training
        if schema_groups:
            self.logger.info(
                f"\n[bold]Training {len(schema_groups)} schema groups...[/bold]"
            )
            classical_success = False
            deep_success = False
            pattern_success = False

            for schema_hash, dfs in schema_groups.items():
                self.logger.info(
                    f"\n[bold]Training for schema {schema_hash} ({len(dfs)} datasets)[/bold]"
                )
                combined_clean = pd.concat(dfs, ignore_index=True)
                self.ml_cleaner = ClassicalMLCleaner(
                    model_dir=self.models_dir / "classical"
                )

                # ==== Train Classical ML ====
                self.logger.info("\n[bold cyan]Training Classical ML Models...[/]")
                try:
                    self.ml_cleaner.process(
                        combined_clean,
                        score_columns=True,
                        impute_missing=False,  # Don't impute training data
                        detect_outliers=False,  # Don't detect outliers on training data
                    )
                    self.ml_cleaner.smart_imputer.fit(combined_clean)
                    self.ml_cleaner.save_models(f"classical_state_{schema_hash}.pkl")
                    classical_success = True
                    self.logger.info("  Classical ML models saved")
                except Exception as e:
                    self.logger.error(
                        f"Classical ML training failed for {schema_hash}: {e}"
                    )
                    results["errors"].append(f"Classical ML {schema_hash}: {e}")

                # ==== Train Deep Learning ====
                self.logger.info(
                    "\n[bold cyan]Training Deep Learning Models (high-capacity)...[/]"
                )
                try:
                    # Reset detector state (reuse same device)
                    self.dl_detector = DeepAnomalyDetector(
                        model_dir=self.models_dir / "deep_learning",
                        device=getattr(self.dl_detector, "device", None),
                    )
                    self.dl_detector.fit(combined_clean)

                    if self.dl_detector.is_fitted:
                        self.dl_detector.save_model(
                            f"autoencoder_model_{schema_hash}.pkl"
                        )
                        deep_success = True
                        self.logger.info("  Deep learning model saved")
                    else:
                        msg = (
                            f"Deep Learning {schema_hash}: model not fitted "
                            f"(dependency unavailable or insufficient data)"
                        )
                        self.logger.warning(msg)
                        results["errors"].append(msg)
                except Exception as e:
                    self.logger.error(
                        f"Deep learning training failed for {schema_hash}: {e}"
                    )
                    results["errors"].append(f"Deep Learning {schema_hash}: {e}")

                self.logger.info("\n[bold cyan]Learning Data Patterns...[/]")
                try:
                    self.pattern_learner.learn_patterns(combined_clean)
                    pattern_success = True
                    self.logger.info("  Pattern learning complete")
                except Exception as e:
                    self.logger.error(f"Pattern learning failed for {schema_hash}: {e}")
                    results["errors"].append(f"Pattern Learning {schema_hash}: {e}")

            results["classical_ml_trained"] = classical_success
            results["deep_learning_trained"] = deep_success
            results["patterns_learned"] = pattern_success
        else:
            results["errors"].append(
                "No schema groups available after sampling and filtering"
            )

        self._log_training_results(results)
        return results

    def _find_training_files(self) -> List[Path]:
        from .utils import discover_dataset_files

        return discover_dataset_files(self.training_data_dir)

    def _log_training_results(self, results: Dict[str, Any]):
        """Log training results summary."""
        self.logger.info("")
        self.logger.info("=" * 60)
        self.logger.info("[bold green]TRAINING COMPLETE[/]")
        self.logger.info("=" * 60)
        self.logger.info(
            f"  Files found:         {results.get('total_files_found', 0)}"
        )
        self.logger.info(f"  Datasets processed:  {results['datasets_processed']}")
        self.logger.info(f"  Datasets skipped:    {results.get('datasets_skipped', 0)}")
        self.logger.info(
            f"  Total rows trained:  {results.get('total_rows_trained', 0):,}"
        )
        self.logger.info(
            f"  Schema diversity:    {results.get('schema_diversity', 0)} unique layouts"
        )
        self.logger.info(
            f"  Classical ML:        {'OK' if results['classical_ml_trained'] else 'FAILED'}"
        )
        self.logger.info(
            f"  Deep Learning:       {'OK' if results['deep_learning_trained'] else 'FAILED'}"
        )
        self.logger.info(
            f"  Pattern Learning:    {'OK' if results['patterns_learned'] else 'FAILED'}"
        )

        if results["errors"]:
            self.logger.warning(f"  Errors:              {len(results['errors'])}")
            for err in results["errors"][:10]:
                self.logger.warning(f"    - {err}")


def train_models(
    training_data_dir: Optional[Path] = None, generate_synthetic: bool = True
) -> Dict[str, Any]:
    """
    Convenience function to train all models.

    Args:
        training_data_dir: Directory with training data
        generate_synthetic: Whether to generate synthetic dirty data

    Returns:
        Training results
    """
    trainer = ModelTrainer(training_data_dir=training_data_dir)
    return trainer.train_all(generate_synthetic=generate_synthetic)
