"""
Model Trainer for the Hybrid Intelligent Dataset Cleaner.

Training learns from clean reference tables, grouped by schema (their
normalized column names, see ``parsing.schema_fingerprint``):

- Classical ML: imputation strategy and reference fill value per column.
- Deep learning: an autoencoder whose reconstruction error flags unusual rows.

The cleaner applies the rule engine to every input and then loads the models
whose schema matches the cleaned columns.
"""

import json
import random
import string
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
)

from .classical_ml import ClassicalMLCleaner
from .deep_learning import DeepAnomalyDetector
from .parsing import schema_fingerprint
from .rule_engine import RuleEngine
from .utils import (
    DATA_DIR,
    MODELS_DIR,
    console,
    discover_dataset_files,
    get_logger,
    load_dataset,
)

DEFAULT_MAX_ROWS_PER_SCHEMA = 100_000
SYNTHETIC_SAMPLE_ROWS = 50_000


# ============================================================================
# SYNTHETIC DATA GENERATOR
# ============================================================================
class SyntheticDirtyGenerator:
    """
    Creates dirty copies of clean tables with realistic corruption patterns
    (missing markers, duplicates, whitespace, typos, mojibake, outliers,
    mixed formats). The copies are test inputs for the cleaner.
    """

    def __init__(self, seed: int = 42):
        self.logger = get_logger()
        self.seed = seed
        random.seed(seed)
        np.random.seed(seed)

    @staticmethod
    def _get_text_columns(df: pd.DataFrame) -> List[Any]:
        return [
            col
            for col in df.columns
            if pd.api.types.is_object_dtype(df[col].dtype)
            or pd.api.types.is_string_dtype(df[col].dtype)
        ]

    @staticmethod
    def _get_numeric_columns(df: pd.DataFrame) -> List[Any]:
        return [
            col
            for col in df.columns
            if pd.api.types.is_numeric_dtype(df[col])
            and not pd.api.types.is_bool_dtype(df[col])
        ]

    @staticmethod
    def _pick(index: pd.Index, rate: float, total: int) -> np.ndarray:
        n = min(int(total * rate), len(index))
        return np.random.choice(index, size=n, replace=False) if n > 0 else np.array([])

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
    ) -> Tuple[pd.DataFrame, Dict[str, int]]:
        """Return (dirty copy, count of injected corruptions per pattern)."""
        self.logger.info("[bold cyan]Synthetic Generator:[/] Creating dirty data")
        dirty = df.copy().reset_index(drop=True)
        # Text corruption needs columns that accept any Python object.
        for col in dirty.columns:
            if isinstance(dirty[col].dtype, (pd.StringDtype, pd.CategoricalDtype)):
                dirty[col] = dirty[col].astype(object)

        steps = [
            ("missing_injected", self._inject_missing, missing_rate),
            ("duplicates_injected", self._inject_duplicates, duplicate_rate),
            ("formats_corrupted", self._corrupt_formats, format_corruption_rate),
            ("outliers_injected", self._inject_outliers, outlier_rate),
            ("typos_injected", self._inject_typos, typo_rate),
            (
                "encoding_corrupted",
                self._inject_encoding_artifacts,
                encoding_corruption_rate,
            ),
            (
                "inconsistent_casing",
                self._inject_inconsistent_casing,
                inconsistent_casing_rate,
            ),
            (
                "delimiters_injected",
                self._inject_delimiter_noise,
                delimiter_injection_rate,
            ),
            (
                "whitespace_variants",
                self._inject_whitespace_variants,
                whitespace_variant_rate,
            ),
            (
                "near_duplicates_injected",
                self._inject_near_duplicates,
                near_duplicate_rate,
            ),
            (
                "currency_percentages_injected",
                self._inject_currency_and_percentages,
                0.05,
            ),
            ("mixed_dates_injected", self._inject_mixed_dates, 0.05),
            ("merged_blanks_injected", self._inject_merged_blanks, 0.02),
            ("contact_mistakes_injected", self._inject_contact_mistakes, 0.05),
        ]
        corruption_log: Dict[str, int] = {}
        for key, step, rate in steps:
            dirty, corruption_log[key] = step(dirty, rate)

        self.logger.info(
            f"  Total corruptions applied: {sum(corruption_log.values()):,}"
        )
        self.logger.debug(f"  Breakdown: {corruption_log}")
        return dirty, corruption_log

    def _corrupt_text(
        self, df: pd.DataFrame, rate: float, corrupt
    ) -> Tuple[pd.DataFrame, int]:
        """Apply ``corrupt(str) -> str`` to a random share of each text column."""
        count = 0
        for col in self._get_text_columns(df):
            valid = df.index[(df[col].notna() & (df[col].astype(str) != "")).to_numpy()]
            indices = self._pick(valid, rate, len(df))
            if len(indices):
                df.loc[indices, col] = df.loc[indices, col].astype(str).map(corrupt)
                count += len(indices)
        return df, count

    def _inject_missing(
        self, df: pd.DataFrame, rate: float
    ) -> Tuple[pd.DataFrame, int]:
        """Missing values in every column: NaN plus textual null markers."""
        markers = ["", " ", "  ", "N/A", "n/a", "null", "NULL", "None", "-"]
        count = 0
        for col in df.columns:
            indices = self._pick(df.index, rate, len(df))
            if not len(indices):
                continue
            series = df[col]
            if pd.api.types.is_bool_dtype(series):
                df[col] = series.astype("boolean")
                df.loc[indices, col] = pd.NA
            elif pd.api.types.is_datetime64_any_dtype(
                series
            ) or pd.api.types.is_numeric_dtype(series):
                if pd.api.types.is_integer_dtype(series) and isinstance(
                    series.dtype, np.dtype
                ):
                    df[col] = series.astype("Int64")  # NumPy ints cannot hold nulls
                df.loc[indices, col] = None
            else:
                choices = [random.choice(markers + [None]) for _ in indices]
                df.loc[indices, col] = pd.Series(choices, index=indices, dtype=object)
            count += len(indices)
        return df, count

    def _inject_duplicates(
        self, df: pd.DataFrame, rate: float
    ) -> Tuple[pd.DataFrame, int]:
        n = int(len(df) * rate)
        if n == 0:
            return df, 0
        duplicates = df.loc[np.random.choice(df.index, size=n, replace=True)]
        return pd.concat([df, duplicates], ignore_index=True), n

    def _corrupt_formats(
        self, df: pd.DataFrame, rate: float
    ) -> Tuple[pd.DataFrame, int]:
        operations = [
            lambda x: f"  {x}",
            lambda x: f"{x}  ",
            lambda x: f" {x} ",
            str.upper,
            str.lower,
            str.title,
            lambda x: f"\t{x}",
            lambda x: f"{x}\n",
        ]
        return self._corrupt_text(df, rate, lambda v: random.choice(operations)(v))

    def _inject_outliers(
        self, df: pd.DataFrame, rate: float
    ) -> Tuple[pd.DataFrame, int]:
        count = 0
        for col in self._get_numeric_columns(df):
            values = pd.to_numeric(df[col], errors="coerce").astype(float)
            present = values.dropna()
            indices = self._pick(present.index, rate, len(df))
            if not len(indices):
                continue
            mean = float(present.mean())
            std = float(present.std(ddof=1)) if len(present) > 1 else 0.0
            std = std or (abs(mean) * 0.1 if mean else 1.0)
            signs = np.random.choice([-1, 1], size=len(indices))
            magnitudes = np.random.uniform(3, 10, size=len(indices))
            values.loc[indices] = mean + signs * magnitudes * std
            df[col] = values  # float column; integer dtypes cannot hold outliers
            count += len(indices)
        return df, count

    def _inject_typos(self, df: pd.DataFrame, rate: float) -> Tuple[pd.DataFrame, int]:
        def make_typo(val: str) -> str:
            if len(val) < 2:
                return val
            pos = random.randint(0, len(val) - 1)
            kind = random.choice(["swap", "insert", "delete", "replace"])
            if kind == "swap" and pos < len(val) - 1:
                chars = list(val)
                chars[pos], chars[pos + 1] = chars[pos + 1], chars[pos]
                return "".join(chars)
            if kind == "insert":
                return val[:pos] + random.choice(string.ascii_lowercase) + val[pos:]
            if kind == "delete":
                return val[:pos] + val[pos + 1 :]
            return val[:pos] + random.choice(string.ascii_lowercase) + val[pos + 1 :]

        return self._corrupt_text(df, rate, make_typo)

    def _inject_encoding_artifacts(
        self, df: pd.DataFrame, rate: float
    ) -> Tuple[pd.DataFrame, int]:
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

        def inject(val: str) -> str:
            pos = random.randint(0, len(val))
            return val[:pos] + random.choice(artifacts) + val[pos:]

        return self._corrupt_text(df, rate, inject)

    def _inject_inconsistent_casing(
        self, df: pd.DataFrame, rate: float
    ) -> Tuple[pd.DataFrame, int]:
        casings = [
            str.upper,
            str.lower,
            str.title,
            str.swapcase,
            lambda x: x[:1].lower() + x[1:],
        ]
        return self._corrupt_text(df, rate, lambda v: random.choice(casings)(v))

    def _inject_delimiter_noise(
        self, df: pd.DataFrame, rate: float
    ) -> Tuple[pd.DataFrame, int]:
        delimiters = [",", ";", "|", "\t", '"', "'"]

        def inject(val: str) -> str:
            pos = random.randint(0, len(val))
            return val[:pos] + random.choice(delimiters) + val[pos:]

        return self._corrupt_text(df, rate, inject)

    def _inject_whitespace_variants(
        self, df: pd.DataFrame, rate: float
    ) -> Tuple[pd.DataFrame, int]:
        variants = ["\t", "\xa0", "\u200b", "  ", "   ", "\r\n", "\r"]

        def inject(val: str) -> str:
            ws = random.choice(variants)
            where = random.choice(["prefix", "suffix", "middle"])
            if where == "suffix":
                return val + ws
            if where == "middle" and len(val) > 1:
                pos = random.randint(1, len(val) - 1)
                return val[:pos] + ws + val[pos:]
            return ws + val

        return self._corrupt_text(df, rate, inject)

    def _inject_near_duplicates(
        self, df: pd.DataFrame, rate: float
    ) -> Tuple[pd.DataFrame, int]:
        """Append copies of rows with one or two slightly changed fields."""
        n = int(len(df) * rate)
        if n == 0:
            return df, 0
        near = df.loc[np.random.choice(df.index, size=n, replace=True)].reset_index(
            drop=True
        )
        # Changes keep each column's dtype (integers stay integers).
        for i in range(n):
            for col in random.sample(
                list(near.columns), min(random.randint(1, 2), near.shape[1])
            ):
                val = near.at[i, col]
                if isinstance(val, bool) or pd.isna(val):
                    continue
                if isinstance(val, (int, np.integer)):
                    near.at[i, col] = int(round(int(val) * random.uniform(0.99, 1.01)))
                elif isinstance(val, (float, np.floating)):
                    near.at[i, col] = float(val) * random.uniform(0.99, 1.01)
                elif isinstance(val, str) and val:
                    near.at[i, col] = val.strip() + " "
        return pd.concat([df, near], ignore_index=True), n

    def _inject_currency_and_percentages(
        self, df: pd.DataFrame, rate: float
    ) -> Tuple[pd.DataFrame, int]:
        def inject(val: Any) -> str:
            text = str(val)
            kind = random.choice(["currency", "percent", "comma_decimal"])
            if kind == "currency":
                return f"${text}" if random.random() > 0.5 else f"€ {text}"
            if kind == "percent":
                return f"{text}%"
            return text.replace(".", ",")

        count = 0
        for col in self._get_numeric_columns(df):
            df[col] = df[col].astype(object)
            indices = self._pick(df.index[df[col].notna().to_numpy()], rate, len(df))
            if len(indices):
                df.loc[indices, col] = df.loc[indices, col].map(inject)
                count += len(indices)
        return df, count

    def _inject_mixed_dates(
        self, df: pd.DataFrame, rate: float
    ) -> Tuple[pd.DataFrame, int]:
        formats = ["%m/%d/%Y", "%d-%m-%Y", "%Y.%m.%d", "%B %d, %Y"]

        def reformat(val: Any) -> str:
            try:
                return pd.to_datetime(val).strftime(random.choice(formats))
            except (ValueError, TypeError, OverflowError):
                return str(val)

        count = 0
        for col in df.columns:
            if "date" not in str(
                col
            ).lower() and not pd.api.types.is_datetime64_any_dtype(df[col]):
                continue
            df[col] = df[col].astype(object)
            indices = self._pick(df.index[df[col].notna().to_numpy()], rate, len(df))
            if len(indices):
                df.loc[indices, col] = df.loc[indices, col].map(reformat)
                count += len(indices)
        return df, count

    def _inject_merged_blanks(
        self, df: pd.DataFrame, rate: float
    ) -> Tuple[pd.DataFrame, int]:
        """Blank runs below a value, like exported merged cells."""
        if len(df) < 3:
            return df, 0
        count = 0
        for col in self._get_text_columns(df):
            for _ in range(max(1, int(len(df) * rate / 3))):
                start = random.randint(0, len(df) - 3)
                indices = df.index[
                    start + 1 : min(start + random.randint(2, 5), len(df))
                ]
                df.loc[indices, col] = None
                count += len(indices)
        return df, count

    def _inject_contact_mistakes(
        self, df: pd.DataFrame, rate: float
    ) -> Tuple[pd.DataFrame, int]:
        count = 0
        for col in df.columns:
            name = str(col).lower()
            is_email = "email" in name
            if not (is_email or "phone" in name or "mobile" in name):
                continue
            df[col] = df[col].astype(object)
            indices = self._pick(df.index[df[col].notna().to_numpy()], rate, len(df))
            if not len(indices):
                continue

            def mistake(val: str) -> str:
                if is_email:
                    if random.random() > 0.5:
                        return val.replace("@", " at ").replace(".", " dot ")
                    return val + " "
                return (
                    val + " (home)" if random.random() > 0.5 else val.replace("-", "")
                )

            df.loc[indices, col] = df.loc[indices, col].astype(str).map(mistake)
            count += len(indices)
        return df, count


# ============================================================================
# MODEL TRAINER
# ============================================================================
class ModelTrainer:
    """Trains classical and autoencoder models per schema from clean reference data."""

    def __init__(
        self,
        training_data_dir: Optional[Path] = None,
        models_dir: Optional[Path] = None,
        synthetic_dir: Optional[Path] = None,
    ):
        self.logger = get_logger()
        self.training_data_dir = (
            Path(training_data_dir) if training_data_dir else DATA_DIR / "training"
        )
        self.models_dir = Path(models_dir) if models_dir else MODELS_DIR
        self.synthetic_dir = (
            Path(synthetic_dir) if synthetic_dir else DATA_DIR / "synthetic_dirty"
        )
        self.training_data_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.dirty_generator = SyntheticDirtyGenerator()
        self.dl_detector = DeepAnomalyDetector(
            model_dir=self.models_dir / "deep_learning"
        )

    def train_all(
        self,
        generate_synthetic: bool = False,
        max_rows_per_file: Optional[int] = None,
        max_rows_per_schema: Optional[int] = DEFAULT_MAX_ROWS_PER_SCHEMA,
        max_files: Optional[int] = None,
        epochs: int = 100,
    ) -> Dict[str, Any]:
        """
        Train all models on the clean reference files.

        Args:
            generate_synthetic: Also write a dirty sample per schema for testing
            max_rows_per_file: Row limit per file (None = all rows)
            max_rows_per_schema: Row cap per schema (None = no cap; needs memory)
            max_files: Optional cap on the number of files
            epochs: Autoencoder training epochs

        Returns:
            Training summary
        """
        self.logger.info("=" * 60)
        self.logger.info("[bold magenta]OPTIONAL MODEL TRAINING[/]")
        self.logger.info("=" * 60)

        results: Dict[str, Any] = {
            "datasets_processed": 0,
            "datasets_skipped": 0,
            "total_rows_trained": 0,
            "total_files_found": 0,
            "schema_diversity": 0,
            "rows_per_schema_cap": max_rows_per_schema,
            "classical_ml_trained": False,
            "deep_learning_trained": False,
            "schemas": [],
            "errors": [],
        }

        training_files = discover_dataset_files(self.training_data_dir)
        if not training_files:
            self.logger.error(
                "No clean reference files found; add representative data before training"
            )
            results["errors"].append("No clean reference training data available")
            return results
        if max_files is not None and max_files > 0:
            training_files = training_files[:max_files]
        results["total_files_found"] = len(training_files)

        total_gb = sum(f.stat().st_size for f in training_files) / (1024**3)
        self.logger.info(
            f"Found [bold]{len(training_files)}[/] training files ({total_gb:.2f} GB)"
        )
        self.logger.info(
            f"[dim]Rows per file: {max_rows_per_file or 'all'} · rows per schema: {max_rows_per_schema or 'all'}[/]"
        )

        schema_groups = self._collect_schema_groups(
            training_files, results, max_rows_per_file, max_rows_per_schema
        )
        results["schema_diversity"] = len(schema_groups)

        for schema_hash in list(schema_groups):
            group = schema_groups.pop(schema_hash)  # release memory as we go
            summary = self._train_schema(
                schema_hash, group, results, generate_synthetic, epochs
            )
            results["schemas"].append(summary)
            results["classical_ml_trained"] |= summary["classical_ml"]
            results["deep_learning_trained"] |= summary["deep_learning"]

        if not results["schemas"]:
            results["errors"].append(
                "No usable training tables after loading and cleaning"
            )
        self._write_manifest(results)
        self._log_training_results(results)
        return results

    def _collect_schema_groups(
        self,
        training_files: List[Path],
        results: Dict[str, Any],
        max_rows_per_file: Optional[int],
        max_rows_per_schema: Optional[int],
    ) -> Dict[str, Dict[str, Any]]:
        """Load, clean and group files by schema, honouring the per-schema cap."""
        groups: Dict[str, Dict[str, Any]] = {}
        # Raw header layout -> cleaned schema, so files of a full schema are skipped
        # without loading their rows.
        header_schema: Dict[str, str] = {}

        def remaining(schema_hash: str) -> Optional[int]:
            if max_rows_per_schema is None:
                return None
            used = groups[schema_hash]["rows"] if schema_hash in groups else 0
            return max(0, max_rows_per_schema - used)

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
                rel_path = (
                    file_path.relative_to(self.training_data_dir)
                    if file_path.is_relative_to(self.training_data_dir)
                    else Path(file_path.name)
                )
                try:
                    header_key = self._header_key(file_path)
                    known = header_schema.get(header_key) if header_key else None
                    limit = max_rows_per_file
                    if known is not None and remaining(known) is not None:
                        if remaining(known) == 0:
                            self.logger.info(
                                f"  Skipping {rel_path}: schema {known} already has {max_rows_per_schema:,} rows"
                            )
                            results["datasets_skipped"] += 1
                            continue
                        limit = (
                            remaining(known)
                            if limit is None
                            else min(limit, remaining(known))
                        )

                    self.logger.info(f"\n  Loading: {rel_path}")
                    raw = load_dataset(
                        file_path,
                        max_rows=limit,
                        progress=progress,
                        progress_task_id=file_task,
                        progress_description=f"Loading {rel_path}",
                    )
                    if len(raw) < 2:
                        self.logger.warning(
                            f"  Skipping {rel_path}: too few rows ({len(raw)})"
                        )
                        results["datasets_skipped"] += 1
                        continue

                    clean = RuleEngine().clean(raw).cleaned_df.reset_index(drop=True)
                    del raw
                    schema_hash = schema_fingerprint(clean)
                    if header_key:
                        header_schema[header_key] = schema_hash
                    room = remaining(schema_hash)
                    if room is not None:
                        clean = clean.iloc[:room]
                    if len(clean) < 2:
                        results["datasets_skipped"] += 1
                        continue

                    group = groups.setdefault(
                        schema_hash, {"frames": [], "rows": 0, "files": []}
                    )
                    group["frames"].append(clean)
                    group["rows"] += len(clean)
                    group["files"].append(str(rel_path))
                    results["total_rows_trained"] += len(clean)
                    results["datasets_processed"] += 1
                    self.logger.debug(
                        f"    -> {len(clean):,} rows x {clean.shape[1]} cols (schema {schema_hash})"
                    )
                except Exception as e:
                    self.logger.error(f"Error processing {rel_path}: {e}")
                    results["errors"].append(f"{rel_path}: {str(e)[:200]}")
                    results["datasets_skipped"] += 1
                finally:
                    progress.advance(task)
        return groups

    @staticmethod
    def _header_key(file_path: Path) -> Optional[str]:
        """Fingerprint of the raw header row, or None when it cannot be read cheaply."""
        try:
            header = load_dataset(file_path, max_rows=0, silent=True)
        except Exception:
            return None
        return schema_fingerprint(header) if len(header.columns) else None

    def _train_schema(
        self,
        schema_hash: str,
        group: Dict[str, Any],
        results: Dict[str, Any],
        generate_synthetic: bool,
        epochs: int,
    ) -> Dict[str, Any]:
        combined = pd.concat(group["frames"], ignore_index=True)
        group["frames"].clear()
        summary = {
            "schema": schema_hash,
            "columns": [str(c) for c in combined.columns],
            "rows": len(combined),
            "files": group["files"],
            "classical_ml": False,
            "deep_learning": False,
        }
        self.logger.info(
            f"\n[bold]Training schema {schema_hash}[/bold] · {len(group['files'])} file(s) · {len(combined):,} rows"
        )

        try:
            classical = ClassicalMLCleaner(model_dir=self.models_dir / "classical")
            classical.smart_imputer.fit(combined)
            classical.save_models(f"classical_state_{schema_hash}.pkl")
            summary["classical_ml"] = True
        except Exception as e:
            self.logger.error(f"Classical ML training failed for {schema_hash}: {e}")
            results["errors"].append(f"Classical ML {schema_hash}: {e}")

        try:
            self.dl_detector = DeepAnomalyDetector(
                model_dir=self.models_dir / "deep_learning",
                device=getattr(self.dl_detector, "device", None),
                epochs=epochs,
            )
            self.dl_detector.fit(combined)
            if self.dl_detector.is_fitted:
                self.dl_detector.save_model(f"autoencoder_model_{schema_hash}.pkl")
                summary["deep_learning"] = True
            else:
                message = f"Deep Learning {schema_hash}: model not fitted (dependency unavailable or insufficient data)"
                self.logger.warning(message)
                results["errors"].append(message)
        except Exception as e:
            self.logger.error(f"Deep learning training failed for {schema_hash}: {e}")
            results["errors"].append(f"Deep Learning {schema_hash}: {e}")

        if generate_synthetic:
            try:
                dirty, _ = self.dirty_generator.generate_dirty_version(
                    combined.head(SYNTHETIC_SAMPLE_ROWS)
                )
                self.synthetic_dir.mkdir(parents=True, exist_ok=True)
                dirty_path = self.synthetic_dir / f"{schema_hash}_dirty.csv"
                dirty.to_csv(dirty_path, index=False, encoding="utf-8")
                summary["synthetic_dirty_file"] = str(dirty_path)
            except Exception as e:
                self.logger.error(
                    f"Synthetic data generation failed for {schema_hash}: {e}"
                )
                results["errors"].append(f"Synthetic {schema_hash}: {e}")
        return summary

    def _write_manifest(self, results: Dict[str, Any]) -> None:
        """Record which schemas (column sets) have trained models."""
        manifest = {
            "trained_at": datetime.now().isoformat(timespec="seconds"),
            "training_dir": str(self.training_data_dir),
            "schemas": results["schemas"],
            "errors": results["errors"],
        }
        path = self.models_dir / "training_manifest.json"
        path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        results["manifest_path"] = str(path)

    def _log_training_results(self, results: Dict[str, Any]) -> None:
        self.logger.info("")
        self.logger.info("=" * 60)
        self.logger.info("[bold green]TRAINING COMPLETE[/]")
        self.logger.info("=" * 60)
        self.logger.info(f"  Files found:         {results['total_files_found']}")
        self.logger.info(f"  Datasets processed:  {results['datasets_processed']}")
        self.logger.info(f"  Datasets skipped:    {results['datasets_skipped']}")
        self.logger.info(f"  Total rows trained:  {results['total_rows_trained']:,}")
        self.logger.info(
            f"  Schema diversity:    {results['schema_diversity']} unique layouts"
        )
        self.logger.info(
            f"  Classical ML:        {'OK' if results['classical_ml_trained'] else 'FAILED'}"
        )
        self.logger.info(
            f"  Deep Learning:       {'OK' if results['deep_learning_trained'] else 'FAILED'}"
        )
        if results["errors"]:
            self.logger.warning(f"  Errors:              {len(results['errors'])}")
            for err in results["errors"][:10]:
                self.logger.warning(f"    - {err}")
