"""
Optional autoencoder anomaly detection (PyOD) for the Hybrid Intelligent
Dataset Cleaner. Flagged rows go to review; values are never changed.
"""

import importlib
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .utils import MODELS_DIR, get_logger, infer_column_type
from .utils import series_at as _series_at

PYOD_IMPORT_ERROR: Optional[str] = None
try:
    importlib.import_module("pyod.models.auto_encoder")
    PYOD_AVAILABLE = True
except ImportError as e:
    PYOD_AVAILABLE = False
    PYOD_IMPORT_ERROR = str(e)

MODEL_FORMAT_VERSION = 2
MISSING = "__MISSING__"
MAX_CATEGORIES = 10_000
# Scaled features are clipped so extreme values cannot overflow float32 training.
FEATURE_CLIP = 1e4
_EPOCH = pd.Timestamp("1970-01-01", tz="UTC")


@lru_cache(maxsize=1)
def _get_best_device() -> str:
    """Detect the best available compute device (CUDA GPU > CPU)."""
    try:
        import torch

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            logging.getLogger("hybrid_cleaner").info(
                f"[bold green]GPU detected:[/] {name} ({vram:.1f} GB VRAM) — using CUDA"
            )
            return "cuda"
    except Exception:
        pass
    return "cpu"


def _encoder_layers(n_features: int) -> List[int]:
    """Encoder widths ending in a bottleneck narrower than the input.

    PyOD mirrors this list to build the decoder, so it must describe the
    encoder only (e.g. [32, 16, 8, 5] for 10 features).
    """
    bottleneck = max(1, min(16, n_features // 2))
    width = int(min(256, max(8, 2 ** int(np.ceil(np.log2(2 * n_features))))))
    layers = []
    while width > bottleneck:
        layers.append(width)
        width //= 2
    layers.append(bottleneck)
    return layers


def _feature_kind(series: pd.Series) -> Optional[str]:
    """Model-facing kind of a column, or None when it is not a useful feature."""
    if pd.api.types.is_bool_dtype(series):
        return "category"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    inferred = infer_column_type(series)
    if inferred == "numeric":
        return "numeric"
    if inferred in {"categorical", "boolean"}:
        return "category"
    if inferred == "datetime":
        return "datetime"
    return None  # identifiers, free text and empty columns


def _numeric_values(series: pd.Series) -> np.ndarray:
    return pd.to_numeric(series, errors="coerce").astype(float).to_numpy()


def _datetime_values(series: pd.Series) -> np.ndarray:
    """Days since 1970 (UTC); unparseable values become NaN."""
    if pd.api.types.is_datetime64_any_dtype(series):
        stamps = (
            series.dt.tz_convert("UTC")
            if series.dt.tz is not None
            else series.dt.tz_localize("UTC")
        )
    else:
        stamps = pd.to_datetime(series, errors="coerce", utc=True, format="ISO8601")
    return ((stamps - _EPOCH).dt.total_seconds() / 86400.0).to_numpy(dtype=float)


def _category_keys(series: pd.Series) -> pd.Series:
    return series.astype(object).where(series.notna(), MISSING).astype(str)


class DeepAnomalyDetector:
    """
    Autoencoder anomaly detection (PyOD). Train on clean reference data, then
    score new rows by reconstruction error. GPU-accelerated when available.

    Feature encoding is fixed at fit time and reused at inference: numeric
    and date columns are numbers (missing/invalid -> training median),
    categorical columns are encoded by their training frequency (unseen
    values -> 0).
    """

    def __init__(
        self,
        contamination: float = 0.05,
        hidden_neurons: Optional[List[int]] = None,
        epochs: int = 100,
        batch_size: int = 64,
        model_dir: Optional[Path] = None,
        device: Optional[str] = None,
    ):
        self.logger = get_logger()
        self.contamination = contamination
        self.hidden_neurons = hidden_neurons
        self.epochs = epochs
        self.model_dir = model_dir or MODELS_DIR / "deep_learning"
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.device = device if device is not None else _get_best_device()
        # GPUs get larger batches for throughput.
        self.batch_size = (
            512 if self.device == "cuda" and batch_size == 64 else batch_size
        )

        self.autoencoder: Any = None
        self.scaler = StandardScaler()
        self.features: List[Dict[str, Any]] = []
        self.is_fitted = False

        if not PYOD_AVAILABLE:
            hint = f" ({PYOD_IMPORT_ERROR})" if PYOD_IMPORT_ERROR else ""
            self.logger.warning(
                f"PyOD not available{hint}. Install requirements-ml.txt to enable "
                "autoencoder training."
            )

    @property
    def feature_names(self) -> List[str]:
        return [feature["column"] for feature in self.features]

    # ------------------------------------------------------------------
    # Features
    # ------------------------------------------------------------------
    def _fit_features(self, df: pd.DataFrame) -> None:
        self.features = []
        for col_idx, col in enumerate(df.columns):
            series = _series_at(df, col_idx)
            kind = _feature_kind(series)
            if kind is None:
                continue
            feature: Dict[str, Any] = {"column": col, "kind": kind}
            if kind == "category":
                freq = _category_keys(series).value_counts(normalize=True)
                feature["frequencies"] = freq.head(MAX_CATEGORIES).to_dict()
            else:
                values = (
                    _numeric_values(series)
                    if kind == "numeric"
                    else _datetime_values(series)
                )
                median = np.nanmedian(values) if np.isfinite(values).any() else 0.0
                feature["fill"] = float(median)
            self.features.append(feature)

    def _encode(self, df: pd.DataFrame) -> np.ndarray:
        missing = [name for name in self.feature_names if name not in df.columns]
        if missing:
            raise ValueError(f"Missing trained model features: {sorted(missing)}")
        columns = []
        for feature in self.features:
            series = df[feature["column"]]
            if isinstance(series, pd.DataFrame):  # duplicated label
                series = series.iloc[:, 0]
            if feature["kind"] == "category":
                values = (
                    _category_keys(series)
                    .map(feature["frequencies"])
                    .fillna(0.0)
                    .to_numpy(dtype=float)
                )
            else:
                values = (
                    _numeric_values(series)
                    if feature["kind"] == "numeric"
                    else _datetime_values(series)
                )
                values = np.where(np.isfinite(values), values, feature["fill"])
            columns.append(values)
        return np.column_stack(columns)

    def _prepare(self, df: pd.DataFrame, fit: bool = False) -> Optional[np.ndarray]:
        if df.empty:
            return None
        if fit:
            self._fit_features(df)
        if not self.features:
            return None
        X = self._encode(df)
        X = self.scaler.fit_transform(X) if fit else self.scaler.transform(X)
        return np.clip(np.nan_to_num(X), -FEATURE_CLIP, FEATURE_CLIP)

    # ------------------------------------------------------------------
    # Training and inference
    # ------------------------------------------------------------------
    def fit(self, df: pd.DataFrame) -> None:
        """Train the autoencoder on clean reference data."""
        self.is_fitted = False
        if not PYOD_AVAILABLE:
            self.logger.warning("PyOD not available. Skipping deep learning training.")
            return

        self.logger.info("[bold cyan]Deep Learning:[/] Training autoencoder")
        X = self._prepare(df, fit=True)
        if X is None or X.shape[0] < 10:
            self.logger.warning("Insufficient data for deep learning training")
            return

        hidden = self.hidden_neurons or _encoder_layers(X.shape[1])
        self.hidden_neurons = hidden
        self.logger.info(
            f"  Device: {self.device.upper()} · features: {X.shape[1]} · "
            f"rows: {X.shape[0]:,} · encoder: {hidden}"
        )
        try:
            from pyod.models.auto_encoder import AutoEncoder

            self.autoencoder = AutoEncoder(
                hidden_neuron_list=hidden,
                epoch_num=self.epochs,
                batch_size=min(self.batch_size, X.shape[0]),
                contamination=self.contamination,
                preprocessing=False,  # already scaled
                device=self.device,
                verbose=0,
            )
            self.autoencoder.fit(X)
            self.is_fitted = True
            self.logger.info("  Autoencoder trained successfully")
        except Exception as e:
            self.logger.error(f"Autoencoder training failed: {e}")
            self.autoencoder = None

    def detect_anomalies(
        self, df: pd.DataFrame, return_scores: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Return a boolean anomaly flag per row (and optionally raw scores)."""
        if not PYOD_AVAILABLE or not self.is_fitted:
            raise ValueError("Anomaly detection requires PyOD and a fitted model")

        self.logger.info("[bold cyan]Deep Learning:[/] Detecting anomalies")
        X = self._prepare(df)
        if X is None:
            raise ValueError("No compatible features for anomaly detection")
        try:
            scores = np.asarray(self.autoencoder.decision_function(X), dtype=float)
        except Exception as e:
            self.logger.error(f"Anomaly detection failed: {e}")
            raise RuntimeError("Anomaly inference failed; results withheld") from e

        anomalies = scores > self.autoencoder.threshold_
        count = int(anomalies.sum())
        self.logger.info(f"  Detected {count} anomalies ({count / len(df) * 100:.2f}%)")
        return (anomalies, scores) if return_scores else anomalies

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save_model(self, filename: str = "autoencoder_model.pkl") -> Optional[Path]:
        """Save the model; network weights are stored on CPU for portability."""
        if not self.is_fitted:
            self.logger.warning("No fitted model to save")
            return None

        model_path = self.model_dir / filename
        network = getattr(self.autoencoder, "model", None)
        optimizer = getattr(self.autoencoder, "optimizer", None)
        try:
            if network is not None:
                network.to("cpu")
            self.autoencoder.device = "cpu"
            self.autoencoder.optimizer = None  # training-only state
            joblib.dump(
                {
                    "version": MODEL_FORMAT_VERSION,
                    "features": self.features,
                    "scaler": self.scaler,
                    "autoencoder": self.autoencoder,
                    "hidden_neurons": self.hidden_neurons,
                    "contamination": self.contamination,
                },
                model_path,
            )
        finally:
            self.autoencoder.optimizer = optimizer
            self.autoencoder.device = self.device
            if network is not None:
                network.to(self.device)
        self.logger.info(f"Saved deep learning model to {model_path}")
        return model_path

    def load_model(self, filename: str = "autoencoder_model.pkl") -> bool:
        """Load a trained model; False when missing, outdated or unreadable."""
        self.is_fitted = False
        self.autoencoder = None
        self.features = []
        model_path = self.model_dir / filename
        if not model_path.exists():
            self.logger.debug(f"No saved model found at {model_path}")
            return False
        try:
            state = joblib.load(model_path)
            if state.get("version") != MODEL_FORMAT_VERSION:
                self.logger.warning(
                    f"{model_path.name} uses an older model format; retrain it"
                )
                return False
            self.features = state["features"]
            self.scaler = state["scaler"]
            self.autoencoder = state["autoencoder"]
            self.hidden_neurons = state["hidden_neurons"]
            self.contamination = state["contamination"]
            network = getattr(self.autoencoder, "model", None)
            if network is not None:
                network.to(self.device)
            self.autoencoder.device = self.device
            self.is_fitted = True
            self.logger.info(f"Loaded deep learning model from {model_path}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to load model {model_path.name}: {e}")
            return False
