"""
Deep Learning module for the Hybrid Intelligent Dataset Cleaner.
Provides autoencoder-based anomaly detection using PyOD.
"""

from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Union, cast
import importlib
import logging
import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib

from .utils import get_logger, infer_column_type, MODELS_DIR

# Suppress PyOD/torch warnings
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

# Try to import PyOD
PYOD_IMPORT_ERROR: Optional[str] = None
try:
    importlib.import_module("pyod.models.auto_encoder")
    PYOD_AVAILABLE = True
except ImportError as e:
    PYOD_AVAILABLE = False
    PYOD_IMPORT_ERROR = str(e)


# ============================================================================
# DEEP ANOMALY DETECTOR
# ============================================================================
def _get_best_device() -> str:
    """Detect the best available compute device (CUDA GPU > CPU)."""
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            logging.getLogger("hybrid_cleaner").info(
                f"[bold green]GPU detected:[/] {name} ({vram:.1f} GB VRAM) — using CUDA"
            )
            return 'cuda'
    except Exception:
        pass
    return 'cpu'



class DeepAnomalyDetector:
    """
    Deep learning-based anomaly detection using autoencoders.
    Uses PyOD library for robust implementation.
    GPU-accelerated when CUDA is available.
    """

    def __init__(
        self,
        contamination: float = 0.05,
        hidden_neurons: Optional[List[int]] = None,
        epochs: int = 100,
        batch_size: int = 64,
        model_dir: Optional[Path] = None,
        device: Optional[str] = None
    ):
        """
        Initialize the deep anomaly detector.

        Args:
            contamination: Expected proportion of anomalies (0-0.5)
            hidden_neurons: List of neurons per hidden layer
            epochs: Training epochs
            batch_size: Training batch size (auto-increased for GPU)
            model_dir: Directory for model persistence
            device: 'cuda', 'cpu', or None (auto-detect)
        """
        self.logger = get_logger()
        self.contamination = contamination
        self.hidden_neurons = hidden_neurons
        self.epochs = epochs
        self.model_dir = model_dir or MODELS_DIR / "deep_learning"
        self.model_dir.mkdir(parents=True, exist_ok=True)

        # Auto-detect best device
        self.device = device if device is not None else _get_best_device()

        # GPU gets larger batch size for better throughput
        if self.device == 'cuda' and batch_size == 64:
            self.batch_size = 512
            self.logger.info("[bold green]GPU mode:[/] Batch size set to 512 for GPU throughput")
        else:
            self.batch_size = batch_size

        self.autoencoder = None
        self.scaler = StandardScaler()
        self.encoders: Dict[str, LabelEncoder] = {}
        self.feature_names: List[str] = []
        self.is_fitted = False

        if not PYOD_AVAILABLE:
            error_hint = f" ({PYOD_IMPORT_ERROR})" if PYOD_IMPORT_ERROR else ""
            self.logger.warning(
                "PyOD not available%s. Deep learning features disabled. "
                "Install pyod, torch, and tqdm to enable autoencoder training." % error_hint
            )

    def _prepare_features(
        self,
        df: pd.DataFrame,
        fit: bool = False
    ) -> Optional[np.ndarray]:
        """
        Prepare DataFrame for deep learning by encoding and scaling.

        Args:
            df: Input DataFrame
            fit: Whether to fit encoders/scaler

        Returns:
            Prepared numpy array or None if failed
        """
        if df.empty:
            return None

        prepared_cols = []

        for col_idx, col in enumerate(df.columns):
            series: pd.Series = pd.Series(df.iloc[:, col_idx], copy=False)
            inferred = infer_column_type(series)  # type: ignore[arg-type]

            if inferred == 'numeric':
                # Use numeric values directly
                numeric = pd.to_numeric(series, errors='coerce')
                prepared_cols.append(np.asarray(numeric).reshape(-1, 1))

            elif inferred in {'categorical', 'boolean'}:
                # Encode categorical
                if fit:
                    encoder = LabelEncoder()
                    # Handle NaN by converting to string
                    values = series.fillna('__MISSING__').astype(str)
                    encoded = encoder.fit_transform(values)
                    self.encoders[col] = encoder
                else:
                    if col in self.encoders:
                        values = series.fillna('__MISSING__').astype(str)
                        # Handle unseen categories
                        known_classes = set(self.encoders[col].classes_)
                        values = values.apply(
                            lambda x: x if x in known_classes else '__UNKNOWN__'
                        )
                        try:
                            encoded = self.encoders[col].transform(values)
                        except ValueError:
                            # If unknown categories, encode to max+1
                            encoded = np.zeros(len(values))
                    else:
                        continue

                prepared_cols.append(encoded.reshape(-1, 1))

        if not prepared_cols:
            return None

        # Combine all features
        X = np.hstack(prepared_cols)

        if fit:
            self.feature_names = df.columns.tolist()

        # Handle NaN values
        X = np.nan_to_num(X, nan=0.0)

        # Scale features
        if fit:
            X = self.scaler.fit_transform(X)
        else:
            X = self.scaler.transform(X)

        return X

    # noinspection PyCallingNonCallable
    def fit(self, df: pd.DataFrame):
        """
        Train the autoencoder on clean data.

        Args:
            df: Clean training DataFrame
        """
        if not PYOD_AVAILABLE:
            self.logger.warning("PyOD not available. Skipping deep learning training.")
            return

        self.logger.info("[bold cyan]Deep Learning:[/] Training autoencoder")

        # Prepare features
        X = self._prepare_features(df, fit=True)

        if X is None or X.shape[0] < 10:
            self.logger.warning("Insufficient data for deep learning training")
            return

        # Determine architecture
        n_features = X.shape[1]

        if self.hidden_neurons is None:
            # Auto-determine hidden layers based on feature count
            # Deeper, wider architecture for SaaS-grade accuracy
            if n_features <= 5:
                hidden = [16, 8, 4, 8, 16]
            elif n_features <= 20:
                hidden = [64, 32, 16, 8, 16, 32, 64]
            elif n_features <= 50:
                hidden = [128, 64, 32, 16, 32, 64, 128]
            else:
                hidden = [256, 128, 64, 32, 64, 128, 256]
            self.hidden_neurons = hidden

        self.logger.debug(f"  Features: {n_features}")
        self.logger.debug(f"  Architecture: {self.hidden_neurons}")
        self.logger.debug(f"  Training samples: {X.shape[0]}")

        self.logger.info(f"  [bold]Device:[/] {self.device.upper()}")

        try:
            autoencoder_module = importlib.import_module("pyod.models.auto_encoder")
            autoencoder_cls = getattr(autoencoder_module, "AutoEncoder", None)
            assert autoencoder_cls is not None, "PyOD AutoEncoder is unavailable"

            # Initialize autoencoder (PyOD v2 parameter names)
            self.autoencoder = cast(Any, autoencoder_cls)(
                hidden_neuron_list=self.hidden_neurons,
                epoch_num=self.epochs,
                batch_size=min(self.batch_size, X.shape[0]),
                contamination=self.contamination,
                preprocessing=False,  # Already preprocessed
                device=self.device,
                verbose=0
            )

            # Train
            self.autoencoder.fit(X)
            self.is_fitted = True

            self.logger.info("  Autoencoder trained successfully")

        except Exception as e:
            self.logger.error(f"Autoencoder training failed: {e}")
            self.is_fitted = False

    def detect_anomalies(
        self,
        df: pd.DataFrame,
        return_scores: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Detect anomalies in new data.

        Args:
            df: DataFrame to analyze
            return_scores: Whether to also return anomaly scores

        Returns:
            Boolean array of anomalies (True = anomaly)
            If return_scores=True, also returns anomaly scores
        """
        if not PYOD_AVAILABLE or not self.is_fitted:
            # Return no anomalies if not fitted
            anomalies = np.zeros(len(df), dtype=bool)
            if return_scores:
                return anomalies, np.zeros(len(df))
            return anomalies

        self.logger.info("[bold cyan]Deep Learning:[/] Detecting anomalies")

        X = self._prepare_features(df, fit=False)

        if X is None:
            anomalies = np.zeros(len(df), dtype=bool)
            if return_scores:
                return anomalies, np.zeros(len(df))
            return anomalies

        try:
            # Get predictions
            predictions = self.autoencoder.predict(X)
            scores = self.autoencoder.decision_function(X)

            # Convert to boolean (1 = anomaly)
            anomalies = predictions == 1

            anomaly_count = anomalies.sum()
            self.logger.info(f"  Detected {anomaly_count} anomalies ({anomaly_count/len(df)*100:.2f}%)")

            if return_scores:
                return anomalies, scores
            return anomalies

        except Exception as e:
            self.logger.error(f"Anomaly detection failed: {e}")
            anomalies = np.zeros(len(df), dtype=bool)
            if return_scores:
                return anomalies, np.zeros(len(df))
            return anomalies

    def flag_anomalies(
        self,
        df: pd.DataFrame,
        score_column: str = '_anomaly_score',
        flag_column: str = '_deep_anomaly'
    ) -> pd.DataFrame:
        """
        Add anomaly flags and scores to DataFrame.

        Args:
            df: DataFrame to analyze
            score_column: Name for anomaly score column
            flag_column: Name for anomaly flag column

        Returns:
            DataFrame with anomaly information added
        """
        result = df.copy()

        anomalies, scores = self.detect_anomalies(df, return_scores=True)

        result[score_column] = scores
        result[flag_column] = anomalies

        return result

    def save_model(self, filename: str = "autoencoder_model.pkl"):
        """Save the trained model to disk."""
        if not self.is_fitted:
            self.logger.warning("No fitted model to save")
            return

        model_path = self.model_dir / filename

        state = {
            'autoencoder': self.autoencoder,
            'scaler': self.scaler,
            'encoders': self.encoders,
            'hidden_neurons': self.hidden_neurons,
            'contamination': self.contamination,
            'is_fitted': self.is_fitted,
            'device': self.device
        }

        joblib.dump(state, model_path)
        self.logger.info(f"Saved deep learning model to {model_path}")

    def load_model(self, filename: str = "autoencoder_model.pkl") -> bool:
        """Load a trained model from disk."""
        model_path = self.model_dir / filename

        if not model_path.exists():
            self.logger.debug(f"No saved model found at {model_path}")
            return False

        try:
            state = joblib.load(model_path)

            self.autoencoder = state['autoencoder']
            self.scaler = state['scaler']
            self.encoders = state['encoders']
            self.hidden_neurons = state['hidden_neurons']
            self.contamination = state['contamination']
            self.is_fitted = state['is_fitted']
            self.device = state.get('device', _get_best_device())

            self.logger.info(f"Loaded deep learning model from {model_path}")
            return True

        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")
            return False


# ============================================================================
# PATTERN LEARNER (OPTIONAL ADVANCED FEATURE)
# ============================================================================
class PatternLearner:
    """
    Learn patterns from clean data for detecting corruption.
    Uses reconstruction error to identify corrupted values.
    """

    def __init__(self):
        self.logger = get_logger()
        self.column_patterns: Dict[str, Dict[str, Any]] = {}

    def learn_patterns(self, df: pd.DataFrame):
        """
        Learn normal patterns from clean data.

        Args:
            df: Clean reference DataFrame
        """
        self.logger.info("[bold cyan]Pattern Learner:[/] Learning data patterns")

        for col_idx, col in enumerate(df.columns):
            series: pd.Series = pd.Series(df.iloc[:, col_idx], copy=False)
            pattern = self._learn_column_pattern(series)
            self.column_patterns[col] = pattern

        self.logger.info(f"  Learned patterns for {len(self.column_patterns)} columns")

    def _learn_column_pattern(self, series: pd.Series) -> Dict[str, Any]:
        """Learn patterns for a single column."""
        inferred = infer_column_type(series)
        non_null = series.dropna()

        pattern = {
            'dtype': str(series.dtype),
            'inferred_type': inferred,
            'null_rate': series.isna().sum() / len(series)
        }

        if inferred == 'numeric':
            numeric = pd.Series(pd.to_numeric(non_null, errors='coerce')).dropna()
            if len(numeric) > 0:
                pattern.update({
                    'mean': numeric.mean(),
                    'std': numeric.std(),
                    'min': numeric.min(),
                    'max': numeric.max(),
                    'q1': numeric.quantile(0.25),
                    'q3': numeric.quantile(0.75)
                })

        elif inferred in {'categorical', 'text'}:
            if len(non_null) > 0:
                pattern.update({
                    'unique_values': set(non_null.astype(str).unique()[:100]),
                    'avg_length': non_null.astype(str).str.len().mean()
                })

        return pattern

    def detect_pattern_violations(
        self,
        df: pd.DataFrame
    ) -> Dict[str, List[int]]:
        """
        Detect values that violate learned patterns.

        Args:
            df: DataFrame to check

        Returns:
            Dictionary mapping column names to indices of violations
        """
        violations = {}

        for col_idx, col in enumerate(df.columns):
            if col not in self.column_patterns:
                continue

            pattern = self.column_patterns[col]
            series: pd.Series = pd.Series(df.iloc[:, col_idx], copy=False)
            col_violations = self._check_column_violations(series, pattern)

            if col_violations:
                violations[col] = col_violations

        return violations

    def _check_column_violations(
        self,
        series: pd.Series,
        pattern: Dict[str, Any]
    ) -> List[int]:
        """Check for pattern violations in a column."""
        violations = []

        if pattern['inferred_type'] == 'numeric':
            if 'min' in pattern and 'max' in pattern:
                numeric = pd.Series(pd.to_numeric(series, errors='coerce'), index=series.index)

                # Allow 50% expansion from learned range
                range_size = pattern['max'] - pattern['min']
                margin = range_size * 0.5

                lower = pattern['min'] - margin
                upper = pattern['max'] + margin

                out_of_range = (numeric < lower) | (numeric > upper)
                valid_outliers = out_of_range & numeric.notna()
                violations.extend(series[valid_outliers].index.tolist())

        return violations


def detect_deep_anomalies(
    df: pd.DataFrame,
    contamination: float = 0.05
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convenience function to detect anomalies using deep learning.

    Args:
        df: DataFrame to analyze
        contamination: Expected anomaly rate

    Returns:
        Tuple of (anomaly flags, anomaly scores)
    """
    detector = DeepAnomalyDetector(contamination=contamination)

    # Try to load pre-trained model
    if not detector.load_model():
        # Fit on current data (less ideal but functional)
        detector.fit(df)

    result = detector.detect_anomalies(df, return_scores=True)
    if isinstance(result, tuple):
        return result
    return cast(Tuple[np.ndarray, np.ndarray], (result, np.zeros(len(df))))
