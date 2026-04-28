<div align="center">
  <h1>📚 CleanIq Professional Documentation</h1>
  <p>Technical Reference & API Implementation Details</p>
</div>

---

## 🛠️ Core Module Class Reference

The CleanIq pipeline aggressively modularizes discrete stages of cleaning. Each layer passes data securely as a `pandas.DataFrame` copy, generating detailed context logs appended continuously until reaching the `reporter.py` engine.

```mermaid
classDiagram
    %% Base Objects
    class DataCleaner {
        <<Orchestrator>>
        +run(DataFrame)
        +orchestrate_pipeline()
    }

    class Profiler {
        +evaluate_memory(df)
        +determine_cardinality(df)
        +dict profile
    }

    class RuleEngine {
        +deduplicate(df)
        +standardize_casing(df)
        +strip_whitespace(df)
    }

    class ClassicalMLCleaner {
        +SmartImputer imputer
        +ColumnImportanceScorer scorer
        +OutlierDetector outlier
        +process(df)
    }

    class DeepAnomalyDetector {
        +autoencoder
        +fit(df)
        +predict_anomalies(df)
    }

    %% Relationships
    DataCleaner --> Profiler : Initial Scan
    DataCleaner --> RuleEngine : Format
    DataCleaner --> ClassicalMLCleaner : Impute & Math
    DataCleaner --> DeepAnomalyDetector : Multivariate Validation
```

---

## 1. `src/utils.py` (The Engine Fuel)
Manages file I/O intelligently, solving large-file parsing blocks and automatically scaling numeric architectures.

**Key Snippet: Robust Extension Handling**
```python
def load_dataset(file_path, use_chunks=False, max_rows=None):
    """
    Detects unknown character encodings safely (e.g. windows-1252) using chardet.
    Utilizes chunk-processing logic to read massive unstructured >2GB `.csv` files.
    """
    extension = file_info['extension']
    if extension == '.parquet':
        # Instantiating high-performance binary formats
        return pq.ParquetFile(file_path).read_pandas()
    elif extension == '.csv' and file_info['is_large']:
        # Chunked generator logic to avoid MemoryError crashes
        return pd.read_csv(file_path, chunksize=CHUNK_SIZE)
```

---

## 2. `src/classical_ml.py` (Decision Logic)
Avoids hardcoded rules by analyzing the real variances of users' datasets. It utilizes Interquartile Ranges (IQR) combined with `IsolationForest` (Scikit-Learn).

**Architecture:**
- **`ColumnImportanceScorer`**: Algorithms grade columns dynamically (0-100 score). A score < 30 indicates it is mathematically safe to drop.
- **`SmartImputer`**: Never brutally zeroes out missing integers. Determines `.skew()` dynamically to apply the math mathematically proven to represent the dataset accurately without destroying standard deviations.
- **`OutlierDetector`**: Flags elements algebraically > 3 standard deviations out of variance.

---

## 3. `src/deep_learning.py` (Intelligent Autoencoders)
Standard Z-scores and ML break when facing *Multivariate Analysis*. An Autoencoder learns abstract dimensional relationships out of thousands of combinations simultaneously.

**Key Architecture: `PyOD AutoEncoder`**
```python
# Pseudocode implementation structure from the source `deep_learning.py`
class DeepAnomalyDetector:
    def fit(self, df):
        # 1. Numerically Scaled Dense Input
        X_scaled = StandardScaler().fit_transform(df.select_dtypes(np.number))

        # 2. PyOD Multi-Layer Perceptron Bottleneck Autoencoder
        self.model = AutoEncoder(
            hidden_neurons=[64, 32, 32, 64],
            contamination=0.05,
            epochs=50,
            batch_size=32
        )
        self.model.fit(X_scaled)
```
### Why use Deep Learning here?
If `Income = $50,000` is statistically normal, and `Age = 14` is statistically normal across a database—but the neural network has never seen an `Age=14` node activating alongside an `Income=$50,000` weight. It fails to *reconstruct* the array efficiently, triggering thousands of reconstruction errors, accurately highlighting the anomaly to a human review board.

---

## 4. `src/trainer.py` (System Memory & Corruptor)
Iterates completely unattended. Recursively scans every folder globally under `./data/training/`.

### The `SyntheticDirtyGenerator`
To test its own validation, the engine optionally creates a **SaaS-grade** dirty variant of clean inputs directly before training the models:
- **`_inject_typos(df, 0.05)`**: Swaps literal string characters (`admin` -> `adnim`).
- **`_inject_encoding_artifacts(df)`**: Forces Mojibake encodings into `utf-8`.
- **`_inject_whitespace_variants()`**: Mixes `\xa0` and `\t` randomly.

---

## 5. Exports format (`utils.py -> save_dataset()`)
We don't just dump unreadable `.csv` files. Using `openpyxl`, `save_dataset()` completely re-evaluates the mathematical type to inject explicit Excel stylings globally matching the dataset.

* `Alt+H+O+I` dynamically runs behind the scenes matching exact string constraints.
* Headers are frozen `('A2')` with complete bold formatting boundaries applying explicit date values to raw numerals.
* The output is completely production-ready.
