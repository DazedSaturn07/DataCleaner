<div align="center">
  <h1>🔄 CleanIq: Hybrid Intelligent Dataset Cleaner</h1>
  <h3>Complete Workflow & Architecture</h3>

  ![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=white)
  ![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
  ![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
  ![TensorFlow](https://img.shields.io/badge/PyOD-FF6F00?style=for-the-badge)
  ![License](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)
</div>

---

## 🏗️ High-Level Processing Architecture

The **Hybrid Intelligent Dataset Cleaner** sequentially pipes messy tabular data through deterministic logic, classical statistical boundaries, and deep neural autoencoders to guarantee data integrity.

```mermaid
graph TD
    A([Raw Dirty Data]) -->|Read & Profile| B(⚙️ Base Rule Engine)

    subgraph Phase 1: Structural Cleanup
    B -->|Strip Whitespace| C[Null Propagation]
    C -->|Deduplication| D[Format Standardization]
    end

    subgraph Phase 2: Classical ML (Scikit-Learn)
    D -->|Missing Value Math| E(🧮 Smart Imputer)
    E -->|IQR + Isolation Forest| F[Statistical Outlier Flagging]
    end

    subgraph Phase 3: Deep Learning (PyOD)
    F -->|Encoding & Scaling| G(🧠 Autoencoder Network)
    G -->|Reconstruction Error > 95%| H[Multivariate Anomaly Identification]
    end

    H -->|Final Type Validation| I((🔍 Data Reporter))
    I -->|HTML + TXT| J[/Clean CSV & Excel Reports/]

    classDef source fill:#f9f,stroke:#333,stroke-width:2px;
    classDef engine fill:#e1f5fe,stroke:#0288d1,stroke-width:2px;
    classDef output fill:#e8f5e9,stroke:#388e3c,stroke-width:2px;

    class A source;
    class B,E,G engine;
    class J output;
```

---

## 🎓 The Training Lifecycle

Before the system can accurately detect deep anomalies, it maps out the mathematical distributions of clean reference sets grouped by structural schemas.

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Trainer (`train_models.py`)
    participant Synthetic (`dirty_generator`)
    participant ClassicalML (`imputer/scorer`)
    participant DeepNet (`autoencoder`)

    User->>Trainer: Trigger Subfolder Scanning
    activate Trainer
    Trainer->>Trainer: Discovers Datasets & MD5 Schema Hash

    rect rgb(238, 238, 238)
    Note over Trainer, Synthetic: Synthetic Data Injection
    Trainer->>Synthetic: Request Corruptions
    Synthetic-->>Trainer: Returns Dirty Variant (-15% Typos)
    end

    Trainer->>ClassicalML: Compute .skew(), .mode(), .mean()
    activate ClassicalML
    ClassicalML-->>Trainer: Serialized .pkl (Ruleset)
    deactivate ClassicalML

    Trainer->>DeepNet: Train Dense Hidden Layers
    activate DeepNet
    DeepNet-->>Trainer: Optimal Weights (Reconstruction Error threshold)
    deactivate DeepNet

    Trainer-->>User: ✅ Training Complete (models/ saved)
    deactivate Trainer
```

---

## 📊 The "Fix > Impute > Flag" Philosophy

### 1. Deterministic Fixes (Rule Engine)
Not everything needs machine learning. CleanIq instantly resolves:
- Empty trailing spaces inside strings (`" Apple " -> "Apple"`)
- Empty placeholders converted properly to memory-safe `NaN`
- De-duplication of precisely identical rows.

### 2. Intelligent Strategy Engine (Classical ML)
```python
# 💡 Professional Implementation of the Smart Imputer Logic
def _determine_strategy(self, series: pd.Series) -> str:
    """Calculates skewness mathematically to assign imputation mode."""
    if infer_column_type(series) == 'numeric':
        skewness = abs(pd.to_numeric(series.dropna()).skew())
        # Heavy skew dictates Median to aggressively resist extreme outliers
        return 'median' if skewness > 1.0 else 'mean'
    return 'mode'
```

### 3. Reconstruction Anomaly Detection (Deep Learning)
Autoencoders act as compression algorithms. If an autoencoder expects standard business logic (e.g., `Job=Junior`, `Salary=50k`), feeding it an anomaly like `[Job=Junior, Salary=900M]` causes the decoder to blow up algebraically. This massive **Reconstruction Error** flags the row for human review.

```mermaid
pie title Average Corruption Detection Success
    "Rule Engine (Whitespace/Dupes)" : 45
    "Classical ML (Nulls/Math Outliers)" : 35
    "Deep Algorithms (Complex Anomalies)" : 20
```

---

## 🚀 Execution Flow Matrix

| Stage | Speed | Complexity | Core Technology | Output |
|-------|-------|------------|-----------------|--------|
| **1. Profiling** | ⚡ Fast | Low | Pandas + Typing | Dictionary limits / Constraints |
| **2. Rule Engine** | ⚡ Fast | Low | Pandas Vectorization | Deduplicated, Cleaned Strings |
| **3. Machine Lrn** | 🟡 Med | Medium | Scikit-Learn | Imputed records + Isolation flags |
| **4. Deep NNs** | 🐢 Slow | High | PyOD / Neural Networks | Complex Multivariate Boolean Mask |
| **5. Exporter** | ⚡ Fast | Low | Jinja2 + OpenPyxl | Stylized `.xlsx`, Interactive `.html` |
