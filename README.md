# 🧹 Hybrid Intelligent Dataset Cleaner

A local, intelligent dataset cleaning system that uses a hybrid approach combining **rule-based engineering**, **classical machine learning**, and **deep learning** to safely clean and prepare your data.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Local](https://img.shields.io/badge/Execution-100%25%20Local-orange.svg)

## ✨ Features

- **🔒 100% Local Execution** - No cloud dependencies, your data never leaves your machine
- **🧠 Hybrid Intelligence** - Combines rules, ML, and deep learning for best results
- **📊 Safe Data Cleaning** - Follows "Formatting > Fixing > Imputing > Dropping" philosophy
- **📝 Explainable Actions** - Every change is documented in human-readable reports
- **💾 Multiple Outputs** - Generates cleaned CSV, Excel, and detailed HTML reports
- **🎯 Conservative Approach** - Preserves data wherever possible, dropping is last resort

## 🏗️ Architecture

```
User Dataset
     ↓
┌─────────────────┐
│  Data Profiler  │ ─→ Statistical analysis & quality scoring
└─────────────────┘
     ↓
┌─────────────────┐
│  Rule Engine    │ ─→ Formatting fixes, duplicates, whitespace
└─────────────────┘
     ↓
┌─────────────────┐
│  Classical ML   │ ─→ Smart imputation, column importance
└─────────────────┘
     ↓
┌─────────────────┐
│  Deep Learning  │ ─→ Autoencoder-based anomaly detection
└─────────────────┘
     ↓
┌─────────────────┐
│  Final Output   │ ─→ Cleaned CSV, Excel, HTML Report
└─────────────────┘
```

## 🚀 Quick Start

### Installation

```bash
# Clone/download the project
cd hybrid-data-cleaner

# Install dependencies
pip install -r requirements.txt
```

### Training (Optional but Recommended)

```bash
# Train models on clean reference data
python train_models.py
```

This will:
- Load clean datasets from `data/training/`
- Generate synthetic dirty data for training
- Train ML models for imputation strategies
- Train autoencoder for anomaly detection

### Cleaning Your Data

```bash
# Clean a CSV file
python run_cleaner.py your_data.csv

# Clean an Excel file
python run_cleaner.py your_data.xlsx

# Specify output name
python run_cleaner.py data.csv --output-name my_cleaned_data
```

## 📁 Project Structure

```
hybrid-data-cleaner/
├── data/
│   ├── raw/                    # Place input files here
│   ├── training/               # Clean reference datasets for training
│   ├── synthetic_dirty/        # Auto-generated dirty data
│   └── clean_reference/        # Ground truth datasets
├── models/
│   ├── classical/              # Saved sklearn models
│   └── deep_learning/          # Saved autoencoder models
├── reports/                    # Generated cleaning reports
├── logs/                       # Execution logs
├── src/
│   ├── profiler.py             # Data profiling & statistics
│   ├── rule_engine.py          # Rule-based cleaning
│   ├── classical_ml.py         # Scikit-learn ML models
│   ├── deep_learning.py        # PyOD autoencoder models
│   ├── cleaner.py              # Main cleaning orchestrator
│   ├── trainer.py              # Model training pipeline
│   ├── reporter.py             # Report generation
│   └── utils.py                # Utilities & logging
├── run_cleaner.py              # Main entry point
├── train_models.py             # Training entry point
├── requirements.txt
└── README.md
```

## 🔧 What It Cleans

### Rule-Based Cleaning
- ✅ Remove empty rows and columns
- ✅ Strip whitespace from text
- ✅ Fix empty strings (convert to null)
- ✅ Remove duplicate rows
- ✅ Standardize date formats
- ✅ Coerce data types (text → numeric, etc.)
- ✅ Clean column names

### ML-Based Processing
- ✅ Score column importance
- ✅ Smart imputation (mean/median/mode based on distribution)
- ✅ Outlier detection (IQR + Isolation Forest)

### Deep Learning
- ✅ Autoencoder-based anomaly detection
- ✅ Pattern learning from clean data
- ✅ Reconstruction error for corruption detection

## 📊 Output

After cleaning, you'll receive:

1. **Cleaned CSV** - `filename_cleaned_TIMESTAMP.csv`
2. **Cleaned Excel** - `filename_cleaned_TIMESTAMP.xlsx`
3. **HTML Report** - Beautiful, interactive cleaning report
4. **TXT Report** - Plain text version for quick reference

### Sample Report Contents

- Original vs Cleaned dataset comparison
- Data quality score (0-100)
- List of all actions performed
- Before/After samples for each action
- **Data Safety Confirmation** - "No useful user information was deleted"

## ⚙️ Configuration

### Command Line Options

```bash
python run_cleaner.py input.csv [OPTIONS]

Options:
  -o, --output-name    Base name for output files
  --output-dir         Directory for output files
  --no-rules           Disable rule-based cleaning
  --no-ml              Disable classical ML processing
  --no-dl              Disable deep learning processing
  --no-report          Disable report generation
  -v, --verbose        Enable verbose logging
```

## 🛡️ Data Safety Principles

This cleaner follows strict data safety principles:

1. **Formatting > Fixing > Imputing > Dropping**
2. **Never blindly delete columns**
3. **Preserve semantic meaning**
4. **Every action is explainable**
5. **User data integrity > automation confidence**

## 🔬 Technology Stack

| Component | Technology | Purpose |
|-----------|------------|---------|
| Data Processing | Pandas, NumPy | Core data manipulation |
| Classical ML | Scikit-learn | Imputation, outlier detection |
| Deep Learning | PyOD | Autoencoder anomaly detection |
| Console UI | Rich | Beautiful terminal output |
| Reports | Jinja2 | HTML report generation |

## 📈 Performance

- Handles datasets up to ~1M rows
- Memory-efficient chunked processing
- Deterministic, reproducible outputs
- Completes cleaning in under 1 minute for medium datasets

## 🤝 Contributing

Contributions are welcome! Please feel free to submit issues and pull requests.

## 📄 License

MIT License - feel free to use for personal or commercial purposes.

---

**Built with ❤️ for data quality**
