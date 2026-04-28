# CleanIq Project Structure & Usage Guide

This document explains what each file in the `src` directory does, how the project is run, and provides an explanation for the long model training times you're experiencing.

## 1. What does each Python file in the `src` folder do?

The `src` directory contains modular components for different stages of the data sanitization pipeline. They run sequentially.

- **`profiler.py`**: Reads your initial raw dataset and builds a structural profile. It infers what type of data each column contains (dates, numbers, strings), counts missing values, and establishes a baseline fingerprint for the data.
- **`rule_engine.py`**: The deterministic "hardcoded" cleaning stage. It strips whitespaces, deduplicates rows, standardizes text casing, and formats specific patterns (like phone numbers, emails).
- **`classical_ml.py`**: The statistical Machine Learning layer (using Scikit-Learn). Once the data is structurally parsed, this file calculates standard deviations, skewness, and uses logical rules to safely impute (fill in) missing values using means, medians, or modes depending on the data shape.
- **`deep_learning.py`**: The Neural Network layer (using PyOD Autoencoders). It converts the heavily cleaned data into numeric vectors and feeds it into an Autoencoder. If the Autoencoder can't perfectly reconstruct a row, that row is flagged as a highly non-obvious, multivariate mathematical anomaly.
- **`cleaner.py`**: The orchestrator. It ties the above modules together sequentially: `profiler -> rule_engine -> classical_ml -> deep_learning`.
- **`trainer.py`**: Used heavily during the setup phase. It recursively scans your hard drive for clean reference data, intentionally corrupts it (Synthetic Dirty Generator) to teach the models what bad data looks like, and trains the Autoencoders and statistical schemas.
- **`reporter.py`**: Converts the output mask arrays and cleaned DataFrames into robust professional HTML/XLSX/CSV reports. It colors cells dynamically based on the Neural Net's feedback.
- **`validator.py`**: Performs health checks throughout the cleaning cycle to guarantee no data has been completely truncated, types match targets, and no structural bounds are broken.
- **`utils.py`**: Basic helper functions. Contains things like file loading (`load_dataset`), MD5 schema hashing, dictionary tools, and logging initializations.

## 2. How the Project Will Run

There are two major stages for this project:

### Phase A: Training (The setup phase)
You compile all your known, "good" master datasets into the `data/training/` directory.
You then run `python train_models.py`. The project will scan your data, generate "fake" dirty data to practice on, and build `.pkl` (pickle) model files in the `models/` directory for classical algorithms and deep neural nets.

### Phase B: Inference (Running the cleaner on daily raw files)
Once trained, you bring in new, messy data into `data/raw/`.
You run the cleaner: `python run_cleaner.py my_messy_file.xlsx`.
The orchestrator (`cleaner.py`) runs it through all loaded `.pkl` models and rules, exporting the perfectly fixed and flagged data to `reports/`.

---

## 3. Explanation of your `train_models.py` 8+ Hour Run

You are experiencing a very long run because of how memory-bound Python is when recursively parsing Excel files. Here is what is happening:

**What is going on?**
You started the SaaS-Grade pipeline without any limits. The log states: `Max rows per file: All`.
The `trainer.py` is finding **650 files**, representing over **35 Gigabytes** of raw `.xlsx` data.
Because you allowed it to scan without limits, pandas is busy deserializing huge chunks of Excel structures, storing million-row hashes for each sub-schema, generating tens of thousands of corrupted permutations for each, and loading massive transaction datasets (parts 1 through 168+).

Excel (`openpyxl`) is infamously slow in Python compared to CSVs. Furthermore, it is generating **Synthetic Dirty Corruptions** on this data (e.g., 88,399 applied corruptions just on one small master copy).

**How much time will it take and what will be done next?**
As shown at the bottom of your terminal: `⠸ Processing 650 training files... ━━━━━━━━━━━━━━━━━━━╺━━━━━━━━━━━━━━━━━━━━ 48%`.
It is approximately half done. If 8 hours has passed, it could take another 8-10 hours just to finish loading the remaining 325 files, creating synthetic errors, and caching schemas. Once loading finishes, it will then start mathematically training the Scikit-Learn inputs and Neural Autoencoders, which will take additional time.

### **The Solution to Fix This Quickly:**
You do **not** need to scan 35GB of identical schema data to train the models effectively.

1. **Stop the current run** by pressing `Ctrl + C` in your terminal.
2. Run the command using the available cap arguments heavily reducing memory overhead:

   ```bash
   python train_models.py --max-files 50 --max-rows 100000 --max-rows-per-schema 100000
   ```
   *Explanation of flags:*
   - `--max-rows 100000`: Will stop loading a specific file when it reaches 100,000 rows.
   - `--max-files 50`: Will only scan up to 50 files (preventing it from getting stuck on 650 parts of the same transaction split).
   - If generating synthetic bad data adds massive overhead to 35GB, you can optionally append `--no-synthetic`.

