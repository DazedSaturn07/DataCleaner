# CleanIq

Version: **1.1.0**

CleanIq is a local Python dataset-preparation engine with a desktop GUI, a single-file CLI, and a batch CLI. It turns supported tabular files into consistent, reviewable exports for the next stage in Power BI. The default workflow uses deterministic rules and validation; it does not train, load, or run ML/DL models.

The project automates structural checks, formatting, profiling, and review routing. It cannot establish business truth, invent missing facts, infer every locale, or make every possible file correct automatically. Ambiguous values stay visible. Define your schema and review the results before building a dashboard.

## Install and launch

Use Python 3.10 or later. The desktop GUI needs Python with Tk support (included in the standard Windows installer). Run these commands from the project root in PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe gui.py
```

For an existing virtual environment, skip its creation. No cloud credentials or model training are required for the default workflow.

In the GUI, choose files or a folder, inspect the source preview, select CSV and/or Excel, and choose a destination. Accepted/review partitions and HTML/JSON audit reports are enabled by default. Load a JSON configuration when the dataset needs explicit types, date conventions, required fields, or business keys. Settings are captured when a job starts. **Stop queued files** leaves active files to finish safely.

## Supported inputs

All three interfaces use the same supported-format list.

| Format | Extensions | Interpretation |
| --- | --- | --- |
| Delimited table | `.csv`, `.tsv`, `.txt` | Header row; encoding and separator detection; explicit overrides available |
| Excel | `.xlsx`, `.xls` | One worksheet at a time; first worksheet by default |
| Parquet | `.parquet`, `.pq` | Arrow-backed tabular input |
| Feather | `.feather`, `.ftr` | Arrow-backed tabular input |
| JSON records | `.json` | Array of objects, one object, or a `data` / `records` / `rows` array |
| JSON Lines | `.jsonl`, `.ndjson` | One object per nonempty line |
| XES event log | `.xes`, `.xes.gz` | One row per event; case attributes and trace/event order retained |

Nested JSON objects become dotted columns. Arrays and nested Parquet/Feather cells become structured text instead of multiplying rows. XES case attributes are prefixed `case:` before header normalization. Global trace/event defaults are inherited; nested XES attributes remain structured text. Empty XES traces have no event rows. DTD/entity declarations are rejected.

A ragged CSV keeps extra fields in `recovered_field_*` columns and pads missing fields. Those extras need schema review. Broken quoting or an unsupported structure fails with a diagnostic rather than silently discarding records. Pickle and HDF are outside the supported interchange formats; convert them with a trusted producer first. Excel input cannot recover digits already rounded or zeros already discarded by the source workbook.

## Run from the command line

```powershell
# Deterministic preparation; CSV, accepted/review partitions, audit reports
.venv\Scripts\python.exe run_cleaner.py data\raw\orders.csv

# Excel + CSV, selected worksheet and a chosen destination
.venv\Scripts\python.exe run_cleaner.py orders.xlsx --sheet Sales --format both --output-dir reports\orders

# Parquet and XES use the same pipeline
.venv\Scripts\python.exe run_cleaner.py events.xes.gz
.venv\Scripts\python.exe run_cleaner.py sales.parquet --config schema.json

# Keep only the full table and manifest; omit separate partitions and reports
.venv\Scripts\python.exe run_cleaner.py orders.csv --single-output --no-report

# Exact duplicate removal is an explicit decision
.venv\Scripts\python.exe run_cleaner.py orders.csv --deduplicate

# Batch preparation; two processes by default
.venv\Scripts\python.exe batch_cleaner.py data\raw --workers 2 --with-reports

# Profile-only batch: writes a summary, without cleaned data exports
.venv\Scripts\python.exe batch_cleaner.py data\raw --stats-only
```

Use `--help` on each entry point for all options. Folder scanning excludes the project Archive and the selected output directory. Keep input and output folders separate. The GUI runs at most two files concurrently, or one when a trained anomaly model is enabled.

## Cleaning decisions

By default, CleanIq trims surrounding whitespace, removes ASCII control noise, normalizes repeated spaces and configured null markers, removes fully empty rows/columns, normalizes headers to unique Unicode names, converts complete numeric/boolean columns, and formats unambiguous dates. It preserves row order, identifiers, leading-zero strings, invalid contact values, mixed numeric tokens, missing values, and duplicate business records.

The default null markers are empty text, `null`, `none`, `nan`, and `n/a` (case-insensitive). `NA`, `unknown`, and `-` remain literal values. Change the marker list for your domain. Repeated-space normalization and Unicode repair can matter for free text; review their audit entries or disable affected operations when exact text fidelity is required.

Dates such as `03/04/2024` need a day/month convention. Two-digit years need an explicit date format. A four-digit year stays a number. Arbitrary OCR repairs such as `4o8` → `408`, movie-specific column aliases, country-name guesses, and automatic century shifts are not applied. Mixed currencies keep their symbols unless you explicitly request their removal. Percentage conversion applies only to a column wholly composed of percentage tokens. Exact duplicates are removed only when enabled.

Packed-column recovery uses a packed header in the column label. Splitting ordinary text columns or promoting a first data row to headers requires explicit configuration (`split_packed_columns` / `promote_packed_header`). Review the recovered schema, especially when text contains delimiters.

## Explicit schema and locale

Create a local `schema.json` and pass `--config schema.json`, or load it in the GUI:

```json
{
  "load": {"delimiter": ";", "encoding": "utf-8"},
  "rules": {
    "column_types": {
      "customer_id": "text",
      "amount": {"type": "numeric", "decimal_separator": ",", "thousands_separator": "."},
      "order_date": {"type": "datetime", "dayfirst": true},
      "legacy_date": {"type": "date", "format": "%d/%m/%y"}
    },
    "null_markers": ["", "null", "n/a"],
    "remove_duplicates": false
  },
  "export": {
    "required_columns": ["customer_id", "amount", "order_date"],
    "key_columns": ["customer_id", "order_date"]
  },
  "sort_by": ["order_date"],
  "derive_date_parts": ["order_date"]
}
```

Use the normalized column names. Supported declared types are `text`, `id`, `numeric`, `integer`, `boolean`, `date`, and `datetime`. Identifier fields remain text. Explicit numeric conversion retains invalid tokens for review; it does not replace them with guessed values. Date-part derivation adds `_date`, `_time`, `_year`, `_month`, and `_day` columns while keeping the timestamp, and requires a fully parsed datetime column. Sorting and derived columns are optional and never overwrite existing columns.

Missing required columns fail export. Missing required values, invalid declared types, duplicate configured business keys, recovered extra fields, and validation warnings go to review. The generic profile also routes unresolved values in recognized structured fields. Customize required fields and keys to match the actual table grain.

## Outputs and Power BI handoff

Each run gets a unique output name. Existing named outputs are not overwritten. Default CSV output includes:

- `*_cleaned_*.csv`: the complete cleaned table, including retained uncertain values.
- `*_accepted.csv`: rows passing the configured checks.
- `*_review.csv`: rows needing inspection, with review reasons.
- `*_powerbi.json`: row reconciliation, column types, null counts, output paths, and Power Query import notes.
- `*_report.html`, `*_report.json`, `*_report.txt`: profiling, applied/suggested actions, ingestion diagnostics, and pipeline checks (unless reports are disabled).

Excel output is optional. Text cells remain text rather than formulas. Timezone-aware timestamps are exported as ISO strings retaining their offsets. Use CSV when the table exceeds Excel's 1,048,575 data rows or 16,384 columns. High-precision numeric text is retained rather than rounded during automatic conversion.

1. Read the audit report and review file. Reconcile input rows with intentionally removed empty rows/explicit duplicates and with accepted + review counts. The accepted partition is not a guarantee of business correctness.
2. Resolve uncertain values using domain knowledge, configure types/locales, and rerun from the unchanged source file.
3. In Power BI Desktop, use **Get data → Text/CSV** (or Excel). Check the encoding and delimiter.
4. In Power Query, set identifier columns to **Text**, apply declared types with the appropriate locale, and decide how to handle timezone offsets. CSV itself has no type metadata.
5. Reconcile row counts and totals, define relationships and measures, and then build the dashboard. A quality score is a heuristic, not certification.

Microsoft's [Power BI data-type guidance](https://learn.microsoft.com/en-us/power-bi/connect-data/desktop-data-types) explains number precision and timezone handling. The [XES standard](https://www.xes-standard.org/_media/xes%3Axesstandarddefinition-1.2.pdf) defines trace/event attributes.

## Optional ML and anomaly models

Install these only if you need the optional features:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-ml.txt
```

`--ml` enables statistical outlier detection. `--impute` explicitly enables statistical estimates for missing values; estimated rows are sent to review. Identifiers, free text, and dates are not automatically imputed. Outliers are flagged, retained, and routed to review.

`--dl` uses a matching trained anomaly model. It does not train on the incoming dirty dataset by default. Missing/incompatible models or inference failures stop that explicitly requested model workflow. Models are local artifacts; load only artifacts you trust.

Training reads clean reference tables from `data/training/` (recursively), applies the same default rules as the cleaner, and groups tables by schema. For each schema it saves:

- `models/classical/classical_state_<schema>.pkl`: imputation strategy and reference fill value per column (used by `--impute`).
- `models/deep_learning/autoencoder_model_<schema>.pkl`: an autoencoder whose reconstruction error flags unusual rows for review (used by `--dl`).
- `models/training_manifest.json`: the trained schemas, their columns, row counts and source files.

A schema is the set of normalized column names after cleaning; dtypes are not part of it, so a dirty file with invalid tokens still matches the model trained on its clean counterpart. Start with a small run, then scale up:

```powershell
.venv\Scripts\python.exe train_models.py --max-files 5 --max-rows 10000 --max-rows-per-schema 20000 --epochs 20
.venv\Scripts\python.exe train_models.py                     # all files, 100,000 rows per schema, 100 epochs
.venv\Scripts\python.exe run_cleaner.py orders.csv --dl --impute
```

`--max-rows-per-schema 0` removes the cap (all rows are held in memory). Files whose schema is already full are skipped without loading their rows. `--synthetic` also writes one dirty sample per schema to `data/synthetic_dirty/` for testing the cleaner. Models from earlier versions use another schema key and file format; delete them and retrain. Evaluate model flags on reviewed data before relying on them.

## Development and current verification

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m pytest
ruff check .
ruff format --check .
```

The default test suite excludes optional model/training files. To deliberately run those later, install ML requirements and use `python -m pytest --run-model-tests`.

This is an in-memory cleaner: chunked CSV loading still assembles the complete table, and Feather/JSON may load the entire file. No universal file-size or timing guarantee is claimed.

## Repository layout

```text
CleanIq/
  gui.py                    Desktop workspace
  run_cleaner.py            Single-file CLI
  batch_cleaner.py          Batch CLI and summary
  train_models.py           Explicit optional training
  src/                      Loaders, conservative parsers, rules, profiling,
                            validation, exports, reports and optional models
  tests/                    Deterministic and optional model regressions
  Archive/                  Ignored local history, caches and audit artifacts
  requirements*.txt         Core, development and optional ML dependencies
  pyproject.toml            Packaging, test discovery and formatting
  README.md                 Main documentation
```

`data/` and `models/` stay in their original locations. New runs recreate `reports/` and `logs/` as needed. The virtual environment and agent instructions remain in place.

`Archive/` contains old IDE settings, root/source/test bytecode caches, temporary test folders, the previous `scratch/` audit and recovery material, historical logs/reports, and Graphify outputs. The cleaning code and tests remain active outside it. The organization manifest records original and archived paths, preservation hashes, and verification. Restore an archived item to its original path only when you need that history or setting.

Pytest and Ruff store verification artifacts under `Archive/verification/`; test collection, format checks, Graphify indexing, and automatic dataset discovery exclude archived content. Explicitly selecting an individual archived file is still possible. The archived Graphify map is an audit snapshot, not an application dependency; a future Graphify refresh may generate a new root `graphify-out/` folder.

The entire Archive is ignored in Git. Other Markdown files are ignored except this root README; already tracked files must be removed from Git's index or deleted before a subsequent commit. Review `git status` and `git diff`, then use `git add -A` for your next commit. The v1.1.0 release includes the source, tests, dependency lists, configuration, and this README; local archives and private/generated files are excluded.
