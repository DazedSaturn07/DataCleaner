"""Keep optional model tests separate from deterministic data-preparation checks."""

from pathlib import Path
import pytest

MODEL_FILES = {
    "test_deep_learning_pipeline.py",
    "test_training_regressions.py",
    "test_synthetic_generator.py",
    "test_missing_value_strategies.py",
    "test_validator_safety.py",
}


def pytest_addoption(parser):
    parser.addoption(
        "--run-model-tests",
        action="store_true",
        default=False,
        help="Include optional ML/DL tests; may fit models",
    )


def pytest_ignore_collect(collection_path, config):
    return Path(collection_path).name in MODEL_FILES and not config.getoption(
        "--run-model-tests"
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-model-tests"):
        return
    for item in items:
        if item.name in {
            "test_smart_imputer_fit_missing_preserves_loaded_strategy",
            "test_classical_cleaner_reuses_loaded_strategies",
        }:
            item.add_marker(
                pytest.mark.skip(
                    reason="Optional model test; pass --run-model-tests to enable"
                )
            )
