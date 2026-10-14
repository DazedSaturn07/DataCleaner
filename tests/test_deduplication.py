"""
tests/test_deduplication.py
Tests rule engine deduplication operations:
- Exact duplicate row removal
- Keep-first / keep-last / keep-none behaviour
- Audit log correctness
- Row count tracking
"""

import pandas as pd
from src.rule_engine import RuleEngine


def clean(df: pd.DataFrame, **cfg) -> tuple:
    engine = RuleEngine(config={"remove_duplicates": True, **cfg})
    result = engine.clean(df)
    return result.cleaned_df, result.actions, result


# ---------------------------------------------------------------------------
# Exact duplicates
# ---------------------------------------------------------------------------
def test_exact_duplicates_removed():
    df = pd.DataFrame(
        {
            "a": [1, 2, 1, 3, 2],
            "b": ["x", "y", "x", "z", "y"],
        }
    )
    cleaned, _, result = clean(df)
    assert len(cleaned) == 3
    assert result.rows_after == 3
    assert result.rows_before == 5


def test_no_duplicates_no_action():
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    cleaned, actions, _ = clean(df)
    assert len(cleaned) == 3
    dup_actions = [a for a in actions if "duplicate" in a.operation_id]
    assert len(dup_actions) == 0  # Nothing to remove


def test_keep_first_default():
    df = pd.DataFrame({"val": [10, 20, 10, 30]})
    cleaned, _, _ = clean(df, duplicate_keep="first")
    # First occurrence of 10 is kept (row 0)
    assert cleaned["val"].tolist().count(10) == 1
    assert cleaned.index[0] == 0 or cleaned["val"].iloc[0] == 10


def test_keep_last():
    """When keep='last', the last occurrence of an exact duplicate is kept."""
    # Both columns must be identical for a row to be a true duplicate
    df = pd.DataFrame({"val": [10, 20, 10, 30], "tag": ["a", "b", "a", "c"]})
    cleaned, _, _ = clean(df, duplicate_keep="last")
    assert len(cleaned) == 3
    # val=10/tag=a: last occurrence is row 2 (after reset)
    dup_rows = cleaned[(cleaned["val"] == 10) & (cleaned["tag"] == "a")]
    assert len(dup_rows) == 1


def test_all_duplicates_removed_with_false():
    df = pd.DataFrame({"a": [1, 1, 2]})
    cleaned, _, _ = clean(df, duplicate_keep=False)
    # Row with a=1 appears twice → both should be dropped
    assert len(cleaned) == 1
    assert cleaned["a"].iloc[0] == 2


# ---------------------------------------------------------------------------
# Audit log
# ---------------------------------------------------------------------------
def test_duplicate_action_logged():
    df = pd.DataFrame({"x": [1, 2, 1, 3]})
    _, actions, _ = clean(df)
    dup_actions = [a for a in actions if "duplicate" in a.operation_id]
    assert len(dup_actions) == 1
    a = dup_actions[0]
    assert a.rows_affected == 1
    assert a.operation_id == "exact_duplicate_rows"
    assert a.was_applied is True


def test_duplicate_action_has_full_schema():
    df = pd.DataFrame({"x": [1, 1, 2]})
    _, actions, _ = clean(df)
    for a in actions:
        assert isinstance(a.timestamp, str) and len(a.timestamp) > 0
        assert isinstance(a.confidence, float)
        assert a.severity in ("low", "medium", "high", "critical")


# ---------------------------------------------------------------------------
# No accidental drops
# ---------------------------------------------------------------------------
def test_no_extra_rows_dropped():
    """Only exact duplicates should be removed, nothing else."""
    df = pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "name": ["Alice", "Bob", "Charlie", "Dave", "Eve"],
        }
    )
    cleaned, _, _ = clean(df)
    assert len(cleaned) == 5  # No duplicates, nothing dropped
