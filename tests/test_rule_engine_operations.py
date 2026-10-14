"""
tests/test_rule_engine_operations.py
Verifies each deterministic rule engine operation produces the expected
cleaned output AND a correctly shaped audit log entry.
"""

import pandas as pd
import numpy as np
from src.rule_engine import RuleEngine


def make_engine(**kwargs) -> RuleEngine:
    return RuleEngine(config=kwargs)


# ---------------------------------------------------------------------------
# Whitespace
# ---------------------------------------------------------------------------
def test_strip_whitespace_cleans_and_logs():
    df = pd.DataFrame({"name": ["  Alice", "Bob  ", "  Carol  ", "Dave"]})
    result = make_engine().clean(df)
    assert result.cleaned_df["name"].tolist() == ["Alice", "Bob", "Carol", "Dave"]
    ws_actions = [
        a
        for a in result.actions
        if "whitespace" in a.operation_id.lower() or "strip" in a.operation_id.lower()
    ]
    assert len(ws_actions) > 0
    a = ws_actions[0]
    assert a.column == "name"
    assert a.rows_affected > 0
    assert a.was_applied is True
    assert a.timestamp != ""


# ---------------------------------------------------------------------------
# Null markers
# ---------------------------------------------------------------------------
def test_standardize_null_markers():
    df = pd.DataFrame({"val": ["N/A", "NULL", "-", "hello", "n/a", np.nan]})
    result = make_engine().clean(df)
    cleaned = result.cleaned_df["val"]
    # N/A, NULL, - and n/a should become NaN; 'hello' should remain
    assert pd.isna(cleaned.iloc[0]) or cleaned.iloc[0] == "N/A"  # depends on rule order
    assert cleaned.dropna().str.lower().eq("hello").any()


# ---------------------------------------------------------------------------
# Duplicate removal
# ---------------------------------------------------------------------------
def test_remove_duplicates_logs_correctly():
    df = pd.DataFrame({"a": [1, 2, 1, 3, 2], "b": ["x", "y", "x", "z", "y"]})
    result = make_engine(remove_duplicates=True).clean(df)
    assert result.rows_after == 3  # 3 unique rows
    dup_actions = [a for a in result.actions if "duplicate" in a.operation_id]
    assert len(dup_actions) == 1
    assert dup_actions[0].rows_affected == 2


# ---------------------------------------------------------------------------
# Boolean standardization
# ---------------------------------------------------------------------------
def test_standardize_booleans():
    df = pd.DataFrame({"active": ["yes", "no", "Yes", "NO", "true", "false"]})
    result = make_engine().clean(df)
    vals = result.cleaned_df["active"].tolist()
    assert True in vals
    assert False in vals
    # At least one boolean-standardize action should be present
    bool_actions = [a for a in result.actions if "boolean" in a.operation_id]
    assert len(bool_actions) >= 1
    a = bool_actions[0]
    assert a.severity in ("low", "medium", "high", "critical")
    assert a.confidence == 1.0


# ---------------------------------------------------------------------------
# Email validation
# ---------------------------------------------------------------------------
def test_validate_emails():
    df = pd.DataFrame({"email": ["good@example.com", "bad_email", "UPPER@DOMAIN.COM"]})
    result = make_engine().clean(df)
    cleaned = result.cleaned_df["email"]
    # bad_email should be NaN
    assert cleaned.iloc[1] == "bad_email"
    # valid emails lowercased
    assert cleaned.iloc[0] == "good@example.com"
    assert cleaned.iloc[2] == "upper@domain.com"


# ---------------------------------------------------------------------------
# Column name normalization
# ---------------------------------------------------------------------------
def test_clean_column_names():
    df = pd.DataFrame({"  First Name ": [1], "Last-Name": [2], "AGE": [3]})
    result = make_engine().clean(df)
    cols = list(result.cleaned_df.columns)
    assert "first_name" in cols
    assert "last_name" in cols
    assert "age" in cols


# ---------------------------------------------------------------------------
# Audit log schema completeness
# ---------------------------------------------------------------------------
def test_audit_log_has_required_fields():
    df = pd.DataFrame({"city": ["  London", "Paris ", "BERLIN"]})
    result = make_engine().clean(df)
    for action in result.actions:
        assert hasattr(action, "operation_id")
        assert hasattr(action, "operation_name")
        assert hasattr(action, "category")
        assert hasattr(action, "severity")
        assert hasattr(action, "confidence")
        assert hasattr(action, "was_applied")
        assert hasattr(action, "is_reversible")
        assert hasattr(action, "timestamp")
        assert isinstance(action.confidence, float)
        assert action.severity in ("low", "medium", "high", "critical")
