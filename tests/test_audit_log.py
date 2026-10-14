"""
tests/test_audit_log.py
Verifies the complete audit log schema is produced correctly and that
every CleaningAction has all required fields populated.
"""

import pandas as pd
import pytest
from datetime import datetime

from src.rule_engine import RuleEngine, CleaningAction


REQUIRED_FIELDS = [
    "operation_id",
    "operation_name",
    "category",
    "column",
    "row_index",
    "old_value",
    "new_value",
    "reason",
    "confidence",
    "severity",
    "was_applied",
    "is_reversible",
    "timestamp",
    "rows_affected",
    "description",
]


def get_actions_for(df: pd.DataFrame) -> list[CleaningAction]:
    engine = RuleEngine()
    result = engine.clean(df)
    return result.actions


def test_all_required_fields_present():
    """Every action must carry all audit log fields."""
    df = pd.DataFrame(
        {
            "name": ["  Alice", "Bob"],
            "email": ["bad", "good@test.com"],
            "score": [101, -5],
        }
    )
    actions = get_actions_for(df)
    assert len(actions) > 0, "Expected at least one action to be logged"
    for action in actions:
        for field in REQUIRED_FIELDS:
            assert hasattr(action, field), f"Action missing field: '{field}'"


def test_timestamp_is_valid_iso():
    """Timestamps must be valid ISO datetime strings."""
    df = pd.DataFrame({"col": ["  hello  ", "world  "]})
    for action in get_actions_for(df):
        ts = action.timestamp
        assert isinstance(ts, str) and len(ts) > 0
        try:
            datetime.fromisoformat(ts)
        except ValueError:
            pytest.fail(f"Invalid ISO timestamp: {ts!r}")


def test_confidence_is_float_0_to_1():
    df = pd.DataFrame({"col": ["  hello"]})
    for action in get_actions_for(df):
        assert isinstance(action.confidence, float)
        assert 0.0 <= action.confidence <= 1.0


def test_severity_is_valid():
    df = pd.DataFrame({"col": ["  hello"]})
    valid_severities = {"low", "medium", "high", "critical"}
    for action in get_actions_for(df):
        assert action.severity in valid_severities, (
            f"Invalid severity: {action.severity!r}"
        )


def test_was_applied_is_bool():
    df = pd.DataFrame({"col": ["  hello"]})
    for action in get_actions_for(df):
        assert isinstance(action.was_applied, bool)


def test_is_reversible_is_bool():
    df = pd.DataFrame({"col": ["  hello"]})
    for action in get_actions_for(df):
        assert isinstance(action.is_reversible, bool)


def test_operation_id_nonempty():
    df = pd.DataFrame({"col": ["  hello"]})
    for action in get_actions_for(df):
        assert isinstance(action.operation_id, str)
        assert len(action.operation_id) > 0


def test_rows_affected_nonnegative():
    df = pd.DataFrame({"name": ["  Alice", "Bob  "]})
    for action in get_actions_for(df):
        assert action.rows_affected >= 0


def test_back_compat_aliases():
    """action_type, before_sample, after_sample must still exist for backwards compat."""
    df = pd.DataFrame({"col": ["  hello"]})
    for action in get_actions_for(df):
        assert hasattr(action, "action_type")
        assert hasattr(action, "before_sample")
        assert hasattr(action, "after_sample")
        # alias correctness
        assert action.action_type == action.operation_id
        assert action.before_sample == action.old_value
        assert action.after_sample == action.new_value
