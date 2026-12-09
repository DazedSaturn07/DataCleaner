import pandas as pd

from src.preprocessing_registry import REGISTRY, get_operation_by_id
from src.rule_engine import RuleEngine


def test_get_operation_by_id():
    op = get_operation_by_id("trim_whitespace")
    assert op is not None
    assert op.category == "text_cleaning"
    assert op.risk_level in {"low", "medium", "high", "critical"}
    assert get_operation_by_id("does_not_exist") is None


def test_rule_engine_maps_legacy_names_to_registered_operations():
    for op_id in RuleEngine._REGISTRY_MAP.values():
        assert op_id in REGISTRY, op_id


def test_audited_actions_carry_registry_metadata():
    df = pd.DataFrame({"Name ": ["  Alice", "Bob"], "email": ["A@B.COM", "x"]})
    actions = RuleEngine().clean(df).actions
    trim = next(a for a in actions if a.operation_id == "trim_whitespace")
    assert trim.operation_name == "Trim Whitespace"
    assert trim.category == "text_cleaning"
