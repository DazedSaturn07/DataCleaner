"""
tests/test_date_currency_parsing.py
Tests rule engine operations for currency symbol stripping,
percentage conversion, and date string standardization.
"""

import pandas as pd
from src.rule_engine import RuleEngine


def clean(df: pd.DataFrame, **cfg) -> tuple:
    engine = RuleEngine(config={"strip_currency_symbols": True, **cfg})
    result = engine.clean(df)
    return result.cleaned_df, result.actions


# ---------------------------------------------------------------------------
# Currency
# ---------------------------------------------------------------------------
def test_currency_symbol_stripped():
    df = pd.DataFrame({"price": ["$100", "€200.50", "£50", "300"]})
    cleaned, actions = clean(df)
    price_col = cleaned["price"]
    for val in price_col.dropna():
        assert "$" not in str(val)
        assert "€" not in str(val)
        assert "£" not in str(val)


def test_currency_audit_logged():
    df = pd.DataFrame({"price": ["$100", "$200", "300"]})
    _, actions = clean(df)
    currency_actions = [a for a in actions if "currency" in a.operation_id]
    assert len(currency_actions) == 1
    assert currency_actions[0].column == "price"
    assert currency_actions[0].rows_affected >= 2


def test_currency_preserves_row_count():
    df = pd.DataFrame({"amount": ["$10", "$20", "$30"]})
    cleaned, _ = clean(df)
    assert len(cleaned) == 3


def test_dirty_numeric_exports_are_retained_for_review():
    df = pd.DataFrame(
        {
            "income": ["60000.0", "1.098.714", "$ 4o8,35,783"],
            "score": ["9,0", "8,7.00E+00,", "8..8,,"],
        }
    )
    cleaned, _ = clean(df)
    assert cleaned["score"].tolist() == df["score"].tolist()
    assert "1.098.714" in cleaned["income"].tolist()


# ---------------------------------------------------------------------------
# Percentages
# ---------------------------------------------------------------------------
def test_percentage_converted_to_decimal():
    df = pd.DataFrame({"rate": ["50%", "25%", "100%", "0%"]})
    cleaned, actions = clean(df)
    vals = cleaned["rate"].tolist()
    assert all(isinstance(v, float) for v in vals)
    assert abs(vals[0] - 0.50) < 1e-6
    assert abs(vals[1] - 0.25) < 1e-6
    assert abs(vals[2] - 1.00) < 1e-6


def test_percentage_audit_logged():
    df = pd.DataFrame({"pct": ["10%", "20%", "30%"]})
    _, actions = clean(df)
    pct_actions = [a for a in actions if "percent" in a.operation_id]
    assert len(pct_actions) == 1
    assert pct_actions[0].rows_affected == 3


def test_mixed_percentage_column_not_touched():
    """Columns with <50% percentage strings should NOT be converted."""
    df = pd.DataFrame({"mixed": ["50%", "hello", "world", "test"]})
    cleaned, actions = clean(df)
    # Should NOT have converted since < 50% match rate
    pct_actions = [a for a in actions if "percent" in a.operation_id]
    assert len(pct_actions) == 0


# ---------------------------------------------------------------------------
# Date standardization
# ---------------------------------------------------------------------------
def test_date_column_standardized():
    df = pd.DataFrame({"created_at": ["2024-01-01", "2024-02-15", "2024-12-31"]})
    cleaned, actions = clean(df)
    # Column should remain parseable
    parsed = pd.to_datetime(cleaned["created_at"], errors="coerce")
    assert parsed.notna().sum() == 3


def test_mixed_date_formats_survive():
    """Dates should not cause row drops even if parsing fails partially."""
    # Don't use None — empty rows are legitimately dropped by the rule engine
    df = pd.DataFrame({"date": ["01/01/2024", "2024-06-15", "15-Mar-2024"]})
    cleaned, _ = clean(df)
    # Row count must be preserved — no accidental drops for non-null rows
    assert len(cleaned) == 3
