from src.preprocessing_registry import (
    OperationRegistry,
    OperationRiskLevel,
    OperationCategory,
)


def test_registry_singleton():
    """Test that the registry is a singleton."""
    r1 = OperationRegistry()
    r2 = OperationRegistry()
    assert r1 is r2


def test_registry_initialization():
    """Test that the registry is pre-populated with operations."""
    registry = OperationRegistry()
    operations = registry.get_all_operations()
    assert len(operations) > 0
    assert "trim_whitespace" in registry._operations


def test_get_operation_by_id():
    """Test fetching a specific operation."""
    registry = OperationRegistry()
    op = registry.get_operation("trim_whitespace")
    assert op is not None
    assert op.id == "trim_whitespace"
    assert op.category == OperationCategory.TEXT_NORMALIZATION


def test_get_operations_by_category():
    """Test filtering operations by category."""
    registry = OperationRegistry()
    ops = registry.get_operations_by_category(OperationCategory.TEXT_NORMALIZATION)
    assert len(ops) > 0
    for op in ops:
        assert op.category == OperationCategory.TEXT_NORMALIZATION


def test_get_operations_by_risk():
    """Test filtering operations by risk level."""
    registry = OperationRegistry()
    ops = registry.get_operations_by_risk(OperationRiskLevel.LOW)
    assert len(ops) > 0
    for op in ops:
        assert op.risk_level == OperationRiskLevel.LOW
