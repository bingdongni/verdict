"""Tests for verdict.core.constraint."""

import pytest

from verdict.core.constraint import Constraint, ConstraintSet


class TestConstraint:
    def test_ge_satisfied(self) -> None:
        c = Constraint(field="x", op=">=", value=0.5)
        assert c.satisfied({"x": 0.6}) is True
        assert c.satisfied({"x": 0.5}) is True
        assert c.satisfied({"x": 0.4}) is False

    def test_le_satisfied(self) -> None:
        c = Constraint(field="x", op="<=", value=0.5)
        assert c.satisfied({"x": 0.4}) is True
        assert c.satisfied({"x": 0.6}) is False

    def test_eq_satisfied(self) -> None:
        c = Constraint(field="x", op="==", value=1.0)
        assert c.satisfied({"x": 1.0}) is True
        assert c.satisfied({"x": 0.9}) is False

    def test_missing_field_hard(self) -> None:
        c = Constraint(field="x", op=">=", value=0.0, hard=True)
        assert c.satisfied({"y": 1.0}) is False

    def test_missing_field_soft(self) -> None:
        c = Constraint(field="x", op=">=", value=0.0, hard=False)
        assert c.satisfied({"y": 1.0}) is True

    def test_violation_magnitude(self) -> None:
        c = Constraint(field="x", op=">=", value=0.5)
        assert c.violation_magnitude({"x": 0.5}) == pytest.approx(0.0)
        assert c.violation_magnitude({"x": 0.3}) == pytest.approx(0.2)

    def test_parse_ge(self) -> None:
        c = Constraint.parse("equity >= 0.1")
        assert c.field == "equity"
        assert c.op == ">="
        assert c.value == pytest.approx(0.1)

    def test_parse_ne(self) -> None:
        c = Constraint.parse("risk != 0")
        assert c.op == "!="
        assert c.value == 0.0

    def test_parse_invalid(self) -> None:
        with pytest.raises(ValueError, match="Cannot parse"):
            Constraint.parse("no operator here")


class TestConstraintSet:
    def test_all_satisfied(self) -> None:
        cs = ConstraintSet.from_expressions(["x >= 0.1", "y <= 0.9"])
        assert cs.all_satisfied({"x": 0.5, "y": 0.5}) is True
        assert cs.all_satisfied({"x": 0.05, "y": 0.5}) is False

    def test_violations_list(self) -> None:
        cs = ConstraintSet.from_expressions(["x >= 0.5", "y >= 0.5"])
        violations = cs.violations({"x": 0.3, "y": 0.6})
        assert len(violations) == 1
        assert violations[0].field == "x"

    def test_total_penalty(self) -> None:
        cs = ConstraintSet(constraints=[
            Constraint(field="x", op=">=", value=0.5, hard=False, penalty=10.0),
        ])
        penalty = cs.total_penalty({"x": 0.3})
        assert penalty == pytest.approx(2.0)  # 10 * 0.2

    def test_empty_set(self) -> None:
        cs = ConstraintSet()
        assert cs.all_satisfied({"x": 999}) is True
