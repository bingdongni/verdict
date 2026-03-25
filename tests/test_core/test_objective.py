"""Tests for verdict.core.objective."""

import pytest

from verdict.core.objective import Objective, ObjectiveSet
from verdict.types import Direction


class TestObjective:
    def test_normalize_maximize(self) -> None:
        obj = Objective(name="profit", scale_min=0, scale_max=100)
        assert obj.normalize(50) == pytest.approx(0.5)
        assert obj.normalize(100) == pytest.approx(1.0)
        assert obj.normalize(0) == pytest.approx(0.0)

    def test_normalize_minimize(self) -> None:
        obj = Objective(name="cost", direction=Direction.MINIMIZE, scale_min=0, scale_max=100)
        assert obj.normalize(0) == pytest.approx(1.0)
        assert obj.normalize(100) == pytest.approx(0.0)

    def test_normalize_clamps(self) -> None:
        obj = Objective(name="x", scale_min=0, scale_max=1)
        assert obj.normalize(-5) == pytest.approx(0.0)
        assert obj.normalize(99) == pytest.approx(1.0)

    def test_denormalize_roundtrip(self) -> None:
        obj = Objective(name="x", scale_min=10, scale_max=50)
        for raw in [10, 25, 50]:
            assert obj.denormalize(obj.normalize(raw)) == pytest.approx(raw, abs=0.01)

    def test_invalid_scale(self) -> None:
        with pytest.raises(ValueError, match="scale_max"):
            Objective(name="bad", scale_min=10, scale_max=5)


class TestObjectiveSet:
    def test_weighted_sum(self) -> None:
        oset = ObjectiveSet(objectives=[
            Objective(name="a", weight=2.0, scale_min=0, scale_max=1),
            Objective(name="b", weight=1.0, scale_min=0, scale_max=1),
        ])
        result = oset.weighted_sum({"a": 1.0, "b": 0.0})
        assert result == pytest.approx(2.0 / 3.0)

    def test_by_name(self) -> None:
        oset = ObjectiveSet(objectives=[Objective(name="alpha"), Objective(name="beta")])
        assert oset.by_name("beta").name == "beta"

    def test_by_name_missing(self) -> None:
        oset = ObjectiveSet(objectives=[Objective(name="alpha")])
        with pytest.raises(KeyError):
            oset.by_name("gamma")

    def test_duplicate_names_rejected(self) -> None:
        with pytest.raises(ValueError, match="Duplicate"):
            ObjectiveSet(objectives=[Objective(name="x"), Objective(name="x")])
