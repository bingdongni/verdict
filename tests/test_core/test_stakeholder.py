"""Tests for verdict.core.stakeholder."""

from __future__ import annotations

import pytest

from verdict.core.stakeholder import Preference, Stakeholder, StakeholderSet


class TestStakeholder:
    def test_creation(self) -> None:
        s = Stakeholder(name="cfo", description="Chief Financial Officer")
        assert s.name == "cfo"
        assert s.influence == 1.0

    def test_preference_lookup(self) -> None:
        s = Stakeholder(
            name="investor",
            preferences=[
                Preference(objective="return", weight=3.0),
                Preference(objective="risk", weight=1.0),
            ],
        )
        pref = s.preference_for("return")
        assert pref is not None
        assert pref.weight == 3.0
        assert s.preference_for("nonexistent") is None

    def test_utility_weighted(self) -> None:
        s = Stakeholder(
            name="test",
            objectives=["a", "b"],
            preferences=[
                Preference(objective="a", weight=2.0),
                Preference(objective="b", weight=1.0),
            ],
        )
        u = s.utility({"a": 0.9, "b": 0.3})
        expected = (2.0 * 0.9 + 1.0 * 0.3) / 3.0
        assert u == pytest.approx(expected)

    def test_utility_no_objectives(self) -> None:
        s = Stakeholder(name="empty")
        assert s.utility({"x": 1.0}) == 0.0

    def test_duplicate_preferences_rejected(self) -> None:
        with pytest.raises(ValueError, match="Duplicate preference"):
            Stakeholder(
                name="bad",
                preferences=[
                    Preference(objective="x", weight=1.0),
                    Preference(objective="x", weight=2.0),
                ],
            )


class TestStakeholderSet:
    def test_by_name(self) -> None:
        ss = StakeholderSet(stakeholders=[
            Stakeholder(name="alice"),
            Stakeholder(name="bob"),
        ])
        assert ss.by_name("bob").name == "bob"

    def test_by_name_missing(self) -> None:
        ss = StakeholderSet(stakeholders=[Stakeholder(name="alice")])
        with pytest.raises(KeyError):
            ss.by_name("charlie")

    def test_duplicate_names_rejected(self) -> None:
        with pytest.raises(ValueError, match="Duplicate stakeholder"):
            StakeholderSet(stakeholders=[
                Stakeholder(name="alice"),
                Stakeholder(name="alice"),
            ])

    def test_influence_weights_normalised(self) -> None:
        ss = StakeholderSet(stakeholders=[
            Stakeholder(name="a", influence=0.6),
            Stakeholder(name="b", influence=0.4),
        ])
        weights = ss.influence_weights()
        assert weights["a"] == pytest.approx(0.6)
        assert weights["b"] == pytest.approx(0.4)
        assert sum(weights.values()) == pytest.approx(1.0)

    def test_influence_weights_zero_fallback(self) -> None:
        ss = StakeholderSet(stakeholders=[
            Stakeholder(name="a", influence=0.0),
            Stakeholder(name="b", influence=0.0),
        ])
        weights = ss.influence_weights()
        assert weights["a"] == pytest.approx(0.5)
        assert weights["b"] == pytest.approx(0.5)

    def test_count(self) -> None:
        ss = StakeholderSet(stakeholders=[Stakeholder(name="x"), Stakeholder(name="y")])
        assert ss.count == 2

    def test_names(self) -> None:
        ss = StakeholderSet(stakeholders=[Stakeholder(name="x"), Stakeholder(name="y")])
        assert ss.names == ["x", "y"]
