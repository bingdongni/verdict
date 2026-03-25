"""Tests for verdict.core.decision."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from verdict.core.constraint import Constraint
from verdict.core.decision import Decision, DecisionContext, Option
from verdict.core.objective import Objective
from verdict.core.stakeholder import Stakeholder
from verdict.core.uncertainty import DiscreteDistribution, Uncertainty
from verdict.types import Direction


class TestOption:
    def test_creation(self) -> None:
        opt = Option(name="alpha", description="First option", params={"x": 1.0})
        assert opt.name == "alpha"
        assert opt.params["x"] == 1.0

    def test_empty_params(self) -> None:
        opt = Option(name="empty")
        assert opt.params == {}


class TestDecision:
    def test_minimal_creation(self) -> None:
        d = Decision(
            name="Test",
            options=[Option(name="A"), Option(name="B")],
            objectives=[Objective(name="quality")],
        )
        assert d.name == "Test"
        assert len(d.options) == 2
        assert d.option_names == ["A", "B"]

    def test_duplicate_options_rejected(self) -> None:
        with pytest.raises(ValueError, match="Duplicate option"):
            Decision(
                name="Bad",
                options=[Option(name="A"), Option(name="A")],
                objectives=[Objective(name="x")],
            )

    def test_minimum_two_options(self) -> None:
        with pytest.raises(ValueError):
            Decision(
                name="Bad",
                options=[Option(name="A")],
                objectives=[Objective(name="x")],
            )

    def test_option_by_name(self, sample_decision: Decision) -> None:
        opt = sample_decision.option_by_name("aggressive")
        assert opt.name == "aggressive"
        assert opt.params["equity"] == 0.8

    def test_option_by_name_missing(self, sample_decision: Decision) -> None:
        with pytest.raises(KeyError, match="conservative_plus"):
            sample_decision.option_by_name("conservative_plus")

    def test_feasible_options_all_pass(self) -> None:
        d = Decision(
            name="Test",
            options=[
                Option(name="A", params={"x": 0.5}),
                Option(name="B", params={"x": 0.3}),
            ],
            objectives=[Objective(name="y")],
            constraints=[Constraint(field="x", op=">=", value=0.2)],
        )
        feasible = d.feasible_options()
        assert len(feasible) == 2

    def test_feasible_options_filters(self) -> None:
        d = Decision(
            name="Test",
            options=[
                Option(name="A", params={"x": 0.5}),
                Option(name="B", params={"x": 0.1}),
            ],
            objectives=[Objective(name="y")],
            constraints=[Constraint(field="x", op=">=", value=0.2)],
        )
        feasible = d.feasible_options()
        assert len(feasible) == 1
        assert feasible[0].name == "A"

    def test_payoff_matrix_shape(self, sample_decision: Decision) -> None:
        matrix = sample_decision.to_payoff_matrix()
        assert isinstance(matrix, np.ndarray)
        assert matrix.shape == (2, 3)  # 2 stakeholders x 3 options

    def test_decision_tree_structure(self, sample_decision: Decision) -> None:
        tree = sample_decision.to_decision_tree()
        assert tree["root"] == sample_decision.name
        assert len(tree["branches"]) == 3

    def test_json_roundtrip(self, sample_decision: Decision) -> None:
        with tempfile.NamedTemporaryFile(suffix=".json", mode="w", delete=False) as f:
            sample_decision.to_json(f.name)
            loaded = Decision.from_json(f.name)
        assert loaded.name == sample_decision.name
        assert loaded.option_names == sample_decision.option_names

    def test_summary_contains_key_info(self, sample_decision: Decision) -> None:
        s = sample_decision.summary()
        assert "aggressive" in s
        assert "return" in s
        assert "growth_team" in s

    def test_cross_validation_bad_preference(self) -> None:
        with pytest.raises(ValueError, match="unknown objective"):
            Decision(
                name="Bad",
                options=[Option(name="A"), Option(name="B")],
                objectives=[Objective(name="x")],
                stakeholders=[
                    Stakeholder(
                        name="s1",
                        preferences=[{"objective": "nonexistent", "weight": 1.0}],  # type: ignore[list-item]
                    )
                ],
            )


class TestDecisionContext:
    def test_defaults(self) -> None:
        ctx = DecisionContext()
        assert ctx.round_number == 0
        assert ctx.prior_conclusions == {}

    def test_with_prior(self) -> None:
        ctx = DecisionContext(
            round_number=2,
            prior_conclusions={"agent_1": {"recommendation": "A", "confidence": 0.8}},
        )
        assert ctx.prior_conclusions["agent_1"]["recommendation"] == "A"
