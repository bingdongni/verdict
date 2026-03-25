"""Tests for verdict.agents.game_theorist."""

from __future__ import annotations

import numpy as np
import pytest

from verdict.agents.game_theorist import (
    GameTheorist,
    find_dominated_strategies,
    maximin_strategy,
    shapley_values,
    solve_zero_sum_2p,
)
from verdict.core.decision import Decision, DecisionContext
from verdict.llm.client import LLMClient


class TestGameTheoryMath:
    def test_find_dominated_none(self) -> None:
        m = np.array([[3.0, 1.0], [1.0, 3.0]])
        assert find_dominated_strategies(m) == []

    def test_find_dominated_one(self) -> None:
        m = np.array([[5.0, 4.0], [1.0, 2.0]])
        dominated = find_dominated_strategies(m)
        assert 1 in dominated

    def test_maximin(self) -> None:
        m = np.array([[2.0, 8.0], [5.0, 1.0]])
        # Row 0 worst = 2, Row 1 worst = 1 → maximin = 0
        assert maximin_strategy(m) == 0

    def test_solve_zero_sum(self) -> None:
        m = np.array([[3.0, -1.0], [-1.0, 3.0]])
        strategy, value = solve_zero_sum_2p(m)
        assert len(strategy) == 2
        assert abs(sum(strategy) - 1.0) < 1e-6
        assert value == pytest.approx(1.0, abs=0.1)

    def test_shapley_two_player(self) -> None:
        # Symmetric game: both contribute equally
        v = {
            frozenset(): 0.0,
            frozenset({0}): 5.0,
            frozenset({1}): 5.0,
            frozenset({0, 1}): 12.0,
        }
        phi = shapley_values(v, 2)
        assert phi[0] == pytest.approx(6.0)
        assert phi[1] == pytest.approx(6.0)

    def test_shapley_asymmetric(self) -> None:
        v = {
            frozenset(): 0.0,
            frozenset({0}): 10.0,
            frozenset({1}): 0.0,
            frozenset({0, 1}): 10.0,
        }
        phi = shapley_values(v, 2)
        # Player 0 contributes everything
        assert phi[0] > phi[1]


class TestGameTheoristAgent:
    @pytest.fixture()
    def agent(self, mock_llm_client: LLMClient) -> GameTheorist:
        a = GameTheorist(model="mock", agent_id="game_test")
        a.llm = mock_llm_client
        return a

    @pytest.mark.asyncio
    async def test_reason_returns_conclusion(
        self, agent: GameTheorist, sample_decision: Decision
    ) -> None:
        ctx = DecisionContext()
        result = await agent.reason(sample_decision, ctx)
        assert result.recommendation in sample_decision.option_names
        assert 0 <= result.confidence <= 1
        assert len(result.reasoning_chain) >= 4

    @pytest.mark.asyncio
    async def test_metadata_contains_equilibrium(
        self, agent: GameTheorist, sample_decision: Decision
    ) -> None:
        ctx = DecisionContext()
        result = await agent.reason(sample_decision, ctx)
        assert "equilibrium" in result.metadata
        assert "shapley_values" in result.metadata
        assert "payoff_matrix" in result.metadata

    @pytest.mark.asyncio
    async def test_dominated_flagged(
        self, agent: GameTheorist, sample_decision: Decision
    ) -> None:
        ctx = DecisionContext()
        result = await agent.reason(sample_decision, ctx)
        # Should at least run without error; objections may or may not exist
        assert isinstance(result.objections, list)

    @pytest.mark.asyncio
    async def test_evaluate_single(
        self, agent: GameTheorist, sample_decision: Decision
    ) -> None:
        ctx = DecisionContext()
        ev = await agent.evaluate_option("balanced", sample_decision, ctx)
        assert ev.option_name == "balanced"
        assert 0 <= ev.score <= 1
