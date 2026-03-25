"""Tests for verdict.protocols.nash."""

from __future__ import annotations

import numpy as np
import pytest

from verdict.agents.bayesian import BayesianReasoner
from verdict.agents.advocate import DevilsAdvocate
from verdict.core.decision import Decision
from verdict.llm.client import LLMClient
from verdict.protocols.nash import (
    NashBargaining,
    nash_bargaining_solution,
    weighted_nash_solution,
)


class TestNashMath:
    def test_basic_solution(self) -> None:
        utilities = np.array([
            [8.0, 4.0, 2.0],
            [2.0, 5.0, 9.0],
        ])
        disagreement = np.array([1.0, 1.0])
        idx = nash_bargaining_solution(utilities, disagreement)
        # Option 1 (idx=1): surplus = [3, 4], product = 12
        # Option 0: surplus = [7, 1], product = 7
        # Option 2: surplus = [1, 8], product = 8
        assert idx == 1

    def test_weighted_solution(self) -> None:
        utilities = np.array([
            [8.0, 4.0],
            [2.0, 6.0],
        ])
        disagreement = np.array([1.0, 1.0])
        weights = np.array([0.8, 0.2])
        idx = weighted_nash_solution(utilities, disagreement, weights)
        # Agent 0 has more weight → prefers option 0
        assert idx == 0

    def test_no_surplus_fallback(self) -> None:
        utilities = np.array([[1.0, 2.0], [3.0, 1.0]])
        disagreement = np.array([5.0, 5.0])  # All surplus negative
        idx = nash_bargaining_solution(utilities, disagreement)
        # Should fall back to max social welfare
        assert idx in (0, 1)


class TestNashBargainingProtocol:
    @pytest.fixture()
    def agents(self, mock_llm_client: LLMClient) -> list:
        a1 = BayesianReasoner(model="mock", agent_id="agent_growth")
        a1.llm = mock_llm_client
        a2 = DevilsAdvocate(model="mock", agent_id="agent_risk")
        a2.llm = mock_llm_client
        return [a1, a2]

    @pytest.mark.asyncio
    async def test_produces_result(
        self, agents: list, sample_decision: Decision
    ) -> None:
        proto = NashBargaining()
        result = await proto.execute(sample_decision, agents)
        assert result.recommendation in sample_decision.option_names
        assert "nash_product" in result.metadata
        assert "surplus" in result.metadata
        assert result.rounds_used == 1

    @pytest.mark.asyncio
    async def test_metadata_complete(
        self, agents: list, sample_decision: Decision
    ) -> None:
        proto = NashBargaining()
        result = await proto.execute(sample_decision, agents)
        assert "utility_matrix" in result.metadata
        assert "disagreement_point" in result.metadata
        assert "bargaining_weights" in result.metadata
