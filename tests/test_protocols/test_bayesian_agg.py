"""Tests for verdict.protocols.bayesian_agg."""

from __future__ import annotations

import pytest

from verdict.agents.bayesian import BayesianReasoner
from verdict.agents.advocate import DevilsAdvocate
from verdict.core.decision import Decision
from verdict.llm.client import LLMClient
from verdict.protocols.bayesian_agg import (
    BayesianAggregation,
    linear_pool,
    log_linear_pool,
)


class TestPoolingMath:
    def test_linear_pool_uniform_weights(self) -> None:
        beliefs = [{"A": 0.8, "B": 0.2}, {"A": 0.4, "B": 0.6}]
        result = linear_pool(beliefs, [1.0, 1.0])
        assert result["A"] == pytest.approx(0.6)
        assert result["B"] == pytest.approx(0.4)

    def test_linear_pool_weighted(self) -> None:
        beliefs = [{"A": 1.0, "B": 0.0}, {"A": 0.0, "B": 1.0}]
        result = linear_pool(beliefs, [3.0, 1.0])
        assert result["A"] == pytest.approx(0.75)

    def test_log_linear_pool_normalises(self) -> None:
        beliefs = [{"A": 0.7, "B": 0.3}, {"A": 0.6, "B": 0.4}]
        result = log_linear_pool(beliefs, [1.0, 1.0])
        total = sum(result.values())
        assert total == pytest.approx(1.0, abs=0.01)
        assert result["A"] > result["B"]

    def test_empty_beliefs(self) -> None:
        assert linear_pool([], []) == {}
        assert log_linear_pool([], []) == {}


class TestBayesianAggregationProtocol:
    @pytest.fixture()
    def agents(self, mock_llm_client: LLMClient) -> list:
        a1 = BayesianReasoner(model="mock", agent_id="ba_bayes")
        a1.llm = mock_llm_client
        a2 = DevilsAdvocate(model="mock", agent_id="ba_advocate")
        a2.llm = mock_llm_client
        return [a1, a2]

    @pytest.mark.asyncio
    async def test_produces_result(
        self, agents: list, sample_decision: Decision
    ) -> None:
        proto = BayesianAggregation()
        result = await proto.execute(sample_decision, agents)
        assert result.recommendation in sample_decision.option_names
        assert 0 < result.confidence <= 1
        assert "aggregated_distribution" in result.metadata

    @pytest.mark.asyncio
    async def test_linear_pool_mode(
        self, agents: list, sample_decision: Decision
    ) -> None:
        proto = BayesianAggregation(pool_method="linear")
        result = await proto.execute(sample_decision, agents)
        assert result.recommendation in sample_decision.option_names
