"""Tests for verdict.agents.bayesian."""

from __future__ import annotations

import pytest

from verdict.agents.bayesian import BayesianReasoner
from verdict.core.decision import Decision, DecisionContext
from verdict.llm.client import LLMClient


class TestBayesianReasoner:
    @pytest.fixture()
    def agent(self, mock_llm_client: LLMClient) -> BayesianReasoner:
        a = BayesianReasoner(model="mock/model", agent_id="test_bayes")
        a.llm = mock_llm_client
        return a

    @pytest.mark.asyncio
    async def test_reason_returns_conclusion(
        self, agent: BayesianReasoner, sample_decision: Decision
    ) -> None:
        ctx = DecisionContext()
        result = await agent.reason(sample_decision, ctx)
        assert result.agent_id == "test_bayes"
        assert result.recommendation in sample_decision.option_names
        assert 0 <= result.confidence <= 1
        assert len(result.reasoning_chain) >= 4

    @pytest.mark.asyncio
    async def test_reason_populates_evaluations(
        self, agent: BayesianReasoner, sample_decision: Decision
    ) -> None:
        ctx = DecisionContext()
        result = await agent.reason(sample_decision, ctx)
        evaluated_names = {e.option_name for e in result.option_evaluations}
        for opt in sample_decision.option_names:
            assert opt in evaluated_names

    @pytest.mark.asyncio
    async def test_reason_with_prior_context(
        self, agent: BayesianReasoner, sample_decision: Decision
    ) -> None:
        ctx = DecisionContext(
            round_number=1,
            prior_conclusions={
                "other_agent": {"recommendation": "aggressive", "confidence": 0.9},
            },
        )
        result = await agent.reason(sample_decision, ctx)
        assert result.recommendation in sample_decision.option_names

    @pytest.mark.asyncio
    async def test_evaluate_single_option(
        self, agent: BayesianReasoner, sample_decision: Decision
    ) -> None:
        ctx = DecisionContext()
        ev = await agent.evaluate_option("balanced", sample_decision, ctx)
        assert ev.option_name == "balanced"
        assert 0 <= ev.score <= 1

    @pytest.mark.asyncio
    async def test_metadata_contains_posteriors(
        self, agent: BayesianReasoner, sample_decision: Decision
    ) -> None:
        ctx = DecisionContext()
        result = await agent.reason(sample_decision, ctx)
        assert "posteriors" in result.metadata
        assert "expected_utilities" in result.metadata

    def test_value_of_information_calculation(self) -> None:
        from verdict.agents.bayesian import BayesianReasoner as BR
        scores = {"A": 0.8, "B": 0.6, "C": 0.3}
        voi = BR._value_of_information(scores)
        assert 0 <= voi <= 1

    def test_value_of_information_single_option(self) -> None:
        from verdict.agents.bayesian import BayesianReasoner as BR
        assert BR._value_of_information({"A": 0.8}) == 0.0
