"""Tests for verdict.agents.adversarial."""

from __future__ import annotations

import pytest

from verdict.agents.adversarial import AdversarialVerifier
from verdict.core.decision import Decision, DecisionContext
from verdict.llm.client import LLMClient


class TestAdversarialVerifier:
    @pytest.fixture()
    def agent(self, mock_llm_client: LLMClient) -> AdversarialVerifier:
        a = AdversarialVerifier(model="mock", agent_id="adv_test", attack_budget=3)
        a.llm = mock_llm_client
        return a

    @pytest.mark.asyncio
    async def test_reason_returns_conclusion(
        self, agent: AdversarialVerifier, sample_decision: Decision
    ) -> None:
        ctx = DecisionContext()
        result = await agent.reason(sample_decision, ctx)
        assert result.recommendation in sample_decision.option_names
        assert len(result.reasoning_chain) >= 3

    @pytest.mark.asyncio
    async def test_detects_biases(
        self, agent: AdversarialVerifier, sample_decision: Decision
    ) -> None:
        ctx = DecisionContext()
        result = await agent.reason(sample_decision, ctx)
        biases = result.metadata.get("biases_detected", [])
        assert isinstance(biases, list)

    @pytest.mark.asyncio
    async def test_adversarial_scenarios_generated(
        self, agent: AdversarialVerifier, sample_decision: Decision
    ) -> None:
        ctx = DecisionContext()
        result = await agent.reason(sample_decision, ctx)
        scenarios = result.metadata.get("adversarial_scenarios", {})
        assert isinstance(scenarios, dict)

    @pytest.mark.asyncio
    async def test_fallacy_detection_with_priors(
        self, agent: AdversarialVerifier, sample_decision: Decision
    ) -> None:
        ctx = DecisionContext(
            prior_conclusions={
                "agent_1": {"recommendation": "balanced", "confidence": 0.8},
            },
        )
        result = await agent.reason(sample_decision, ctx)
        assert isinstance(result.objections, list)

    @pytest.mark.asyncio
    async def test_evaluate_option(
        self, agent: AdversarialVerifier, sample_decision: Decision
    ) -> None:
        ctx = DecisionContext()
        ev = await agent.evaluate_option("aggressive", sample_decision, ctx)
        assert ev.option_name == "aggressive"
        assert 0 <= ev.score <= 1
        assert ev.risk_level >= 0
