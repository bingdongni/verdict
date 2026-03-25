"""Tests for verdict.agents.advocate."""

from __future__ import annotations

import pytest

from verdict.agents.advocate import DevilsAdvocate
from verdict.core.decision import Decision, DecisionContext
from verdict.llm.client import LLMClient


class TestDevilsAdvocate:
    @pytest.fixture()
    def agent(self, mock_llm_client: LLMClient) -> DevilsAdvocate:
        a = DevilsAdvocate(model="mock", agent_id="advocate_test")
        a.llm = mock_llm_client
        return a

    @pytest.mark.asyncio
    async def test_reason_returns_conclusion(
        self, agent: DevilsAdvocate, sample_decision: Decision
    ) -> None:
        ctx = DecisionContext()
        result = await agent.reason(sample_decision, ctx)
        assert result.recommendation in sample_decision.option_names
        assert len(result.reasoning_chain) >= 4

    @pytest.mark.asyncio
    async def test_contrarian_with_prior(
        self, agent: DevilsAdvocate, sample_decision: Decision
    ) -> None:
        ctx = DecisionContext(
            round_number=1,
            prior_conclusions={
                "agent_1": {"recommendation": "aggressive", "confidence": 0.9},
                "agent_2": {"recommendation": "aggressive", "confidence": 0.7},
            },
        )
        result = await agent.reason(sample_decision, ctx)
        # Devil's advocate should argue against the front-runner
        assert result.metadata.get("front_runner") == "aggressive"
        # Should pick something other than aggressive (or at least try)
        assert isinstance(result.objections, list)

    @pytest.mark.asyncio
    async def test_worst_cases_in_metadata(
        self, agent: DevilsAdvocate, sample_decision: Decision
    ) -> None:
        ctx = DecisionContext()
        result = await agent.reason(sample_decision, ctx)
        assert "worst_cases" in result.metadata
        assert isinstance(result.metadata["worst_cases"], dict)

    @pytest.mark.asyncio
    async def test_hidden_assumptions_audit(
        self, agent: DevilsAdvocate, sample_decision: Decision
    ) -> None:
        ctx = DecisionContext()
        result = await agent.reason(sample_decision, ctx)
        assumptions = result.metadata.get("hidden_assumptions", [])
        assert isinstance(assumptions, list)

    @pytest.mark.asyncio
    async def test_evaluate_option_risk_aware(
        self, agent: DevilsAdvocate, sample_decision: Decision
    ) -> None:
        ctx = DecisionContext()
        ev = await agent.evaluate_option("aggressive", sample_decision, ctx)
        assert ev.option_name == "aggressive"
        assert 0 <= ev.risk_level <= 1

    def test_identify_front_runner_empty(self, agent: DevilsAdvocate, sample_decision: Decision) -> None:
        ctx = DecisionContext()
        assert agent._identify_front_runner(sample_decision, ctx) is None

    def test_identify_front_runner_majority(self, agent: DevilsAdvocate, sample_decision: Decision) -> None:
        ctx = DecisionContext(
            prior_conclusions={
                "a1": {"recommendation": "balanced"},
                "a2": {"recommendation": "balanced"},
                "a3": {"recommendation": "aggressive"},
            }
        )
        assert agent._identify_front_runner(sample_decision, ctx) == "balanced"

    def test_select_contrarian_avoids_leader(self) -> None:
        from verdict.agents.base import OptionEvaluation
        evals = [
            OptionEvaluation(option_name="A", score=0.9),
            OptionEvaluation(option_name="B", score=0.7),
        ]
        pick = DevilsAdvocate._select_contrarian(evals, "A")
        assert pick == "B"
