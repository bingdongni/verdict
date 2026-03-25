"""Tests for verdict.protocols.debate."""

from __future__ import annotations

import pytest

from verdict.agents.bayesian import BayesianReasoner
from verdict.agents.advocate import DevilsAdvocate
from verdict.core.decision import Decision
from verdict.exceptions import InsufficientAgentsError
from verdict.llm.client import LLMClient
from verdict.protocols.debate import StructuredDebate


class TestStructuredDebate:
    @pytest.fixture()
    def agents(self, mock_llm_client: LLMClient) -> list:
        a1 = BayesianReasoner(model="mock", agent_id="bayes_1")
        a1.llm = mock_llm_client
        a2 = DevilsAdvocate(model="mock", agent_id="advocate_1")
        a2.llm = mock_llm_client
        return [a1, a2]

    @pytest.mark.asyncio
    async def test_produces_result(
        self, agents: list, sample_decision: Decision
    ) -> None:
        proto = StructuredDebate(max_rounds=2)
        result = await proto.execute(sample_decision, agents)
        assert result.recommendation in sample_decision.option_names
        assert 0 < result.confidence <= 1
        assert result.rounds_used >= 1
        assert len(result.vote_record) == 2
        assert len(result.agent_conclusions) == 2

    @pytest.mark.asyncio
    async def test_convergence_history(
        self, agents: list, sample_decision: Decision
    ) -> None:
        proto = StructuredDebate(max_rounds=3)
        result = await proto.execute(sample_decision, agents)
        assert len(result.convergence_history) >= 1
        for score in result.convergence_history:
            assert 0 <= score <= 1

    @pytest.mark.asyncio
    async def test_insufficient_agents(self, sample_decision: Decision, mock_llm_client: LLMClient) -> None:
        a = BayesianReasoner(model="mock")
        a.llm = mock_llm_client
        proto = StructuredDebate()
        with pytest.raises(InsufficientAgentsError):
            await proto.execute(sample_decision, [a])

    @pytest.mark.asyncio
    async def test_dissent_documented(
        self, agents: list, sample_decision: Decision
    ) -> None:
        proto = StructuredDebate(max_rounds=1)
        result = await proto.execute(sample_decision, agents)
        assert isinstance(result.dissent_summary, str)
        assert result.protocol_id == "structured_debate"

    @pytest.mark.asyncio
    async def test_agent_conclusions_have_reasoning(
        self, agents: list, sample_decision: Decision
    ) -> None:
        proto = StructuredDebate(max_rounds=2)
        result = await proto.execute(sample_decision, agents)
        for aid, conclusion in result.agent_conclusions.items():
            assert conclusion.agent_id == aid
            assert conclusion.recommendation in sample_decision.option_names
            assert 0 <= conclusion.confidence <= 1
            assert len(conclusion.reasoning_chain) >= 1

    @pytest.mark.asyncio
    async def test_vote_record_valid(
        self, agents: list, sample_decision: Decision
    ) -> None:
        proto = StructuredDebate(max_rounds=1)
        result = await proto.execute(sample_decision, agents)
        for vote in result.vote_record:
            assert vote.option in sample_decision.option_names
            assert 0 <= vote.confidence <= 1
            assert vote.agent_id in result.agent_conclusions
