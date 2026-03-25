"""Tests for verdict.protocols.chain."""

from __future__ import annotations

import pytest

from verdict.agents.bayesian import BayesianReasoner
from verdict.agents.advocate import DevilsAdvocate
from verdict.core.decision import Decision
from verdict.exceptions import ProtocolConfigError
from verdict.llm.client import LLMClient
from verdict.protocols.bayesian_agg import BayesianAggregation
from verdict.protocols.chain import ProtocolChain
from verdict.protocols.debate import StructuredDebate
from verdict.protocols.majority import MajorityJudgment


class TestProtocolChain:
    @pytest.fixture()
    def agents(self, mock_llm_client: LLMClient) -> list:
        a1 = BayesianReasoner(model="mock", agent_id="chain_1")
        a1.llm = mock_llm_client
        a2 = DevilsAdvocate(model="mock", agent_id="chain_2")
        a2.llm = mock_llm_client
        return [a1, a2]

    @pytest.mark.asyncio
    async def test_two_step_chain(
        self, agents: list, sample_decision: Decision
    ) -> None:
        chain = ProtocolChain(steps=[
            StructuredDebate(max_rounds=1),
            BayesianAggregation(),
        ])
        result = await chain.execute(sample_decision, agents)
        assert result.recommendation in sample_decision.option_names
        assert result.rounds_used >= 2
        assert "chain_intermediate" in result.metadata
        assert len(result.metadata["chain_intermediate"]) == 2

    @pytest.mark.asyncio
    async def test_three_step_chain(
        self, agents: list, sample_decision: Decision
    ) -> None:
        chain = ProtocolChain(steps=[
            StructuredDebate(max_rounds=1),
            BayesianAggregation(),
            MajorityJudgment(),
        ])
        result = await chain.execute(sample_decision, agents)
        assert result.recommendation in sample_decision.option_names
        assert len(result.metadata["chain_intermediate"]) == 3

    @pytest.mark.asyncio
    async def test_empty_chain_raises(
        self, agents: list, sample_decision: Decision
    ) -> None:
        chain = ProtocolChain(steps=[])
        with pytest.raises(ProtocolConfigError):
            await chain.execute(sample_decision, agents)

    @pytest.mark.asyncio
    async def test_chain_metadata_records_intermediates(
        self, agents: list, sample_decision: Decision
    ) -> None:
        chain = ProtocolChain(steps=[
            StructuredDebate(max_rounds=1),
            BayesianAggregation(),
        ])
        result = await chain.execute(sample_decision, agents)
        intermediates = result.metadata["chain_intermediate"]
        assert len(intermediates) == 2
        assert intermediates[0]["protocol"] == "structured_debate"
        assert intermediates[1]["protocol"] == "bayesian_aggregation"
        for entry in intermediates:
            assert "recommendation" in entry
            assert "confidence" in entry

    @pytest.mark.asyncio
    async def test_chain_protocol_id(
        self, agents: list, sample_decision: Decision
    ) -> None:
        chain = ProtocolChain(steps=[BayesianAggregation()])
        result = await chain.execute(sample_decision, agents)
        assert result.protocol_id == "chain"
