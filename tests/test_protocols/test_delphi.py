"""Tests for verdict.protocols.delphi."""

from __future__ import annotations

import pytest

from verdict.agents.bayesian import BayesianReasoner
from verdict.agents.advocate import DevilsAdvocate
from verdict.core.decision import Decision
from verdict.exceptions import InsufficientAgentsError
from verdict.llm.client import LLMClient
from verdict.protocols.delphi import DelphiProtocol


class TestDelphiProtocol:
    @pytest.fixture()
    def agents(self, mock_llm_client: LLMClient) -> list:
        a1 = BayesianReasoner(model="mock", agent_id="delphi_1")
        a1.llm = mock_llm_client
        a2 = DevilsAdvocate(model="mock", agent_id="delphi_2")
        a2.llm = mock_llm_client
        return [a1, a2]

    @pytest.mark.asyncio
    async def test_produces_result(
        self, agents: list, sample_decision: Decision
    ) -> None:
        proto = DelphiProtocol(max_rounds=2)
        result = await proto.execute(sample_decision, agents)
        assert result.recommendation in sample_decision.option_names
        assert result.rounds_used >= 1
        assert len(result.convergence_history) >= 1

    @pytest.mark.asyncio
    async def test_insufficient_agents(
        self, sample_decision: Decision, mock_llm_client: LLMClient
    ) -> None:
        a = BayesianReasoner(model="mock")
        a.llm = mock_llm_client
        proto = DelphiProtocol()
        with pytest.raises(InsufficientAgentsError):
            await proto.execute(sample_decision, [a])

    @pytest.mark.asyncio
    async def test_convergence_tracked(
        self, agents: list, sample_decision: Decision
    ) -> None:
        proto = DelphiProtocol(max_rounds=3)
        result = await proto.execute(sample_decision, agents)
        assert all(0 <= s <= 1 for s in result.convergence_history)

    @pytest.mark.asyncio
    async def test_protocol_id_set(
        self, agents: list, sample_decision: Decision
    ) -> None:
        proto = DelphiProtocol(max_rounds=2)
        result = await proto.execute(sample_decision, agents)
        assert result.protocol_id == "delphi"

    @pytest.mark.asyncio
    async def test_all_agents_conclude(
        self, agents: list, sample_decision: Decision
    ) -> None:
        proto = DelphiProtocol(max_rounds=2)
        result = await proto.execute(sample_decision, agents)
        assert len(result.agent_conclusions) == 2
        for aid, conc in result.agent_conclusions.items():
            assert conc.recommendation in sample_decision.option_names
            assert 0 <= conc.confidence <= 1

    @pytest.mark.asyncio
    async def test_vote_record_matches_conclusions(
        self, agents: list, sample_decision: Decision
    ) -> None:
        proto = DelphiProtocol(max_rounds=2)
        result = await proto.execute(sample_decision, agents)
        vote_agents = {v.agent_id for v in result.vote_record}
        conc_agents = set(result.agent_conclusions.keys())
        assert vote_agents == conc_agents
