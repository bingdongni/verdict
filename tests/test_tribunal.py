"""Tests for verdict.tribunal — the top-level orchestrator."""

from __future__ import annotations

import pytest

from verdict.agents.bayesian import BayesianReasoner
from verdict.agents.advocate import DevilsAdvocate
from verdict.agents.game_theorist import GameTheorist
from verdict.core.decision import Decision
from verdict.llm.client import LLMClient
from verdict.protocols.debate import StructuredDebate
from verdict.protocols.bayesian_agg import BayesianAggregation
from verdict.protocols.majority import MajorityJudgment
from verdict.protocols.chain import ProtocolChain
from verdict.tribunal import Tribunal, TribunalResult


class TestTribunal:
    @pytest.fixture()
    def agents(self, mock_llm_client: LLMClient) -> list:
        a1 = BayesianReasoner(model="mock", agent_id="t_bayes")
        a1.llm = mock_llm_client
        a2 = DevilsAdvocate(model="mock", agent_id="t_advocate")
        a2.llm = mock_llm_client
        return [a1, a2]

    @pytest.fixture()
    def three_agents(self, mock_llm_client: LLMClient) -> list:
        a1 = BayesianReasoner(model="mock", agent_id="t_bayes")
        a1.llm = mock_llm_client
        a2 = DevilsAdvocate(model="mock", agent_id="t_advocate")
        a2.llm = mock_llm_client
        a3 = GameTheorist(model="mock", agent_id="t_game")
        a3.llm = mock_llm_client
        return [a1, a2, a3]

    @pytest.mark.asyncio
    async def test_full_pipeline_debate(
        self, agents: list, sample_decision: Decision
    ) -> None:
        tribunal = Tribunal(
            agents=agents,
            protocol=StructuredDebate(max_rounds=2),
        )
        result = await tribunal.deliberate(sample_decision)
        assert isinstance(result, TribunalResult)
        assert result.recommendation in sample_decision.option_names
        assert 0 < result.confidence <= 1
        assert result.verification.health_score >= 0
        assert result.memo.recommendation == result.recommendation
        assert result.session_id
        assert result.latency_ms > 0

    @pytest.mark.asyncio
    async def test_full_pipeline_bayesian_agg(
        self, agents: list, sample_decision: Decision
    ) -> None:
        tribunal = Tribunal(
            agents=agents,
            protocol=BayesianAggregation(),
        )
        result = await tribunal.deliberate(sample_decision)
        assert isinstance(result, TribunalResult)
        assert result.recommendation in sample_decision.option_names

    @pytest.mark.asyncio
    async def test_full_pipeline_majority(
        self, three_agents: list, sample_decision: Decision
    ) -> None:
        tribunal = Tribunal(
            agents=three_agents,
            protocol=MajorityJudgment(),
        )
        result = await tribunal.deliberate(sample_decision)
        assert result.recommendation in sample_decision.option_names
        assert len(result.agent_conclusions) == 3

    @pytest.mark.asyncio
    async def test_protocol_chain(
        self, agents: list, sample_decision: Decision
    ) -> None:
        chain = ProtocolChain(steps=[
            StructuredDebate(max_rounds=1),
            BayesianAggregation(),
        ])
        tribunal = Tribunal(agents=agents, protocol=chain)
        result = await tribunal.deliberate(sample_decision)
        assert result.recommendation in sample_decision.option_names
        assert result.protocol_result.rounds_used >= 2

    @pytest.mark.asyncio
    async def test_verification_report(
        self, agents: list, sample_decision: Decision
    ) -> None:
        tribunal = Tribunal(
            agents=agents,
            protocol=StructuredDebate(max_rounds=1),
        )
        result = await tribunal.deliberate(sample_decision)
        v = result.verification
        assert len(v.checks) > 0
        for check in v.checks:
            assert check.name
            assert 0 <= check.score <= 1

    @pytest.mark.asyncio
    async def test_memo_generated(
        self, agents: list, sample_decision: Decision
    ) -> None:
        tribunal = Tribunal(
            agents=agents,
            protocol=StructuredDebate(max_rounds=1),
        )
        result = await tribunal.deliberate(sample_decision)
        md = result.memo.to_markdown()
        assert "Decision Memo" in md
        assert result.recommendation in md

    @pytest.mark.asyncio
    async def test_agent_conclusions_populated(
        self, agents: list, sample_decision: Decision
    ) -> None:
        tribunal = Tribunal(
            agents=agents,
            protocol=BayesianAggregation(),
        )
        result = await tribunal.deliberate(sample_decision)
        assert len(result.agent_conclusions) >= 2
        for aid, conc in result.agent_conclusions.items():
            assert conc.recommendation in sample_decision.option_names
            assert 0 <= conc.confidence <= 1

    @pytest.mark.asyncio
    async def test_shared_llm_client(
        self, agents: list, sample_decision: Decision
    ) -> None:
        tribunal = Tribunal(
            agents=agents,
            protocol=StructuredDebate(max_rounds=1),
        )
        # All agents should share the same LLM client after init
        clients = {id(a._llm) for a in tribunal.agents}
        assert len(clients) == 1
