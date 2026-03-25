"""Tests for verdict.protocols.majority."""

from __future__ import annotations

import pytest

from verdict.agents.bayesian import BayesianReasoner
from verdict.agents.advocate import DevilsAdvocate
from verdict.agents.game_theorist import GameTheorist
from verdict.core.decision import Decision
from verdict.llm.client import LLMClient
from verdict.protocols.majority import MajorityJudgment


class TestMajorityJudgment:
    @pytest.fixture()
    def agents(self, mock_llm_client: LLMClient) -> list:
        a1 = BayesianReasoner(model="mock", agent_id="mj_1")
        a1.llm = mock_llm_client
        a2 = DevilsAdvocate(model="mock", agent_id="mj_2")
        a2.llm = mock_llm_client
        a3 = GameTheorist(model="mock", agent_id="mj_3")
        a3.llm = mock_llm_client
        return [a1, a2, a3]

    @pytest.mark.asyncio
    async def test_produces_result(
        self, agents: list, sample_decision: Decision
    ) -> None:
        proto = MajorityJudgment()
        result = await proto.execute(sample_decision, agents)
        assert result.recommendation in sample_decision.option_names
        assert len(result.agent_conclusions) == 3

    @pytest.mark.asyncio
    async def test_median_grades_in_metadata(
        self, agents: list, sample_decision: Decision
    ) -> None:
        proto = MajorityJudgment()
        result = await proto.execute(sample_decision, agents)
        grades = result.metadata.get("median_grades", {})
        assert len(grades) == len(sample_decision.options)
        for name, score in grades.items():
            assert 0 <= score <= 1

    @pytest.mark.asyncio
    async def test_all_grades_recorded(
        self, agents: list, sample_decision: Decision
    ) -> None:
        proto = MajorityJudgment()
        result = await proto.execute(sample_decision, agents)
        all_grades = result.metadata.get("all_grades", {})
        for opt_name, scores in all_grades.items():
            assert len(scores) == 3  # one grade per agent

    @pytest.mark.asyncio
    async def test_protocol_id(
        self, agents: list, sample_decision: Decision
    ) -> None:
        proto = MajorityJudgment()
        result = await proto.execute(sample_decision, agents)
        assert result.protocol_id == "majority_judgment"
        assert result.rounds_used == 1

    @pytest.mark.asyncio
    async def test_confidence_is_median(
        self, agents: list, sample_decision: Decision
    ) -> None:
        proto = MajorityJudgment()
        result = await proto.execute(sample_decision, agents)
        medians = result.metadata["median_grades"]
        assert result.confidence == medians[result.recommendation]

    @pytest.mark.asyncio
    async def test_vote_record_populated(
        self, agents: list, sample_decision: Decision
    ) -> None:
        proto = MajorityJudgment()
        result = await proto.execute(sample_decision, agents)
        assert len(result.vote_record) == 3
        for v in result.vote_record:
            assert v.option in sample_decision.option_names
