"""Tests for verdict.agents.domain_expert."""

from __future__ import annotations

import pytest

from verdict.agents.domain_expert import DomainExpert
from verdict.core.decision import Decision, DecisionContext
from verdict.llm.client import LLMClient


class TestDomainExpert:
    @pytest.fixture()
    def agent(self, mock_llm_client: LLMClient) -> DomainExpert:
        a = DomainExpert(
            model="mock",
            agent_id="domain_test",
            domain="finance",
            knowledge_base=[
                "Equity markets tend to outperform bonds over long horizons.",
                "Diversification reduces portfolio volatility without proportional return loss.",
                "Alternative investments provide uncorrelated returns but lower liquidity.",
                "Interest rate hikes typically reduce bond prices.",
                "Conservative allocations preserve capital during downturns.",
            ],
        )
        a.llm = mock_llm_client
        return a

    @pytest.mark.asyncio
    async def test_reason_returns_conclusion(
        self, agent: DomainExpert, sample_decision: Decision
    ) -> None:
        ctx = DecisionContext()
        result = await agent.reason(sample_decision, ctx)
        assert result.recommendation in sample_decision.option_names
        assert result.metadata.get("domain") == "finance"
        assert len(result.reasoning_chain) >= 3

    @pytest.mark.asyncio
    async def test_knowledge_retrieved(
        self, agent: DomainExpert, sample_decision: Decision
    ) -> None:
        ctx = DecisionContext()
        result = await agent.reason(sample_decision, ctx)
        assert len(result.evidence) > 0
        sources = {e.source for e in result.evidence}
        assert any("knowledge_base" in s for s in sources)

    @pytest.mark.asyncio
    async def test_domain_criteria_derived(
        self, agent: DomainExpert, sample_decision: Decision
    ) -> None:
        ctx = DecisionContext()
        result = await agent.reason(sample_decision, ctx)
        criteria = result.metadata.get("criteria", [])
        assert isinstance(criteria, list)

    @pytest.mark.asyncio
    async def test_domain_risks_flagged(
        self, agent: DomainExpert, sample_decision: Decision
    ) -> None:
        ctx = DecisionContext()
        result = await agent.reason(sample_decision, ctx)
        risks = result.metadata.get("domain_risks", [])
        assert isinstance(risks, list)

    @pytest.mark.asyncio
    async def test_evaluate_option(
        self, agent: DomainExpert, sample_decision: Decision
    ) -> None:
        ctx = DecisionContext()
        ev = await agent.evaluate_option("aggressive", sample_decision, ctx)
        assert ev.option_name == "aggressive"
        assert 0 <= ev.score <= 1

    def test_retrieve_keyword_matching(self, agent: DomainExpert) -> None:
        results = agent._retrieve("equity portfolio diversification")
        assert len(results) > 0
        assert any("diversification" in r.lower() for r in results)

    def test_retrieve_no_match(self) -> None:
        agent = DomainExpert(domain="test", knowledge_base=["quantum physics"])
        results = agent._retrieve("basketball championship")
        # "basketball" has no overlap with "quantum physics"
        assert len(results) == 0

    def test_retrieve_empty_kb(self) -> None:
        agent = DomainExpert(domain="test")
        assert agent._retrieve("anything") == []
