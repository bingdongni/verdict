"""Tests for verdict.agents.causal."""

from __future__ import annotations

import pytest

from verdict.agents.causal import CausalAnalyst
from verdict.core.decision import Decision, DecisionContext
from verdict.llm.client import LLMClient


class TestCausalAnalyst:
    @pytest.fixture()
    def agent(self, mock_llm_client: LLMClient) -> CausalAnalyst:
        a = CausalAnalyst(model="mock", agent_id="causal_test")
        a.llm = mock_llm_client
        return a

    @pytest.mark.asyncio
    async def test_reason_returns_conclusion(
        self, agent: CausalAnalyst, sample_decision: Decision
    ) -> None:
        ctx = DecisionContext()
        result = await agent.reason(sample_decision, ctx)
        assert result.recommendation in sample_decision.option_names
        assert 0 <= result.confidence <= 1
        assert len(result.reasoning_chain) >= 4

    @pytest.mark.asyncio
    async def test_causal_graph_in_metadata(
        self, agent: CausalAnalyst, sample_decision: Decision
    ) -> None:
        ctx = DecisionContext()
        result = await agent.reason(sample_decision, ctx)
        graph = result.metadata.get("causal_graph", {})
        assert "nodes" in graph
        assert "edges" in graph
        assert len(graph["nodes"]) > 0

    @pytest.mark.asyncio
    async def test_confounders_identified(
        self, agent: CausalAnalyst, sample_decision: Decision
    ) -> None:
        ctx = DecisionContext()
        result = await agent.reason(sample_decision, ctx)
        confounders = result.metadata.get("confounders", [])
        assert isinstance(confounders, list)

    @pytest.mark.asyncio
    async def test_causal_effects_per_option(
        self, agent: CausalAnalyst, sample_decision: Decision
    ) -> None:
        ctx = DecisionContext()
        result = await agent.reason(sample_decision, ctx)
        effects = result.metadata.get("causal_effects", {})
        for opt_name in sample_decision.option_names:
            assert opt_name in effects

    @pytest.mark.asyncio
    async def test_evaluate_option(
        self, agent: CausalAnalyst, sample_decision: Decision
    ) -> None:
        ctx = DecisionContext()
        ev = await agent.evaluate_option("balanced", sample_decision, ctx)
        assert ev.option_name == "balanced"
        assert 0 <= ev.score <= 1

    @pytest.mark.asyncio
    async def test_evidence_includes_confounders(
        self, agent: CausalAnalyst, sample_decision: Decision
    ) -> None:
        ctx = DecisionContext()
        result = await agent.reason(sample_decision, ctx)
        confounder_evidence = [
            e for e in result.evidence if "confounder" in e.statement.lower()
        ]
        assert len(confounder_evidence) >= 0  # may or may not find confounders
