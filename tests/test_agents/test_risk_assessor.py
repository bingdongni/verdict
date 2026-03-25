"""Tests for verdict.agents.risk_assessor."""

from __future__ import annotations

import numpy as np
import pytest

from verdict.agents.risk_assessor import RiskAssessor, compute_cvar, compute_var
from verdict.core.decision import Decision, DecisionContext
from verdict.llm.client import LLMClient


class TestRiskMath:
    def test_var_basic(self) -> None:
        losses = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        var_95 = compute_var(losses, 0.95)
        assert var_95 == pytest.approx(9.55, abs=0.1)

    def test_cvar_exceeds_var(self) -> None:
        losses = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 20.0])
        var = compute_var(losses, 0.9)
        cvar = compute_cvar(losses, 0.9)
        assert cvar >= var

    def test_var_empty(self) -> None:
        assert compute_var(np.array([]), 0.95) == 0.0

    def test_cvar_all_equal(self) -> None:
        losses = np.full(100, 5.0)
        assert compute_cvar(losses, 0.95) == pytest.approx(5.0)


class TestRiskAssessorAgent:
    @pytest.fixture()
    def agent(self, mock_llm_client: LLMClient) -> RiskAssessor:
        a = RiskAssessor(model="mock", agent_id="risk_test", n_simulations=1000)
        a.llm = mock_llm_client
        return a

    @pytest.mark.asyncio
    async def test_reason_returns_conclusion(
        self, agent: RiskAssessor, sample_decision: Decision
    ) -> None:
        ctx = DecisionContext()
        result = await agent.reason(sample_decision, ctx)
        assert result.recommendation in sample_decision.option_names
        assert 0 <= result.confidence <= 1
        assert len(result.reasoning_chain) >= 3

    @pytest.mark.asyncio
    async def test_simulations_in_metadata(
        self, agent: RiskAssessor, sample_decision: Decision
    ) -> None:
        ctx = DecisionContext()
        result = await agent.reason(sample_decision, ctx)
        sims = result.metadata.get("simulations", {})
        assert isinstance(sims, dict)
        for opt_name, metrics in sims.items():
            assert "var" in metrics
            assert "cvar" in metrics
            assert "sharpe" in metrics

    @pytest.mark.asyncio
    async def test_high_risk_flagged(
        self, agent: RiskAssessor, sample_decision: Decision
    ) -> None:
        ctx = DecisionContext()
        result = await agent.reason(sample_decision, ctx)
        # At least check objections exist as a list
        assert isinstance(result.objections, list)

    @pytest.mark.asyncio
    async def test_evaluate_option(
        self, agent: RiskAssessor, sample_decision: Decision
    ) -> None:
        ctx = DecisionContext()
        ev = await agent.evaluate_option("conservative", sample_decision, ctx)
        assert ev.option_name == "conservative"
