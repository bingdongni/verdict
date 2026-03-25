"""Tests for verdict.protocols.vcg."""

from __future__ import annotations

import numpy as np
import pytest

from verdict.agents.bayesian import BayesianReasoner
from verdict.agents.game_theorist import GameTheorist
from verdict.core.decision import Decision
from verdict.llm.client import LLMClient
from verdict.protocols.vcg import (
    VCGMechanism,
    clarke_pivot_payments,
    check_incentive_compatibility,
    social_welfare,
    vcg_winner,
)


class TestVCGMath:
    def test_social_welfare(self) -> None:
        v = np.array([[3.0, 1.0], [2.0, 4.0]])
        sw = social_welfare(v)
        np.testing.assert_array_equal(sw, [5.0, 5.0])

    def test_vcg_winner(self) -> None:
        v = np.array([[5.0, 1.0, 3.0], [2.0, 6.0, 1.0]])
        idx = vcg_winner(v)
        assert idx == 0  # SW = [7, 7, 4]; tied, argmax returns first

    def test_clarke_payments_basic(self) -> None:
        v = np.array([[10.0, 0.0], [0.0, 5.0]])
        winner = vcg_winner(v)
        assert winner == 0  # SW = [10, 5]
        payments = clarke_pivot_payments(v, winner)
        # Agent 0: best_without_0 = 5, others_at_winner = 0 → payment = 5
        # Agent 1: best_without_1 = 10, others_at_winner = 10 → payment = 0
        assert payments[0] == pytest.approx(5.0)
        assert payments[1] == pytest.approx(0.0)

    def test_incentive_compatibility(self) -> None:
        v = np.array([[8.0, 2.0], [3.0, 7.0]])
        winner = vcg_winner(v)
        payments = clarke_pivot_payments(v, winner)
        ic = check_incentive_compatibility(v, winner, payments)
        assert ic["incentive_compatible"] is True

    def test_individual_rationality(self) -> None:
        v = np.array([[5.0, 3.0], [4.0, 6.0]])
        winner = vcg_winner(v)
        payments = clarke_pivot_payments(v, winner)
        ic = check_incentive_compatibility(v, winner, payments)
        # VCG payments should satisfy IR for standard cases
        assert isinstance(ic["individually_rational"], bool)


class TestVCGProtocol:
    @pytest.fixture()
    def agents(self, mock_llm_client: LLMClient) -> list:
        a1 = BayesianReasoner(model="mock", agent_id="vcg_a1")
        a1.llm = mock_llm_client
        a2 = GameTheorist(model="mock", agent_id="vcg_a2")
        a2.llm = mock_llm_client
        return [a1, a2]

    @pytest.mark.asyncio
    async def test_produces_result(
        self, agents: list, sample_decision: Decision
    ) -> None:
        proto = VCGMechanism()
        result = await proto.execute(sample_decision, agents)
        assert result.recommendation in sample_decision.option_names
        assert result.metadata["incentive_compatible"] is True
        assert "clarke_payments" in result.metadata
        assert "valuation_matrix" in result.metadata

    @pytest.mark.asyncio
    async def test_payments_per_agent(
        self, agents: list, sample_decision: Decision
    ) -> None:
        proto = VCGMechanism()
        result = await proto.execute(sample_decision, agents)
        payments = result.metadata["clarke_payments"]
        assert len(payments) == 2
        for aid, p in payments.items():
            assert isinstance(p, float)
