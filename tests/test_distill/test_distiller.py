"""Tests for verdict.distill.distiller."""

from __future__ import annotations

import pytest

from verdict.agents.base import AgentConclusion, OptionEvaluation, ReasoningStep, Objection
from verdict.distill.distiller import DecisionDistiller, DecisionMemo
from verdict.protocols.base import ProtocolResult, VoteRecord
from verdict.verification.verifier import VerificationReport, CheckResult
from verdict.types import VerificationStatus


class TestDecisionDistiller:
    @pytest.fixture()
    def protocol_result(self) -> ProtocolResult:
        return ProtocolResult(
            protocol_id="test_debate",
            recommendation="balanced",
            confidence=0.78,
            vote_record=[
                VoteRecord(agent_id="a1", option="balanced", confidence=0.8),
                VoteRecord(agent_id="a2", option="aggressive", confidence=0.6),
            ],
            dissent_summary="a2 favours aggressive for higher returns",
            convergence_history=[0.5, 0.7, 0.78],
            rounds_used=3,
            agent_conclusions={
                "a1": AgentConclusion(
                    agent_id="a1",
                    recommendation="balanced",
                    confidence=0.8,
                    reasoning_chain=[
                        ReasoningStep(step_number=1, description="Analysis", conclusion="Lower risk"),
                        ReasoningStep(step_number=2, description="Evaluation", conclusion="Best Sharpe ratio"),
                    ],
                    option_evaluations=[
                        OptionEvaluation(option_name="balanced", score=0.8, risk_level=0.3),
                        OptionEvaluation(option_name="aggressive", score=0.6, risk_level=0.7),
                    ],
                ),
                "a2": AgentConclusion(
                    agent_id="a2",
                    recommendation="aggressive",
                    confidence=0.6,
                    reasoning_chain=[
                        ReasoningStep(step_number=1, description="Risk analysis", conclusion="High return potential"),
                    ],
                    objections=[
                        Objection(target_option="balanced", statement="Too conservative for growth phase"),
                    ],
                    option_evaluations=[
                        OptionEvaluation(option_name="balanced", score=0.5, risk_level=0.3),
                        OptionEvaluation(option_name="aggressive", score=0.7, risk_level=0.7),
                    ],
                ),
            },
        )

    @pytest.fixture()
    def verification(self) -> VerificationReport:
        return VerificationReport(
            health_score=0.82,
            checks=[
                CheckResult(name="pareto_optimality", status=VerificationStatus.PASSED, score=1.0),
                CheckResult(name="robustness", status=VerificationStatus.PASSED, score=0.7),
            ],
        )

    def test_distill_produces_memo(
        self, protocol_result: ProtocolResult, verification: VerificationReport
    ) -> None:
        distiller = DecisionDistiller()
        memo = distiller.distill("Test Decision", protocol_result, verification)
        assert memo.recommendation == "balanced"
        assert memo.confidence == pytest.approx(0.78)
        assert memo.verification_score == pytest.approx(0.82)
        assert memo.title == "Test Decision"

    def test_key_arguments_populated(self, protocol_result: ProtocolResult) -> None:
        distiller = DecisionDistiller()
        memo = distiller.distill("Test", protocol_result)
        assert len(memo.key_arguments) > 0

    def test_dissent_extracted(self, protocol_result: ProtocolResult) -> None:
        distiller = DecisionDistiller()
        memo = distiller.distill("Test", protocol_result)
        assert len(memo.key_dissent) > 0

    def test_risk_summary_present(self, protocol_result: ProtocolResult) -> None:
        distiller = DecisionDistiller()
        memo = distiller.distill("Test", protocol_result)
        assert "risk" in memo.risk_summary.lower() or "Risk" in memo.risk_summary

    def test_next_steps_present(self, protocol_result: ProtocolResult) -> None:
        distiller = DecisionDistiller()
        memo = distiller.distill("Test", protocol_result)
        assert len(memo.next_steps) > 0

    def test_to_markdown(self, protocol_result: ProtocolResult, verification: VerificationReport) -> None:
        distiller = DecisionDistiller()
        memo = distiller.distill("Test Decision", protocol_result, verification)
        md = memo.to_markdown()
        assert "# Decision Memo" in md
        assert "balanced" in md
        assert "Key Arguments" in md

    def test_no_verification(self, protocol_result: ProtocolResult) -> None:
        distiller = DecisionDistiller()
        memo = distiller.distill("Test", protocol_result, None)
        assert memo.verification_score == 0.0
