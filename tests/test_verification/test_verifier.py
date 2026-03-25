"""Tests for verdict.verification.verifier."""

import pytest

from verdict.verification.verifier import DecisionVerifier, VerificationReport
from verdict.types import VerificationStatus


class TestDecisionVerifier:
    @pytest.fixture()
    def verifier(self) -> DecisionVerifier:
        return DecisionVerifier()

    def test_all_checks_pass(self, verifier: DecisionVerifier) -> None:
        report = verifier.verify(
            recommendation="A",
            confidence=0.75,
            option_scores={
                "A": {"agent1": 0.9, "agent2": 0.8},
                "B": {"agent1": 0.4, "agent2": 0.5},
            },
            reasoning_chains=[["Analysed data", "Concluded A is best"]],
            vote_distribution={"A": 3, "B": 1},
            dissent_summary="agent4 favours B due to lower risk",
        )
        assert report.health_score > 0.5
        assert report.passed >= 3
        assert isinstance(report.checks, list)

    def test_pareto_dominated_warns(self, verifier: DecisionVerifier) -> None:
        report = verifier.verify(
            recommendation="B",
            confidence=0.7,
            option_scores={
                "A": {"x": 0.9, "y": 0.8},
                "B": {"x": 0.3, "y": 0.2},
            },
            checks=["pareto_optimality"],
        )
        pareto_check = report.checks[0]
        assert pareto_check.status == VerificationStatus.WARNING
        assert pareto_check.score < 0.6

    def test_calibration_mismatch(self, verifier: DecisionVerifier) -> None:
        report = verifier.verify(
            recommendation="A",
            confidence=0.95,
            option_scores={},
            vote_distribution={"A": 2, "B": 2},  # 50/50 but 95% confidence
            checks=["confidence_calibration"],
        )
        cal = report.checks[0]
        assert cal.status in (VerificationStatus.FAILED, VerificationStatus.WARNING)

    def test_robustness_thin_margin(self, verifier: DecisionVerifier) -> None:
        report = verifier.verify(
            recommendation="A",
            confidence=0.6,
            option_scores={
                "A": {"score": 0.51},
                "B": {"score": 0.50},
            },
            checks=["robustness"],
        )
        rob = report.checks[0]
        assert rob.score < 0.8  # Thin margin → lower robustness

    def test_dissent_missing_fails(self, verifier: DecisionVerifier) -> None:
        report = verifier.verify(
            recommendation="A",
            confidence=0.7,
            option_scores={},
            vote_distribution={"A": 2, "B": 1},
            dissent_summary="",  # Missing dissent despite minority votes
            checks=["dissent_acknowledged"],
        )
        assert report.checks[0].status == VerificationStatus.FAILED

    def test_subset_of_checks(self, verifier: DecisionVerifier) -> None:
        report = verifier.verify(
            recommendation="A",
            confidence=0.7,
            option_scores={"A": {"x": 0.8}, "B": {"x": 0.5}},
            checks=["pareto_optimality"],
        )
        assert len(report.checks) == 1
        assert report.checks[0].name == "pareto_optimality"

    def test_unknown_check_skipped(self, verifier: DecisionVerifier) -> None:
        report = verifier.verify(
            recommendation="A",
            confidence=0.7,
            option_scores={},
            checks=["nonexistent_check"],
        )
        assert report.checks[0].status == VerificationStatus.SKIPPED
