"""Decision quality verification — the gateway to trustworthy AI decisions."""

from __future__ import annotations

from pydantic import BaseModel, Field

from verdict.logging import get_logger
from verdict.types import JsonDict, OptionName, Score, VerificationStatus
from verdict.verification.pareto import check_pareto_optimality

log = get_logger(__name__)


class CheckResult(BaseModel):
    """Outcome of a single verification check."""

    name: str
    status: VerificationStatus
    score: Score = Field(ge=0, le=1)
    detail: str = ""
    metadata: JsonDict = Field(default_factory=dict)


class VerificationReport(BaseModel):
    """Aggregate report from all verification checks.

    Attributes:
        health_score: Weighted average of check scores [0, 1].
        checks: Individual check results.
        passed: Count of passed checks.
        failed: Count of failed checks.
        warnings: Count of warnings.
    """

    health_score: Score = Field(ge=0, le=1)
    checks: list[CheckResult] = Field(default_factory=list)

    @property
    def passed(self) -> int:
        return sum(1 for c in self.checks if c.status == VerificationStatus.PASSED)

    @property
    def failed(self) -> int:
        return sum(1 for c in self.checks if c.status == VerificationStatus.FAILED)

    @property
    def warnings(self) -> int:
        return sum(1 for c in self.checks if c.status == VerificationStatus.WARNING)

    @property
    def all_passed(self) -> bool:
        return all(c.status in (VerificationStatus.PASSED, VerificationStatus.SKIPPED) for c in self.checks)


class DecisionVerifier:
    """Run a suite of quality checks on a tribunal result.

    Available checks:
    - ``logical_consistency``: reasoning chain has no contradictions.
    - ``pareto_optimality``: recommendation sits on the Pareto frontier.
    - ``confidence_calibration``: confidence aligns with vote distribution.
    - ``robustness``: small perturbations don't flip the recommendation.
    - ``dissent_acknowledged``: minority views are documented.
    """

    _WEIGHTS: dict[str, float] = {
        "logical_consistency": 0.25,
        "pareto_optimality": 0.25,
        "confidence_calibration": 0.15,
        "robustness": 0.20,
        "dissent_acknowledged": 0.15,
    }

    ALL_CHECKS = list(_WEIGHTS.keys())

    def verify(
        self,
        recommendation: OptionName,
        confidence: float,
        option_scores: dict[OptionName, dict[str, float]],
        reasoning_chains: list[list[str]] | None = None,
        vote_distribution: dict[OptionName, int] | None = None,
        dissent_summary: str = "",
        checks: list[str] | None = None,
    ) -> VerificationReport:
        """Execute the requested checks and return an aggregate report.

        Args:
            recommendation: The option chosen by the tribunal.
            confidence: Aggregate confidence score.
            option_scores: Per-option, per-objective normalised scores.
            reasoning_chains: List of reasoning step conclusions per agent.
            vote_distribution: Votes per option from the final round.
            dissent_summary: Textual summary of dissenting views.
            checks: Subset of check names to run (default: all).
        """
        selected = checks or self.ALL_CHECKS
        results: list[CheckResult] = []

        for name in selected:
            if name == "logical_consistency":
                results.append(self._check_consistency(reasoning_chains))
            elif name == "pareto_optimality":
                results.append(self._check_pareto(recommendation, option_scores))
            elif name == "confidence_calibration":
                results.append(self._check_calibration(confidence, vote_distribution))
            elif name == "robustness":
                results.append(self._check_robustness(recommendation, option_scores))
            elif name == "dissent_acknowledged":
                results.append(self._check_dissent(dissent_summary, vote_distribution))
            else:
                results.append(CheckResult(
                    name=name,
                    status=VerificationStatus.SKIPPED,
                    score=0.0,
                    detail=f"Unknown check: {name}",
                ))

        total_weight = sum(self._WEIGHTS.get(c.name, 0.1) for c in results if c.status != VerificationStatus.SKIPPED)
        if total_weight > 0:
            health = sum(
                self._WEIGHTS.get(c.name, 0.1) * c.score
                for c in results
                if c.status != VerificationStatus.SKIPPED
            ) / total_weight
        else:
            health = 0.0

        return VerificationReport(health_score=health, checks=results)

    def _check_consistency(self, chains: list[list[str]] | None) -> CheckResult:
        if not chains:
            return CheckResult(
                name="logical_consistency",
                status=VerificationStatus.SKIPPED,
                score=0.5,
                detail="No reasoning chains provided",
            )
        contradiction_count = 0
        for chain in chains:
            for i, step in enumerate(chain):
                lower = step.lower()
                for j in range(i + 1, len(chain)):
                    later = chain[j].lower()
                    if ("not " in later and step[:20].lower() in later) or (
                        "however" in later and "contradicts" in later
                    ):
                        contradiction_count += 1

        score = max(0.0, 1.0 - contradiction_count * 0.2)
        status = VerificationStatus.PASSED if score >= 0.7 else (
            VerificationStatus.WARNING if score >= 0.4 else VerificationStatus.FAILED
        )
        return CheckResult(
            name="logical_consistency",
            status=status,
            score=score,
            detail=f"Found {contradiction_count} potential contradictions",
        )

    def _check_pareto(
        self, recommendation: OptionName, scores: dict[OptionName, dict[str, float]]
    ) -> CheckResult:
        if not scores:
            return CheckResult(
                name="pareto_optimality",
                status=VerificationStatus.SKIPPED,
                score=0.5,
                detail="No option scores provided",
            )
        report = check_pareto_optimality(recommendation, scores)
        if report.target_on_frontier:
            return CheckResult(
                name="pareto_optimality",
                status=VerificationStatus.PASSED,
                score=1.0,
                detail=f"'{recommendation}' is on the Pareto frontier",
                metadata={"frontier_size": len(report.frontier)},
            )
        nearest = report.nearest_frontier_point
        suggestions = report.improvement_suggestions
        return CheckResult(
            name="pareto_optimality",
            status=VerificationStatus.WARNING,
            score=0.4,
            detail=(
                f"'{recommendation}' is Pareto-dominated. "
                f"Nearest frontier: '{nearest.option if nearest else '?'}'"
            ),
            metadata={"suggestions": suggestions},
        )

    def _check_calibration(
        self, confidence: float, votes: dict[OptionName, int] | None
    ) -> CheckResult:
        if not votes:
            return CheckResult(
                name="confidence_calibration",
                status=VerificationStatus.SKIPPED,
                score=0.5,
                detail="No vote distribution provided",
            )
        total = sum(votes.values())
        if total == 0:
            return CheckResult(
                name="confidence_calibration",
                status=VerificationStatus.SKIPPED,
                score=0.5,
            )
        max_share = max(votes.values()) / total
        gap = abs(confidence - max_share)
        score = max(0.0, 1.0 - gap * 2)
        status = VerificationStatus.PASSED if gap < 0.15 else (
            VerificationStatus.WARNING if gap < 0.3 else VerificationStatus.FAILED
        )
        return CheckResult(
            name="confidence_calibration",
            status=status,
            score=score,
            detail=f"Confidence {confidence:.2f} vs vote share {max_share:.2f} (gap {gap:.2f})",
        )

    def _check_robustness(
        self, recommendation: OptionName, scores: dict[OptionName, dict[str, float]]
    ) -> CheckResult:
        if not scores or recommendation not in scores:
            return CheckResult(
                name="robustness",
                status=VerificationStatus.SKIPPED,
                score=0.5,
            )
        rec_avg = _avg_score(scores[recommendation])
        runner_up = max(
            (name for name in scores if name != recommendation),
            key=lambda n: _avg_score(scores[n]),
            default=None,
        )
        if runner_up is None:
            return CheckResult(name="robustness", status=VerificationStatus.PASSED, score=1.0)

        margin = rec_avg - _avg_score(scores[runner_up])
        score = min(1.0, max(0.0, margin * 5 + 0.5))
        status = VerificationStatus.PASSED if margin > 0.1 else (
            VerificationStatus.WARNING if margin > 0.02 else VerificationStatus.FAILED
        )
        return CheckResult(
            name="robustness",
            status=status,
            score=score,
            detail=f"Margin over runner-up ('{runner_up}'): {margin:.3f}",
        )

    def _check_dissent(
        self, dissent: str, votes: dict[OptionName, int] | None
    ) -> CheckResult:
        has_dissent = bool(dissent and dissent.lower() != "unanimous")
        has_minority = votes is not None and len([v for v in votes.values() if v > 0]) > 1
        if has_minority and not has_dissent:
            return CheckResult(
                name="dissent_acknowledged",
                status=VerificationStatus.FAILED,
                score=0.2,
                detail="Minority votes exist but no dissent summary provided",
            )
        if has_minority and has_dissent:
            return CheckResult(
                name="dissent_acknowledged",
                status=VerificationStatus.PASSED,
                score=1.0,
                detail="Dissent documented",
            )
        return CheckResult(
            name="dissent_acknowledged",
            status=VerificationStatus.PASSED,
            score=1.0,
            detail="Unanimous — no dissent to acknowledge",
        )


def _avg_score(scores: dict[str, float]) -> float:
    vals = list(scores.values())
    return sum(vals) / len(vals) if vals else 0.0
