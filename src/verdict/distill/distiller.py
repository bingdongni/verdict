"""Decision distillation — compress multi-round deliberation into actionable memos."""

from __future__ import annotations

from pydantic import BaseModel, Field

from verdict.logging import get_logger
from verdict.protocols.base import ProtocolResult
from verdict.types import JsonDict, OptionName, Probability
from verdict.verification.verifier import VerificationReport

log = get_logger(__name__)


class DecisionMemo(BaseModel):
    """Executive-ready summary of a tribunal decision.

    Attributes:
        title: Decision name.
        recommendation: Chosen option.
        confidence: Aggregate confidence.
        key_arguments: Top 3-5 reasons supporting the recommendation.
        key_dissent: Top objections from minority agents.
        risk_summary: One-paragraph risk assessment.
        verification_score: Health score from the verifier.
        next_steps: Suggested follow-up actions.
    """

    title: str
    recommendation: OptionName
    confidence: Probability = Field(ge=0, le=1)
    key_arguments: list[str] = Field(default_factory=list)
    key_dissent: list[str] = Field(default_factory=list)
    risk_summary: str = ""
    verification_score: float = 0.0
    next_steps: list[str] = Field(default_factory=list)
    metadata: JsonDict = Field(default_factory=dict)

    def to_markdown(self) -> str:
        lines = [
            f"# Decision Memo: {self.title}",
            "",
            f"**Recommendation:** {self.recommendation}",
            f"**Confidence:** {self.confidence:.0%}",
            f"**Verification Score:** {self.verification_score:.0%}",
            "",
            "## Key Arguments",
        ]
        for i, arg in enumerate(self.key_arguments, 1):
            lines.append(f"{i}. {arg}")
        if self.key_dissent:
            lines.append("")
            lines.append("## Dissenting Views")
            for d in self.key_dissent:
                lines.append(f"- {d}")
        if self.risk_summary:
            lines.append("")
            lines.append("## Risk Assessment")
            lines.append(self.risk_summary)
        if self.next_steps:
            lines.append("")
            lines.append("## Next Steps")
            for s in self.next_steps:
                lines.append(f"- {s}")
        return "\n".join(lines)


class DecisionDistiller:
    """Compress the full tribunal output into a concise decision memo."""

    def distill(
        self,
        decision_name: str,
        protocol_result: ProtocolResult,
        verification: VerificationReport | None = None,
    ) -> DecisionMemo:
        """Extract key insights from the deliberation results.

        Args:
            decision_name: Human-readable decision title.
            protocol_result: Output from the completed protocol.
            verification: Optional verification report for health score.

        Returns:
            A ``DecisionMemo`` ready for human consumption.
        """
        key_args = self._extract_key_arguments(protocol_result)
        key_dissent = self._extract_dissent(protocol_result)
        risk = self._summarise_risk(protocol_result)
        steps = self._suggest_next_steps(protocol_result)

        return DecisionMemo(
            title=decision_name,
            recommendation=protocol_result.recommendation,
            confidence=protocol_result.confidence,
            key_arguments=key_args,
            key_dissent=key_dissent,
            risk_summary=risk,
            verification_score=verification.health_score if verification else 0.0,
            next_steps=steps,
        )

    def _extract_key_arguments(self, result: ProtocolResult) -> list[str]:
        args: list[str] = []
        for aid, conclusion in result.agent_conclusions.items():
            if conclusion.recommendation == result.recommendation:
                for step in conclusion.reasoning_chain[-3:]:
                    if step.conclusion and len(step.conclusion) > 10:
                        args.append(f"[{aid}] {step.conclusion}")
                break
        if not args:
            for aid, conclusion in result.agent_conclusions.items():
                if conclusion.recommendation == result.recommendation and conclusion.evidence:
                    for ev in conclusion.evidence[:2]:
                        args.append(ev.statement)
                    break
        return args[:5]

    def _extract_dissent(self, result: ProtocolResult) -> list[str]:
        parts = []
        if result.dissent_summary and result.dissent_summary.lower() != "unanimous":
            parts.append(result.dissent_summary)
        for aid, conclusion in result.agent_conclusions.items():
            if conclusion.recommendation != result.recommendation:
                for obj in conclusion.objections[:2]:
                    parts.append(f"[{aid}] {obj.statement}")
        return parts[:5]

    def _summarise_risk(self, result: ProtocolResult) -> str:
        risk_scores: list[float] = []
        for conclusion in result.agent_conclusions.values():
            for ev in conclusion.option_evaluations:
                if ev.option_name == result.recommendation:
                    risk_scores.append(ev.risk_level)
        if not risk_scores:
            return "Risk data unavailable."
        avg_risk = sum(risk_scores) / len(risk_scores)
        if avg_risk < 0.3:
            level = "Low"
        elif avg_risk < 0.6:
            level = "Moderate"
        else:
            level = "High"
        return f"{level} risk (average score: {avg_risk:.2f} across {len(risk_scores)} assessments)."

    def _suggest_next_steps(self, result: ProtocolResult) -> list[str]:
        steps: list[str] = []
        if result.confidence < 0.6:
            steps.append("Gather additional evidence before committing")
        if result.rounds_used >= 4:
            steps.append("Consider whether the deliberation surfaced all perspectives")
        dissent_count = sum(
            1 for v in result.vote_record if v.option != result.recommendation
        )
        if dissent_count > 0:
            steps.append(f"Address {dissent_count} dissenting position(s)")
        steps.append("Review the full audit trail for compliance documentation")
        return steps
