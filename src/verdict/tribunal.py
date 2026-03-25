"""Tribunal — the top-level orchestrator for verdict decision sessions.

A ``Tribunal`` composes agents, protocols, verification, audit, and
distillation into a single ``deliberate()`` call that produces a
fully verified, audited, and distilled decision recommendation.
"""

from __future__ import annotations

import time
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from verdict.agents.base import AgentConclusion, ReasoningAgent
from verdict.audit.trail import AuditTrail
from verdict.config import VerdictSettings, get_settings
from verdict.core.decision import Decision
from verdict.distill.distiller import DecisionDistiller, DecisionMemo
from verdict.exceptions import ProtocolError, VerdictError
from verdict.llm.client import LLMClient, TokenTracker
from verdict.logging import get_logger
from verdict.protocols.base import DeliberationProtocol, ProtocolResult
from verdict.types import AgentId, EventType, JsonDict, OptionName, SessionId
from verdict.verification.verifier import DecisionVerifier, VerificationReport

log = get_logger(__name__)


class TribunalResult(BaseModel):
    """Complete output of a Tribunal deliberation session.

    Attributes:
        session_id: Unique identifier for this session.
        decision_name: Name of the decision that was analysed.
        recommendation: The collectively chosen option.
        confidence: Aggregate confidence in the recommendation.
        protocol_result: Full protocol output including votes and convergence.
        verification: Decision quality verification report.
        memo: Executive summary of the decision.
        agent_conclusions: Per-agent reasoning conclusions.
        total_tokens: Total LLM tokens consumed.
        latency_ms: Total wall-clock time in milliseconds.
        metadata: Session-level extras.
    """

    session_id: str
    decision_name: str
    recommendation: OptionName
    confidence: float = Field(ge=0, le=1)
    protocol_result: ProtocolResult
    verification: VerificationReport
    memo: DecisionMemo
    agent_conclusions: dict[AgentId, AgentConclusion] = Field(default_factory=dict)
    total_tokens: int = 0
    latency_ms: float = 0.0
    metadata: JsonDict = Field(default_factory=dict)


class Tribunal:
    """Orchestrate a complete decision deliberation session.

    Composes:
    - ``Decision`` (what to decide)
    - ``ReasoningAgent`` list (who reasons)
    - ``DeliberationProtocol`` (how they interact)
    - ``DecisionVerifier`` (quality assurance)
    - ``AuditTrail`` (compliance record)
    - ``DecisionDistiller`` (executive summary)

    Example::

        tribunal = Tribunal(
            agents=[BayesianReasoner(model="gpt-4o"), DevilsAdvocate(model="gpt-4o")],
            protocol=StructuredDebate(max_rounds=3),
        )
        result = await tribunal.deliberate(decision)
        print(result.recommendation, result.confidence)
    """

    def __init__(
        self,
        *,
        agents: list[ReasoningAgent],
        protocol: DeliberationProtocol,
        verifier: DecisionVerifier | None = None,
        distiller: DecisionDistiller | None = None,
        settings: VerdictSettings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._token_tracker = TokenTracker(self._settings.llm.token_budget_per_session)
        self._llm_client = LLMClient(
            settings=self._settings,
            token_tracker=self._token_tracker,
        )
        self.agents = agents
        self.protocol = protocol
        self.verifier = verifier or DecisionVerifier()
        self.distiller = distiller or DecisionDistiller()

        # Inject shared LLM client into all agents
        for agent in self.agents:
            agent.llm = self._llm_client

    async def deliberate(self, decision: Decision) -> TribunalResult:
        """Run a complete deliberation session.

        Args:
            decision: The decision problem to analyse.

        Returns:
            A ``TribunalResult`` with recommendation, verification, and audit trail.

        Raises:
            VerdictError: On any unrecoverable failure.
        """
        session_id = uuid4().hex[:16]
        trail = AuditTrail(session_id=session_id)
        t0 = time.perf_counter()

        trail.record(
            EventType.SESSION_START,
            summary=f"Session started for '{decision.name}'",
            detail={"options": decision.option_names, "agent_count": len(self.agents)},
        )

        log.info(
            "tribunal_start",
            session=session_id,
            decision=decision.name,
            agents=len(self.agents),
            protocol=self.protocol.protocol_id,
        )

        # Phase 1: Execute the deliberation protocol
        try:
            protocol_result = await self.protocol.execute(decision, self.agents)
        except ProtocolError:
            raise
        except Exception as exc:
            trail.record(EventType.ERROR, summary=str(exc))
            raise VerdictError(f"Deliberation failed: {exc}") from exc

        trail.record(
            EventType.DECISION_MADE,
            summary=f"Recommendation: {protocol_result.recommendation}",
            detail={
                "confidence": protocol_result.confidence,
                "rounds": protocol_result.rounds_used,
            },
        )

        # Phase 2: Verification
        option_scores = self._collect_option_scores(protocol_result)
        reasoning_chains = self._collect_reasoning_chains(protocol_result)
        vote_dist = self._collect_vote_distribution(protocol_result)

        verification = self.verifier.verify(
            recommendation=protocol_result.recommendation,
            confidence=protocol_result.confidence,
            option_scores=option_scores,
            reasoning_chains=reasoning_chains,
            vote_distribution=vote_dist,
            dissent_summary=protocol_result.dissent_summary,
        )

        trail.record(
            EventType.VERIFICATION_CHECK,
            summary=f"Verification score: {verification.health_score:.2f}",
            detail={
                "passed": verification.passed,
                "failed": verification.failed,
                "warnings": verification.warnings,
            },
        )

        # Phase 3: Distillation
        memo = self.distiller.distill(
            decision_name=decision.name,
            protocol_result=protocol_result,
            verification=verification,
        )

        elapsed = (time.perf_counter() - t0) * 1000

        trail.record(
            EventType.SESSION_END,
            summary=f"Session completed in {elapsed:.0f}ms",
            detail={"total_tokens": self._token_tracker.used},
        )

        log.info(
            "tribunal_complete",
            session=session_id,
            recommendation=protocol_result.recommendation,
            confidence=protocol_result.confidence,
            health_score=verification.health_score,
            tokens=self._token_tracker.used,
            latency_ms=round(elapsed, 1),
        )

        return TribunalResult(
            session_id=session_id,
            decision_name=decision.name,
            recommendation=protocol_result.recommendation,
            confidence=protocol_result.confidence,
            protocol_result=protocol_result,
            verification=verification,
            memo=memo,
            agent_conclusions=protocol_result.agent_conclusions,
            total_tokens=self._token_tracker.used,
            latency_ms=elapsed,
        )

    def _collect_option_scores(
        self, result: ProtocolResult
    ) -> dict[OptionName, dict[str, float]]:
        scores: dict[OptionName, dict[str, float]] = {}
        for conclusion in result.agent_conclusions.values():
            for ev in conclusion.option_evaluations:
                if ev.option_name not in scores:
                    scores[ev.option_name] = {}
                scores[ev.option_name][conclusion.agent_id] = ev.score
        return scores

    def _collect_reasoning_chains(
        self, result: ProtocolResult
    ) -> list[list[str]]:
        chains: list[list[str]] = []
        for conclusion in result.agent_conclusions.values():
            chain = [step.conclusion for step in conclusion.reasoning_chain]
            if chain:
                chains.append(chain)
        return chains

    def _collect_vote_distribution(
        self, result: ProtocolResult
    ) -> dict[OptionName, int]:
        dist: dict[OptionName, int] = {}
        for vote in result.vote_record:
            dist[vote.option] = dist.get(vote.option, 0) + 1
        return dist
