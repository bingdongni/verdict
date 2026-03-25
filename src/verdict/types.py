"""Global type definitions shared across all verdict modules."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, TypeAlias
from uuid import UUID


AgentId: TypeAlias = str
ProtocolId: TypeAlias = str
DecisionId: TypeAlias = UUID
SessionId: TypeAlias = UUID

OptionName: TypeAlias = str
ObjectiveName: TypeAlias = str
StakeholderName: TypeAlias = str


class Direction(StrEnum):
    """Optimization direction for an objective."""

    MAXIMIZE = "maximize"
    MINIMIZE = "minimize"


class Confidence(StrEnum):
    """Discretized confidence level for qualitative display."""

    VERY_LOW = "very_low"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    VERY_HIGH = "very_high"

    @classmethod
    def from_score(cls, score: float) -> Confidence:
        """Map a continuous [0,1] score to a discrete confidence band."""
        if score < 0.0 or score > 1.0:
            msg = f"Score must be in [0, 1], got {score}"
            raise ValueError(msg)
        if score < 0.2:
            return cls.VERY_LOW
        if score < 0.4:
            return cls.LOW
        if score < 0.6:
            return cls.MEDIUM
        if score < 0.8:
            return cls.HIGH
        return cls.VERY_HIGH


ModelName: TypeAlias = str
TokenCount: TypeAlias = int


class Role(StrEnum):
    """Chat message role."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class EventType(StrEnum):
    """Audit event categories emitted during deliberation."""

    AGENT_REASONING = "agent_reasoning"
    AGENT_CONCLUSION = "agent_conclusion"
    PROTOCOL_ROUND = "protocol_round"
    BELIEF_UPDATE = "belief_update"
    VOTE_CAST = "vote_cast"
    OBJECTION_RAISED = "objection_raised"
    CONSENSUS_REACHED = "consensus_reached"
    VERIFICATION_CHECK = "verification_check"
    DECISION_MADE = "decision_made"
    SEARCH_EXPANSION = "search_expansion"
    SEARCH_EVALUATION = "search_evaluation"
    SESSION_START = "session_start"
    SESSION_END = "session_end"
    ERROR = "error"


NodeValue: TypeAlias = float
VisitCount: TypeAlias = int
ExplorationWeight: TypeAlias = float

JsonDict: TypeAlias = dict[str, Any]
Probability: TypeAlias = float
Score: TypeAlias = float


class VerificationStatus(StrEnum):
    """Outcome of a single verification check."""

    PASSED = "passed"
    FAILED = "failed"
    WARNING = "warning"
    SKIPPED = "skipped"


class ProtocolPhase(StrEnum):
    """Phase of a deliberation protocol."""

    INITIALIZATION = "initialization"
    INDEPENDENT_ANALYSIS = "independent_analysis"
    DELIBERATION = "deliberation"
    AGGREGATION = "aggregation"
    FINALIZATION = "finalization"
