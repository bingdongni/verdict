"""Abstract base class for deliberation protocols."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

from pydantic import BaseModel, Field

from verdict.agents.base import AgentConclusion, ReasoningAgent
from verdict.core.decision import Decision, DecisionContext
from verdict.logging import get_logger
from verdict.types import AgentId, JsonDict, OptionName, Probability, ProtocolId, Score

log = get_logger(__name__)


class VoteRecord(BaseModel):
    """Record of a single agent's vote in a protocol round."""

    agent_id: AgentId
    option: OptionName
    confidence: Probability = Field(ge=0, le=1)
    reasoning_summary: str = ""


class RoundResult(BaseModel):
    """Aggregated result of one protocol round."""

    round_number: int
    votes: list[VoteRecord] = Field(default_factory=list)
    consensus_score: Score = Field(default=0.0, ge=0, le=1)
    leading_option: OptionName = ""
    metadata: JsonDict = Field(default_factory=dict)


class ProtocolResult(BaseModel):
    """Output of a completed deliberation protocol.

    Attributes:
        protocol_id: Which protocol produced this result.
        recommendation: The collectively agreed-upon option.
        confidence: Aggregate confidence in the recommendation.
        vote_record: Per-agent votes from the final round.
        dissent_summary: Natural-language summary of key disagreements.
        convergence_history: Consensus score per round.
        rounds_used: How many rounds the protocol ran.
        agent_conclusions: Full conclusions from participating agents.
        metadata: Protocol-specific extras.
    """

    protocol_id: ProtocolId
    recommendation: OptionName
    confidence: Probability = Field(ge=0, le=1)
    vote_record: list[VoteRecord] = Field(default_factory=list)
    dissent_summary: str = ""
    convergence_history: list[float] = Field(default_factory=list)
    rounds_used: int = 0
    agent_conclusions: dict[AgentId, AgentConclusion] = Field(default_factory=dict)
    metadata: JsonDict = Field(default_factory=dict)


class DeliberationProtocol(ABC):
    """Abstract base for all deliberation protocols.

    Each protocol orchestrates a structured interaction among agents
    to produce a collective decision with convergence guarantees.
    """

    protocol_type: ClassVar[str] = "base"

    def __init__(
        self,
        *,
        protocol_id: ProtocolId | None = None,
        max_rounds: int = 5,
        convergence_threshold: float = 0.05,
        config: JsonDict | None = None,
    ) -> None:
        self.protocol_id = protocol_id or self.protocol_type
        self.max_rounds = max_rounds
        self.convergence_threshold = convergence_threshold
        self._config = config or {}

    @abstractmethod
    async def execute(
        self,
        decision: Decision,
        agents: list[ReasoningAgent],
    ) -> ProtocolResult:
        """Run the protocol to completion.

        Args:
            decision: The decision problem.
            agents: Participating reasoning agents.

        Returns:
            A ``ProtocolResult`` with recommendation, votes, and convergence data.
        """
        ...

    def check_convergence(self, history: list[RoundResult]) -> bool:
        """True when consensus score changes by less than the threshold."""
        if len(history) < 2:
            return False
        delta = abs(history[-1].consensus_score - history[-2].consensus_score)
        return delta < self.convergence_threshold

    @staticmethod
    def tally_votes(votes: list[VoteRecord]) -> tuple[OptionName, float]:
        """Return the leading option and its vote share."""
        counts: dict[OptionName, float] = {}
        for v in votes:
            counts[v.option] = counts.get(v.option, 0.0) + v.confidence
        if not counts:
            return "", 0.0
        total = sum(counts.values())
        winner = max(counts, key=counts.get)  # type: ignore[arg-type]
        return winner, counts[winner] / total if total > 0 else 0.0

    @staticmethod
    def consensus_score(votes: list[VoteRecord]) -> float:
        """Measure agreement: 1.0 = unanimous, ~0 = evenly split."""
        if not votes:
            return 0.0
        counts: dict[str, int] = {}
        for v in votes:
            counts[v.option] = counts.get(v.option, 0) + 1
        n = len(votes)
        max_count = max(counts.values())
        return max_count / n

    def __repr__(self) -> str:
        return f"<{type(self).__name__} id={self.protocol_id!r}>"


class ProtocolRegistry:
    """Central catalogue of available protocol types."""

    def __init__(self) -> None:
        self._types: dict[str, type[DeliberationProtocol]] = {}

    def register(self, name: str | None = None):  # noqa: ANN201
        def decorator(cls: type[DeliberationProtocol]) -> type[DeliberationProtocol]:
            key = name or cls.protocol_type
            self._types[key] = cls
            return cls
        return decorator

    def create(self, protocol_type: str, **kwargs: Any) -> DeliberationProtocol:
        if protocol_type not in self._types:
            available = ", ".join(sorted(self._types))
            msg = f"Unknown protocol '{protocol_type}'. Available: {available}"
            raise KeyError(msg)
        return self._types[protocol_type](**kwargs)

    @property
    def available(self) -> list[str]:
        return sorted(self._types)


protocol_registry = ProtocolRegistry()
