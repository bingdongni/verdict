"""Abstract base class and registry for reasoning agents.

Every concrete agent inherits from ``ReasoningAgent`` and registers
itself via the ``@agent_registry.register`` decorator.  The registry
enables plugin discovery and dynamic agent instantiation at runtime.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any, ClassVar
from uuid import uuid4

from pydantic import BaseModel, Field

from verdict.core.decision import Decision, DecisionContext
from verdict.llm.client import LLMClient
from verdict.logging import get_logger
from verdict.types import AgentId, Confidence, JsonDict, ModelName, OptionName, Probability, Score

log = get_logger(__name__)


class Evidence(BaseModel):
    """A piece of evidence supporting or opposing an argument."""

    statement: str
    source: str = ""
    relevance: Score = Field(default=0.8, ge=0, le=1)
    supports_option: OptionName | None = None


class ReasoningStep(BaseModel):
    """One step in an agent's reasoning chain."""

    step_number: int
    description: str
    conclusion: str
    confidence_delta: float = 0.0
    evidence_used: list[str] = Field(default_factory=list)


class Objection(BaseModel):
    """A concern raised about a particular option or reasoning chain."""

    target_option: OptionName | None = None
    target_agent: AgentId | None = None
    statement: str
    severity: Score = Field(default=0.5, ge=0, le=1)
    evidence: list[Evidence] = Field(default_factory=list)


class ObjectionResponse(BaseModel):
    """An agent's reply to an objection."""

    objection_summary: str
    rebuttal: str
    conceded: bool = False
    revised_confidence: Probability | None = None
    additional_evidence: list[Evidence] = Field(default_factory=list)


class OptionEvaluation(BaseModel):
    """Structured evaluation of a single option by an agent."""

    option_name: OptionName
    score: Score = Field(ge=0, le=1)
    pros: list[str] = Field(default_factory=list)
    cons: list[str] = Field(default_factory=list)
    risk_level: Score = Field(default=0.5, ge=0, le=1)
    reasoning: str = ""


class AgentConclusion(BaseModel):
    """Structured output of an agent's reasoning about a decision.

    Attributes:
        agent_id: Which agent produced this conclusion.
        recommendation: The preferred option.
        confidence: How confident the agent is in [0, 1].
        reasoning_chain: Step-by-step reasoning trace.
        option_evaluations: Per-option scores and commentary.
        evidence: Key evidence items referenced during reasoning.
        objections: Concerns the agent identified (even against its own pick).
        metadata: Performance metrics (latency, tokens, etc.).
    """

    agent_id: AgentId
    recommendation: OptionName
    confidence: Probability = Field(ge=0, le=1)
    reasoning_chain: list[ReasoningStep] = Field(default_factory=list)
    option_evaluations: list[OptionEvaluation] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    objections: list[Objection] = Field(default_factory=list)
    metadata: JsonDict = Field(default_factory=dict)

    @property
    def confidence_level(self) -> Confidence:
        return Confidence.from_score(self.confidence)


class ReasoningAgent(ABC):
    """Abstract base class for all reasoning agents.

    Subclasses implement domain-specific reasoning strategies (Bayesian,
    game-theoretic, adversarial, etc.) while this base provides the
    shared contract, lifecycle hooks, and telemetry plumbing.
    """

    agent_type: ClassVar[str] = "base"

    def __init__(
        self,
        *,
        model: ModelName = "",
        agent_id: AgentId | None = None,
        display_name: str = "",
        llm_client: LLMClient | None = None,
        config: JsonDict | None = None,
    ) -> None:
        self.agent_id = agent_id or f"{self.agent_type}_{uuid4().hex[:8]}"
        self.display_name = display_name or self.agent_type.replace("_", " ").title()
        self.model = model
        self._llm = llm_client
        self._config = config or {}

    @property
    def llm(self) -> LLMClient:
        if self._llm is None:
            self._llm = LLMClient()
        return self._llm

    @llm.setter
    def llm(self, client: LLMClient) -> None:
        self._llm = client

    @abstractmethod
    async def reason(
        self,
        decision: Decision,
        context: DecisionContext,
    ) -> AgentConclusion:
        """Execute the agent's reasoning strategy on the decision.

        Args:
            decision: The decision problem to analyse.
            context: Current deliberation state (may include prior conclusions).

        Returns:
            A fully populated ``AgentConclusion``.
        """
        ...

    @abstractmethod
    async def evaluate_option(
        self,
        option: str,
        decision: Decision,
        context: DecisionContext,
    ) -> OptionEvaluation:
        """Score and comment on a single option.

        Args:
            option: Name of the option to evaluate.
            decision: The surrounding decision problem.
            context: Current deliberation state.
        """
        ...

    async def respond_to_objection(
        self,
        objection: Objection,
        decision: Decision,
    ) -> ObjectionResponse:
        """Reply to a challenge from another agent.

        The default implementation asks the LLM to defend or concede.
        Subclasses may override for strategy-specific logic.
        """
        prompt = (
            f"You are {self.display_name}. Another agent raised the following objection "
            f"about the decision '{decision.name}':\n\n"
            f"Objection: {objection.statement}\n\n"
            f"Target option: {objection.target_option or 'general'}\n\n"
            "Respond with a JSON object containing:\n"
            '- "rebuttal": your counterargument\n'
            '- "conceded": true if you agree with the objection\n'
            '- "revised_confidence": your updated confidence (0-1) or null\n'
        )
        data = await self.llm.complete_json(prompt, model=self.model or None)
        return ObjectionResponse(
            objection_summary=objection.statement,
            rebuttal=data.get("rebuttal", ""),
            conceded=bool(data.get("conceded", False)),
            revised_confidence=data.get("revised_confidence"),
        )

    async def _timed_reason(
        self,
        decision: Decision,
        context: DecisionContext,
    ) -> AgentConclusion:
        """Wrapper that adds timing metadata to ``reason()``."""
        t0 = time.perf_counter()
        conclusion = await self.reason(decision, context)
        elapsed = (time.perf_counter() - t0) * 1000
        conclusion.metadata["latency_ms"] = round(elapsed, 1)
        conclusion.metadata["agent_type"] = self.agent_type
        conclusion.metadata["model"] = self.model
        log.info(
            "agent_concluded",
            agent=self.agent_id,
            recommendation=conclusion.recommendation,
            confidence=conclusion.confidence,
            latency_ms=round(elapsed, 1),
        )
        return conclusion

    def _build_system_prompt(self, role_description: str) -> str:
        """Construct a system prompt with identity and instructions."""
        return (
            f"You are {self.display_name}, a specialised reasoning agent "
            f"in a multi-agent decision deliberation system.\n\n"
            f"Role: {role_description}\n\n"
            "Rules:\n"
            "- Ground every claim in evidence or explicit reasoning.\n"
            "- Quantify uncertainty with probabilities when possible.\n"
            "- Acknowledge limitations in your analysis.\n"
            "- Use structured JSON output when asked.\n"
        )

    def __repr__(self) -> str:
        return f"<{type(self).__name__} id={self.agent_id!r} model={self.model!r}>"


# ---- Agent Registry ----


class AgentRegistry:
    """Central catalogue of available agent types.

    Agents register themselves via the ``@registry.register`` decorator.
    At runtime, ``create()`` instantiates agents by type name.
    """

    def __init__(self) -> None:
        self._types: dict[str, type[ReasoningAgent]] = {}

    def register(self, name: str | None = None):  # noqa: ANN201
        """Decorator that registers an agent class under a given name."""
        def decorator(cls: type[ReasoningAgent]) -> type[ReasoningAgent]:
            key = name or cls.agent_type
            if key in self._types:
                from verdict.exceptions import AgentRegistrationError
                raise AgentRegistrationError(
                    f"Agent type '{key}' already registered",
                    existing=self._types[key].__name__,
                    new=cls.__name__,
                )
            self._types[key] = cls
            return cls
        return decorator

    def create(self, agent_type: str, **kwargs: Any) -> ReasoningAgent:
        """Instantiate an agent by its registered type name."""
        if agent_type not in self._types:
            available = ", ".join(sorted(self._types))
            from verdict.exceptions import AgentRegistrationError
            raise AgentRegistrationError(
                f"Unknown agent type '{agent_type}'",
                available=available,
            )
        return self._types[agent_type](**kwargs)

    @property
    def available(self) -> list[str]:
        return sorted(self._types)

    def __contains__(self, name: str) -> bool:
        return name in self._types


agent_registry = AgentRegistry()
