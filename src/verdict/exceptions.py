"""Structured exception hierarchy for the verdict framework.

Every exception carries machine-readable context so callers can
programmatically inspect failures without parsing message strings.
"""

from __future__ import annotations

from typing import Any


class VerdictError(Exception):
    """Root of all verdict-specific exceptions.

    Attributes:
        detail: Human-readable explanation of what went wrong.
        context: Structured key-value pairs for programmatic inspection.
    """

    def __init__(self, detail: str, **context: Any) -> None:
        self.detail = detail
        self.context = context
        parts = [detail]
        if context:
            formatted = ", ".join(f"{k}={v!r}" for k, v in context.items())
            parts.append(f"[{formatted}]")
        super().__init__(" ".join(parts))


# --- Decision definition errors ---


class DecisionError(VerdictError):
    """Raised when a decision problem is malformed or inconsistent."""


class InvalidOptionError(DecisionError):
    """An option violates declared constraints."""


class ObjectiveConflictError(DecisionError):
    """Objectives are contradictory or numerically infeasible."""


class ConstraintViolationError(DecisionError):
    """A hard constraint is violated by the proposed solution."""


# --- Agent errors ---


class AgentError(VerdictError):
    """Base for all agent-related failures."""


class AgentTimeoutError(AgentError):
    """An agent did not produce a conclusion within the time budget."""


class AgentReasoningError(AgentError):
    """An agent's reasoning chain is internally inconsistent."""


class AgentRegistrationError(AgentError):
    """Duplicate or invalid agent registration."""


# --- LLM errors ---


class LLMError(VerdictError):
    """Base for LLM communication failures."""


class LLMConnectionError(LLMError):
    """Network-level failure reaching the LLM provider."""


class LLMRateLimitError(LLMError):
    """The provider returned a rate-limit (429) response."""


class LLMResponseError(LLMError):
    """The LLM returned a response that cannot be parsed."""


class LLMRefusalError(LLMError):
    """The model refused to answer (content policy, etc.)."""


class LLMTokenBudgetError(LLMError):
    """The request would exceed the configured token budget."""


# --- Protocol errors ---


class ProtocolError(VerdictError):
    """Base for deliberation protocol failures."""


class ProtocolConvergenceError(ProtocolError):
    """The protocol did not converge within the round budget."""


class ProtocolConfigError(ProtocolError):
    """Protocol configuration is invalid."""


class InsufficientAgentsError(ProtocolError):
    """The protocol requires more agents than were provided."""


# --- Search errors ---


class SearchError(VerdictError):
    """Base for MCTS / search-related failures."""


class SearchBudgetExhaustedError(SearchError):
    """The search exhausted its simulation or token budget."""


class EmptySearchTreeError(SearchError):
    """The search tree has no expandable nodes."""


# --- Verification errors ---


class VerificationError(VerdictError):
    """Base for decision verification failures."""


class ParetoViolationError(VerificationError):
    """The recommended option is Pareto-dominated."""


class CoherenceViolationError(VerificationError):
    """Probability assignments violate Bayesian coherence."""


class ConsistencyViolationError(VerificationError):
    """The reasoning chain contains logical contradictions."""


# --- Audit errors ---


class AuditError(VerdictError):
    """Base for audit trail failures."""


class AuditStorageError(AuditError):
    """Failed to persist or query audit events."""


# --- Configuration errors ---


class ConfigError(VerdictError):
    """Invalid or missing configuration."""
