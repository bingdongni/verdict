"""Heterogeneous reasoning agent pool.

Import any agent class directly::

    from verdict.agents import BayesianReasoner, GameTheorist
"""

from verdict.agents.adversarial import AdversarialVerifier
from verdict.agents.advocate import DevilsAdvocate
from verdict.agents.base import (
    AgentConclusion,
    AgentRegistry,
    Evidence,
    Objection,
    ObjectionResponse,
    OptionEvaluation,
    ReasoningAgent,
    ReasoningStep,
    agent_registry,
)
from verdict.agents.bayesian import BayesianReasoner
from verdict.agents.causal import CausalAnalyst
from verdict.agents.domain_expert import DomainExpert
from verdict.agents.game_theorist import GameTheorist
from verdict.agents.risk_assessor import RiskAssessor

__all__ = [
    "AdversarialVerifier",
    "AgentConclusion",
    "AgentRegistry",
    "BayesianReasoner",
    "CausalAnalyst",
    "DevilsAdvocate",
    "DomainExpert",
    "Evidence",
    "GameTheorist",
    "Objection",
    "ObjectionResponse",
    "OptionEvaluation",
    "ReasoningAgent",
    "ReasoningStep",
    "RiskAssessor",
    "agent_registry",
]
