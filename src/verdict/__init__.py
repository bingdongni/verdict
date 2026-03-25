"""Verdict — Verifiable Multi-Agent Decision Reasoning Engine.

Formal decision science meets LLM multi-agent systems.

Quick start::

    from verdict import Decision, Option, Objective, Tribunal
    from verdict.agents import BayesianReasoner, DevilsAdvocate
    from verdict.protocols import StructuredDebate

    decision = Decision(
        name="Example",
        options=[Option(name="A"), Option(name="B")],
        objectives=[Objective(name="quality")],
    )
    tribunal = Tribunal(
        agents=[BayesianReasoner(model="gpt-4o"), DevilsAdvocate(model="gpt-4o")],
        protocol=StructuredDebate(max_rounds=3),
    )
    result = await tribunal.deliberate(decision)
    print(result.recommendation, result.confidence)
"""

from verdict._version import __version__
from verdict.core.constraint import Constraint
from verdict.core.decision import Decision, DecisionContext, Option
from verdict.core.objective import Objective, ObjectiveSet
from verdict.core.stakeholder import Preference, Stakeholder
from verdict.core.uncertainty import (
    BetaDistribution,
    DiscreteDistribution,
    GaussianDistribution,
    Uncertainty,
    UniformDistribution,
)
from verdict.tribunal import Tribunal, TribunalResult

__all__ = [
    "BetaDistribution",
    "Constraint",
    "Decision",
    "DecisionContext",
    "DiscreteDistribution",
    "GaussianDistribution",
    "Objective",
    "ObjectiveSet",
    "Option",
    "Preference",
    "Stakeholder",
    "Tribunal",
    "TribunalResult",
    "Uncertainty",
    "UniformDistribution",
    "__version__",
]
