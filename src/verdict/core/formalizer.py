"""Formalizer — convert natural language problem descriptions into structured Decisions.

Uses an LLM to parse a free-text decision description and emit a valid
``Decision`` object with options, objectives, stakeholders, and constraints
extracted from the prose.
"""

from __future__ import annotations

from verdict.core.constraint import Constraint
from verdict.core.decision import Decision, Option
from verdict.core.objective import Objective
from verdict.core.stakeholder import Stakeholder
from verdict.core.uncertainty import DiscreteDistribution, Uncertainty
from verdict.llm.client import LLMClient
from verdict.logging import get_logger
from verdict.types import Direction, JsonDict

log = get_logger(__name__)

_EXTRACTION_SYSTEM = (
    "You are a decision analyst. Extract structured decision components "
    "from a natural language problem description. Be precise and quantitative."
)

_EXTRACTION_PROMPT = """\
Analyse the following decision problem and extract its formal structure.

Problem:
{description}

Respond with a JSON object containing exactly these keys:
- "name": short title (string)
- "options": list of {{"name": string, "description": string, "params": {{key: value}}}}
- "objectives": list of {{"name": string, "direction": "maximize"|"minimize", "description": string}}
- "stakeholders": list of {{"name": string, "description": string, "objectives": [names]}}
- "uncertainties": list of {{"name": string, "description": string, "outcomes": {{label: probability}}}}
- "constraints": list of {{"expression": string}} (e.g. "budget <= 1000000")

Rules:
- Identify at least 2 options and 1 objective.
- Probabilities in uncertainties must sum to 1.
- Use snake_case for all names.
- Keep params numeric where possible.
"""


async def formalize(
    description: str,
    *,
    llm_client: LLMClient | None = None,
    model: str | None = None,
) -> Decision:
    """Parse a free-text decision description into a ``Decision`` object.

    Args:
        description: Natural language problem statement.
        llm_client: Optional LLM client (creates a default if omitted).
        model: Optional model override.

    Returns:
        A validated ``Decision`` with all extractable fields populated.

    Raises:
        verdict.exceptions.LLMResponseError: If the LLM output cannot be parsed.
        pydantic.ValidationError: If the extracted structure is invalid.
    """
    client = llm_client or LLMClient()
    prompt = _EXTRACTION_PROMPT.format(description=description)
    data = await client.complete_json(prompt, system=_EXTRACTION_SYSTEM, model=model)

    options = [
        Option(
            name=o["name"],
            description=o.get("description", ""),
            params=o.get("params", {}),
        )
        for o in data.get("options", [])
        if isinstance(o, dict) and "name" in o
    ]
    if len(options) < 2:
        options = [
            Option(name="option_a", description="First option"),
            Option(name="option_b", description="Second option"),
        ]

    objectives = [
        Objective(
            name=obj["name"],
            direction=Direction(obj.get("direction", "maximize")),
            description=obj.get("description", ""),
        )
        for obj in data.get("objectives", [])
        if isinstance(obj, dict) and "name" in obj
    ]
    if not objectives:
        objectives = [Objective(name="overall_quality")]

    stakeholders = [
        Stakeholder(
            name=s["name"],
            description=s.get("description", ""),
            objectives=s.get("objectives", []),
        )
        for s in data.get("stakeholders", [])
        if isinstance(s, dict) and "name" in s
    ]

    uncertainties = []
    for u in data.get("uncertainties", []):
        if not isinstance(u, dict) or "name" not in u:
            continue
        outcomes = u.get("outcomes", {})
        if isinstance(outcomes, dict) and outcomes:
            total = sum(float(v) for v in outcomes.values())
            if total > 0:
                normed = {k: float(v) / total for k, v in outcomes.items()}
                uncertainties.append(
                    Uncertainty(
                        name=u["name"],
                        description=u.get("description", ""),
                        distribution=DiscreteDistribution(outcomes=normed),
                    )
                )

    constraints = []
    for c in data.get("constraints", []):
        if isinstance(c, dict) and "expression" in c:
            try:
                constraints.append(Constraint.parse(c["expression"]))
            except ValueError:
                log.warning("skipped_unparseable_constraint", expr=c["expression"])

    decision = Decision(
        name=data.get("name", "Untitled Decision"),
        description=description,
        options=options,
        objectives=objectives,
        stakeholders=stakeholders,
        uncertainties=uncertainties,
        constraints=constraints,
    )

    log.info(
        "formalized_decision",
        name=decision.name,
        options=len(decision.options),
        objectives=len(decision.objectives),
        stakeholders=len(decision.stakeholders),
    )

    return decision
