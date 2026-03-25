"""Medical treatment triage decision.

Demonstrates: domain expert agent with knowledge base, adversarial
verification for safety, Delphi protocol for consensus building,
and full verification for healthcare compliance.

Run with: python examples/03_medical_triage.py
"""

import asyncio

from verdict import Decision, Objective, Option, Stakeholder, Tribunal
from verdict.agents import AdversarialVerifier, BayesianReasoner, DomainExpert
from verdict.protocols import DelphiProtocol


async def main() -> None:
    medical_knowledge = [
        "Treatment A (aggressive chemotherapy) has 70% 5-year survival rate but significant side effects.",
        "Treatment B (targeted therapy) has 60% 5-year survival but better quality of life.",
        "Treatment C (watchful waiting with monitoring) is appropriate for slow-growing variants.",
        "Patient age and comorbidities significantly affect treatment tolerance.",
        "Recent studies show combined approaches may improve outcomes for stage II cases.",
    ]

    decision = Decision(
        name="Treatment Plan for Stage II Cancer",
        description=(
            "A 55-year-old patient with stage II non-small cell lung cancer. "
            "No significant comorbidities. Family history of cardiac disease. "
            "Patient expressed preference for maintaining quality of life."
        ),
        options=[
            Option(name="aggressive_chemo", params={"intensity": 0.9, "duration_weeks": 24}),
            Option(name="targeted_therapy", params={"intensity": 0.6, "duration_weeks": 52}),
            Option(name="combined_approach", params={"intensity": 0.75, "duration_weeks": 36}),
        ],
        objectives=[
            Objective(name="survival_rate", direction="maximize", weight=3.0),
            Objective(name="quality_of_life", direction="maximize", weight=2.0),
            Objective(name="treatment_toxicity", direction="minimize", weight=1.5),
        ],
        stakeholders=[
            Stakeholder(name="oncologist", objectives=["survival_rate"]),
            Stakeholder(name="patient", objectives=["quality_of_life", "treatment_toxicity"]),
        ],
    )

    tribunal = Tribunal(
        agents=[
            BayesianReasoner(model="openai/gpt-4o"),
            DomainExpert(
                model="openai/gpt-4o",
                domain="oncology",
                knowledge_base=medical_knowledge,
            ),
            AdversarialVerifier(model="openai/gpt-4o", attack_budget=3),
        ],
        protocol=DelphiProtocol(max_rounds=3),
    )

    result = await tribunal.deliberate(decision)
    print(result.memo.to_markdown())


if __name__ == "__main__":
    asyncio.run(main())
