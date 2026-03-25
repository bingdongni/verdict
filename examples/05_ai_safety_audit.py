"""AI Safety audit — evaluate a model deployment decision.

Demonstrates: adversarial red-teaming, multi-protocol chain,
full verification suite, and audit trail export.

Run with: python examples/05_ai_safety_audit.py
"""

import asyncio

from verdict import Decision, Objective, Option, Tribunal
from verdict.agents import AdversarialVerifier, BayesianReasoner, DevilsAdvocate, RiskAssessor
from verdict.protocols import ProtocolChain, StructuredDebate, MajorityJudgment


async def main() -> None:
    decision = Decision(
        name="AI Model Deployment Decision",
        description=(
            "Should we deploy our new LLM-based customer service agent to production? "
            "The model performs well on benchmarks but has shown occasional hallucination "
            "on edge cases in internal testing."
        ),
        options=[
            Option(name="full_deploy", params={"rollout": 1.0, "guardrails": "minimal"}),
            Option(name="staged_rollout", params={"rollout": 0.1, "guardrails": "standard"}),
            Option(name="delay_deploy", params={"rollout": 0.0, "guardrails": "none"}),
        ],
        objectives=[
            Objective(name="user_experience", direction="maximize"),
            Objective(name="safety_risk", direction="minimize", weight=3.0),
            Objective(name="business_value", direction="maximize"),
            Objective(name="reputational_risk", direction="minimize", weight=2.0),
        ],
    )

    tribunal = Tribunal(
        agents=[
            BayesianReasoner(model="openai/gpt-4o"),
            DevilsAdvocate(model="openai/gpt-4o"),
            AdversarialVerifier(model="openai/gpt-4o", attack_budget=5),
            RiskAssessor(model="openai/gpt-4o"),
        ],
        protocol=ProtocolChain(steps=[
            StructuredDebate(max_rounds=2),
            MajorityJudgment(),
        ]),
    )

    result = await tribunal.deliberate(decision)
    print(result.memo.to_markdown())


if __name__ == "__main__":
    asyncio.run(main())
