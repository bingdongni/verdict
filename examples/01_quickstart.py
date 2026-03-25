"""Verdict Quick Start — a complete decision in under 30 lines.

Run with: python examples/01_quickstart.py

Requires an LLM API key in environment (e.g. OPENAI_API_KEY).
"""

import asyncio

from verdict import Decision, Objective, Option, Tribunal
from verdict.agents import BayesianReasoner, DevilsAdvocate
from verdict.protocols import StructuredDebate


async def main() -> None:
    decision = Decision(
        name="Cloud Provider Selection",
        description="Choose between AWS, GCP, and Azure for our new SaaS platform",
        options=[
            Option(name="aws", params={"cost": 0.7, "ecosystem": 0.9, "ml_support": 0.8}),
            Option(name="gcp", params={"cost": 0.6, "ecosystem": 0.7, "ml_support": 0.95}),
            Option(name="azure", params={"cost": 0.65, "ecosystem": 0.85, "ml_support": 0.75}),
        ],
        objectives=[
            Objective(name="cost_efficiency", direction="minimize"),
            Objective(name="ml_capabilities", direction="maximize"),
            Objective(name="ecosystem_maturity", direction="maximize"),
        ],
    )

    tribunal = Tribunal(
        agents=[
            BayesianReasoner(model="openai/gpt-4o"),
            DevilsAdvocate(model="openai/gpt-4o"),
        ],
        protocol=StructuredDebate(max_rounds=2),
    )

    result = await tribunal.deliberate(decision)

    print(f"Recommendation: {result.recommendation}")
    print(f"Confidence:     {result.confidence:.1%}")
    print(f"Health Score:   {result.verification.health_score:.1%}")
    print(f"Tokens Used:    {result.total_tokens:,}")
    print(f"\nMemo:\n{result.memo.to_markdown()}")


if __name__ == "__main__":
    asyncio.run(main())
