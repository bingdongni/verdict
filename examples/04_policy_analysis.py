"""Public policy analysis with VCG mechanism design.

Demonstrates: multi-stakeholder policy evaluation, VCG mechanism for
incentive-compatible aggregation, and causal analysis of policy impacts.

Run with: python examples/04_policy_analysis.py
"""

import asyncio

from verdict import Decision, Objective, Option, Stakeholder, Tribunal
from verdict.agents import BayesianReasoner, CausalAnalyst, GameTheorist
from verdict.protocols import VCGMechanism


async def main() -> None:
    decision = Decision(
        name="Urban Transportation Policy",
        description=(
            "A mid-sized city must choose between investing in expanded bus transit, "
            "building a light rail system, or subsidising ride-sharing services to "
            "reduce congestion and improve mobility."
        ),
        options=[
            Option(name="bus_expansion", params={"cost_billions": 0.5, "timeline_years": 2}),
            Option(name="light_rail", params={"cost_billions": 3.0, "timeline_years": 7}),
            Option(name="rideshare_subsidy", params={"cost_billions": 0.3, "timeline_years": 1}),
        ],
        objectives=[
            Objective(name="congestion_reduction", direction="maximize"),
            Objective(name="cost_efficiency", direction="minimize"),
            Objective(name="equity_access", direction="maximize"),
            Objective(name="environmental_impact", direction="maximize"),
        ],
        stakeholders=[
            Stakeholder(name="commuters", objectives=["congestion_reduction", "equity_access"]),
            Stakeholder(name="taxpayers", objectives=["cost_efficiency"]),
            Stakeholder(name="environmental_groups", objectives=["environmental_impact"]),
        ],
    )

    tribunal = Tribunal(
        agents=[
            BayesianReasoner(model="openai/gpt-4o"),
            GameTheorist(model="openai/gpt-4o"),
            CausalAnalyst(model="openai/gpt-4o"),
        ],
        protocol=VCGMechanism(),
    )

    result = await tribunal.deliberate(decision)

    print(result.memo.to_markdown())
    print(f"\nVCG Mechanism Results:")
    print(f"  Incentive Compatible: {result.protocol_result.metadata.get('incentive_compatible')}")
    print(f"  Clarke Payments: {result.protocol_result.metadata.get('clarke_payments')}")


if __name__ == "__main__":
    asyncio.run(main())
