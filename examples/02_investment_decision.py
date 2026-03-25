"""Multi-stakeholder investment portfolio decision.

Demonstrates: stakeholders with conflicting objectives, uncertainty modelling,
constraint satisfaction, Nash bargaining protocol, and full audit trail.

Run with: python examples/02_investment_decision.py
"""

import asyncio

from verdict import (
    Constraint,
    Decision,
    Objective,
    Option,
    Preference,
    Stakeholder,
    Tribunal,
    Uncertainty,
    DiscreteDistribution,
)
from verdict.agents import BayesianReasoner, GameTheorist, RiskAssessor
from verdict.protocols import NashBargaining


async def main() -> None:
    decision = Decision(
        name="Q4 Portfolio Rebalancing",
        description=(
            "Decide optimal asset allocation given market uncertainty, "
            "balancing growth objectives with risk management requirements."
        ),
        options=[
            Option(
                name="aggressive",
                description="Heavy equity tilt for maximum growth",
                params={"equity": 0.80, "bonds": 0.10, "alternatives": 0.10},
            ),
            Option(
                name="balanced",
                description="Moderate allocation across asset classes",
                params={"equity": 0.50, "bonds": 0.30, "alternatives": 0.20},
            ),
            Option(
                name="defensive",
                description="Conservative allocation prioritising capital preservation",
                params={"equity": 0.20, "bonds": 0.60, "alternatives": 0.20},
            ),
        ],
        objectives=[
            Objective(name="expected_return", direction="maximize", weight=1.5),
            Objective(name="max_drawdown", direction="minimize", weight=2.0),
            Objective(name="sharpe_ratio", direction="maximize", weight=1.0),
        ],
        stakeholders=[
            Stakeholder(
                name="growth_team",
                description="Seeks maximum returns to meet fund targets",
                objectives=["expected_return", "sharpe_ratio"],
                preferences=[Preference(objective="expected_return", weight=3.0)],
                risk_tolerance=0.8,
            ),
            Stakeholder(
                name="risk_manager",
                description="Ensures drawdown stays within regulatory limits",
                objectives=["max_drawdown"],
                preferences=[Preference(objective="max_drawdown", weight=5.0)],
                risk_tolerance=0.2,
            ),
        ],
        uncertainties=[
            Uncertainty(
                name="fed_rate_decision",
                description="Federal Reserve interest rate action at next meeting",
                distribution=DiscreteDistribution(
                    outcomes={"raise_25bp": 0.25, "hold": 0.50, "cut_25bp": 0.25}
                ),
                affects=["expected_return", "max_drawdown"],
            ),
            Uncertainty(
                name="recession_probability",
                description="Likelihood of economic recession within 12 months",
                distribution=DiscreteDistribution(
                    outcomes={"recession": 0.20, "slowdown": 0.35, "growth": 0.45}
                ),
                affects=["expected_return", "max_drawdown"],
            ),
        ],
        constraints=[
            Constraint.parse("equity >= 0.10"),
            Constraint.parse("alternatives <= 0.30"),
        ],
    )

    tribunal = Tribunal(
        agents=[
            BayesianReasoner(model="openai/gpt-4o"),
            GameTheorist(model="openai/gpt-4o"),
            RiskAssessor(model="openai/gpt-4o"),
        ],
        protocol=NashBargaining(),
    )

    result = await tribunal.deliberate(decision)

    print("=" * 60)
    print(result.memo.to_markdown())
    print("=" * 60)
    print(f"\nTokens: {result.total_tokens:,}  |  Latency: {result.latency_ms:.0f}ms")
    print(f"Verification: {result.verification.health_score:.0%}")
    for check in result.verification.checks:
        print(f"  {check.name}: {check.status.value} ({check.score:.2f})")


if __name__ == "__main__":
    asyncio.run(main())
