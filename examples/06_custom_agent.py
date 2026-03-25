"""Tutorial: creating a custom reasoning agent.

Demonstrates how to extend Verdict with your own agent type
by inheriting from ReasoningAgent and registering it.

Run with: python examples/06_custom_agent.py
"""

from __future__ import annotations

import asyncio
from typing import Any

from verdict import Decision, Objective, Option, Tribunal
from verdict.agents.base import (
    AgentConclusion,
    OptionEvaluation,
    ReasoningAgent,
    ReasoningStep,
    agent_registry,
)
from verdict.agents import BayesianReasoner
from verdict.core.decision import DecisionContext
from verdict.protocols import StructuredDebate


@agent_registry.register("sentiment_analyst")
class SentimentAnalyst(ReasoningAgent):
    """Custom agent that evaluates options through public sentiment analysis.

    This demonstrates the agent extension pattern. In production you would
    integrate a real sentiment API or knowledge base.
    """

    agent_type = "sentiment_analyst"

    async def reason(
        self,
        decision: Decision,
        context: DecisionContext,
    ) -> AgentConclusion:
        steps: list[ReasoningStep] = []
        evaluations: list[OptionEvaluation] = []

        # Step 1: assess public perception via LLM
        prompt = (
            f"For the decision '{decision.name}', estimate public sentiment "
            f"(0 = very negative, 1 = very positive) for each option: "
            f"{decision.option_names}.\n"
            "Consider media coverage, social media trends, and public opinion.\n"
            'JSON: {{"option_name": {{"sentiment": 0-1, "reasoning": "..."}}}}'
        )
        data = await self.llm.complete_json(
            prompt,
            system=self._build_system_prompt("Public sentiment analyst."),
            model=self.model or None,
        )

        steps.append(ReasoningStep(
            step_number=1,
            description="Analyse public sentiment for each option",
            conclusion=f"Sentiment data gathered for {len(data)} options",
        ))

        best_name = ""
        best_score = -1.0
        for opt in decision.options:
            raw = data.get(opt.name, {})
            score = float(raw.get("sentiment", 0.5)) if isinstance(raw, dict) else 0.5
            reasoning = raw.get("reasoning", "") if isinstance(raw, dict) else ""
            evaluations.append(OptionEvaluation(
                option_name=opt.name,
                score=score,
                reasoning=f"Sentiment score: {score:.2f}. {reasoning}",
            ))
            if score > best_score:
                best_score = score
                best_name = opt.name

        steps.append(ReasoningStep(
            step_number=2,
            description="Rank options by sentiment",
            conclusion=f"Highest sentiment: {best_name} ({best_score:.2f})",
        ))

        return AgentConclusion(
            agent_id=self.agent_id,
            recommendation=best_name,
            confidence=min(0.85, best_score),
            reasoning_chain=steps,
            option_evaluations=evaluations,
        )

    async def evaluate_option(
        self,
        option: str,
        decision: Decision,
        context: DecisionContext,
    ) -> OptionEvaluation:
        prompt = (
            f"Rate public sentiment for '{option}' in: {decision.name}\n"
            "JSON: {{score, pros, cons, risk_level, reasoning}}"
        )
        data = await self.llm.complete_json(
            prompt,
            system=self._build_system_prompt("Sentiment evaluator."),
            model=self.model or None,
        )
        return OptionEvaluation(
            option_name=option,
            score=float(data.get("score", 0.5)),
            pros=data.get("pros", []),
            cons=data.get("cons", []),
            reasoning=data.get("reasoning", ""),
        )


async def main() -> None:
    decision = Decision(
        name="Product Launch Timing",
        options=[
            Option(name="launch_now"),
            Option(name="launch_q2"),
            Option(name="launch_q3"),
        ],
        objectives=[Objective(name="market_reception", direction="maximize")],
    )

    tribunal = Tribunal(
        agents=[
            BayesianReasoner(model="openai/gpt-4o"),
            SentimentAnalyst(model="openai/gpt-4o"),
        ],
        protocol=StructuredDebate(max_rounds=2),
    )

    result = await tribunal.deliberate(decision)
    print(result.memo.to_markdown())


if __name__ == "__main__":
    asyncio.run(main())
