"""Tutorial: creating a custom deliberation protocol.

Demonstrates extending Verdict with a custom protocol by inheriting
from DeliberationProtocol and registering it.

Run with: python examples/07_custom_protocol.py
"""

from __future__ import annotations

import asyncio
from typing import Any

from verdict import Decision, Objective, Option, Tribunal
from verdict.agents import BayesianReasoner, DevilsAdvocate
from verdict.agents.base import AgentConclusion, ReasoningAgent
from verdict.core.decision import DecisionContext
from verdict.protocols.base import (
    DeliberationProtocol,
    ProtocolResult,
    VoteRecord,
    protocol_registry,
)
from verdict.types import AgentId


@protocol_registry.register("ranked_choice")
class RankedChoiceVoting(DeliberationProtocol):
    """Custom protocol implementing instant-runoff ranked-choice voting.

    Each agent ranks all options. In each round, the option with the
    fewest first-choice votes is eliminated and its votes redistributed.
    """

    protocol_type = "ranked_choice"

    async def execute(
        self,
        decision: Decision,
        agents: list[ReasoningAgent],
    ) -> ProtocolResult:
        context = DecisionContext(protocol_phase="ranked_choice")
        conclusions: dict[AgentId, AgentConclusion] = {}
        rankings: dict[AgentId, list[str]] = {}

        # Collect rankings from each agent
        tasks = [a._timed_reason(decision, context) for a in agents]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for agent, result in zip(agents, results):
            if isinstance(result, AgentConclusion):
                conclusions[agent.agent_id] = result
                sorted_evals = sorted(
                    result.option_evaluations,
                    key=lambda e: e.score,
                    reverse=True,
                )
                rankings[agent.agent_id] = [e.option_name for e in sorted_evals]
                if not rankings[agent.agent_id]:
                    rankings[agent.agent_id] = [result.recommendation]

        # Instant runoff
        active_options = set(decision.option_names)
        rounds_used = 0

        while len(active_options) > 1 and rounds_used < len(decision.options):
            rounds_used += 1
            first_choices: dict[str, int] = {o: 0 for o in active_options}

            for ranking in rankings.values():
                for opt in ranking:
                    if opt in active_options:
                        first_choices[opt] = first_choices.get(opt, 0) + 1
                        break

            total_votes = sum(first_choices.values())
            for opt, count in first_choices.items():
                if count > total_votes / 2:
                    active_options = {opt}
                    break
            else:
                worst = min(first_choices, key=first_choices.get)  # type: ignore[arg-type]
                active_options.discard(worst)

        winner = next(iter(active_options)) if active_options else decision.option_names[0]

        votes = [
            VoteRecord(
                agent_id=aid,
                option=conclusions[aid].recommendation,
                confidence=conclusions[aid].confidence,
            )
            for aid in conclusions
        ]
        support = sum(1 for v in votes if v.option == winner) / max(len(votes), 1)

        return ProtocolResult(
            protocol_id=self.protocol_id,
            recommendation=winner,
            confidence=max(0.5, support),
            vote_record=votes,
            convergence_history=[support],
            rounds_used=rounds_used,
            agent_conclusions=conclusions,
            metadata={"method": "instant_runoff", "rankings": rankings},
        )


async def main() -> None:
    decision = Decision(
        name="Office Location",
        options=[
            Option(name="downtown"),
            Option(name="suburb"),
            Option(name="remote_first"),
        ],
        objectives=[
            Objective(name="talent_access", direction="maximize"),
            Objective(name="cost", direction="minimize"),
        ],
    )

    tribunal = Tribunal(
        agents=[
            BayesianReasoner(model="openai/gpt-4o"),
            DevilsAdvocate(model="openai/gpt-4o"),
        ],
        protocol=RankedChoiceVoting(),
    )

    result = await tribunal.deliberate(decision)
    print(result.memo.to_markdown())


if __name__ == "__main__":
    asyncio.run(main())
