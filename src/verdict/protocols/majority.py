"""Majority Judgment — agents grade each option, median grade wins."""

from __future__ import annotations

import asyncio
import statistics
from typing import Any

from verdict.agents.base import AgentConclusion, ReasoningAgent
from verdict.core.decision import Decision, DecisionContext
from verdict.logging import get_logger
from verdict.protocols.base import (
    DeliberationProtocol,
    ProtocolResult,
    RoundResult,
    VoteRecord,
    protocol_registry,
)
from verdict.types import AgentId, OptionName

log = get_logger(__name__)


@protocol_registry.register("majority_judgment")
class MajorityJudgment(DeliberationProtocol):
    """Majority Judgment voting protocol.

    Each agent assigns a grade (score 0-1) to every option.
    The option with the highest *median* grade wins.
    Ties are broken by iteratively removing the median grades.
    """

    protocol_type = "majority_judgment"

    def __init__(self, *, threshold: float = 0.5, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.threshold = threshold

    async def execute(
        self,
        decision: Decision,
        agents: list[ReasoningAgent],
    ) -> ProtocolResult:
        context = DecisionContext(protocol_phase="majority_judgment")

        tasks = [a._timed_reason(decision, context) for a in agents]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        conclusions: dict[AgentId, AgentConclusion] = {}
        grades: dict[OptionName, list[float]] = {o.name: [] for o in decision.options}

        for agent, result in zip(agents, results):
            if isinstance(result, AgentConclusion):
                conclusions[agent.agent_id] = result
                scored_opts: set[str] = set()
                for ev in result.option_evaluations:
                    if ev.option_name in grades:
                        grades[ev.option_name].append(ev.score)
                        scored_opts.add(ev.option_name)
                for opt_name in grades:
                    if opt_name not in scored_opts:
                        grades[opt_name].append(
                            1.0 if opt_name == result.recommendation else 0.3
                        )

        if not conclusions:
            from verdict.exceptions import ProtocolError

            raise ProtocolError("No agent produced a valid conclusion")

        medians: dict[OptionName, float] = {}
        for opt_name, scores in grades.items():
            medians[opt_name] = statistics.median(scores) if scores else 0.0

        winner = max(medians, key=medians.get)  # type: ignore[arg-type]

        votes = [
            VoteRecord(
                agent_id=aid,
                option=c.recommendation,
                confidence=c.confidence,
            )
            for aid, c in conclusions.items()
        ]

        support = sum(1 for v in votes if v.option == winner) / max(len(votes), 1)

        return ProtocolResult(
            protocol_id=self.protocol_id,
            recommendation=winner,
            confidence=medians[winner],
            vote_record=votes,
            convergence_history=[support],
            rounds_used=1,
            agent_conclusions=conclusions,
            metadata={"median_grades": medians, "all_grades": grades},
        )
