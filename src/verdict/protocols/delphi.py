"""Delphi protocol — anonymous multi-round voting with rationale revision."""

from __future__ import annotations

import asyncio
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
from verdict.types import AgentId

log = get_logger(__name__)


@protocol_registry.register("delphi")
class DelphiProtocol(DeliberationProtocol):
    """Multi-round anonymous voting with feedback-driven revision.

    Each round:
    1. Agents submit votes and rationales anonymously.
    2. Statistical summary (median, IQR of confidence) is shared.
    3. Anonymised rationales are circulated.
    4. Agents revise their positions in light of the summary.

    Terminates on convergence or round budget exhaustion.
    """

    protocol_type = "delphi"

    async def execute(
        self,
        decision: Decision,
        agents: list[ReasoningAgent],
    ) -> ProtocolResult:
        if len(agents) < 2:
            from verdict.exceptions import InsufficientAgentsError
            raise InsufficientAgentsError(
                "Delphi requires at least 2 agents", provided=len(agents), required=2,
            )

        history: list[RoundResult] = []
        conclusions: dict[AgentId, AgentConclusion] = {}

        for rnd in range(self.max_rounds):
            context = DecisionContext(
                round_number=rnd,
                protocol_phase="delphi_vote",
            )
            if rnd > 0 and history:
                last = history[-1]
                context.metadata["anonymous_summary"] = {
                    "leading_option": last.leading_option,
                    "consensus_score": last.consensus_score,
                    "rationales": [
                        v.reasoning_summary for v in last.votes if v.reasoning_summary
                    ],
                }
                context.prior_conclusions = {
                    f"anon_{i}": c.model_dump(
                        include={"recommendation", "confidence"}
                    )
                    for i, (_, c) in enumerate(conclusions.items())
                }

            tasks = [a._timed_reason(decision, context) for a in agents]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for agent, result in zip(agents, results):
                if isinstance(result, AgentConclusion):
                    conclusions[agent.agent_id] = result

            votes = [
                VoteRecord(
                    agent_id=aid,
                    option=c.recommendation,
                    confidence=c.confidence,
                    reasoning_summary=(
                        c.reasoning_chain[-1].conclusion if c.reasoning_chain else ""
                    ),
                )
                for aid, c in conclusions.items()
            ]
            leader, share = self.tally_votes(votes)
            rr = RoundResult(
                round_number=rnd,
                votes=votes,
                consensus_score=self.consensus_score(votes),
                leading_option=leader,
            )
            history.append(rr)

            if self.check_convergence(history):
                log.info("delphi_converged", round=rnd, leader=leader)
                break

        final = history[-1]
        dissenters = [v for v in final.votes if v.option != final.leading_option]
        dissent = "; ".join(
            f"{v.agent_id}: {v.option} ({v.confidence:.2f})" for v in dissenters
        ) or "Unanimous"

        return ProtocolResult(
            protocol_id=self.protocol_id,
            recommendation=final.leading_option,
            confidence=final.consensus_score,
            vote_record=final.votes,
            dissent_summary=dissent,
            convergence_history=[r.consensus_score for r in history],
            rounds_used=len(history),
            agent_conclusions=conclusions,
        )
