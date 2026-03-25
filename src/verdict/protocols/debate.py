"""Structured Debate protocol — Proponent / Opponent / Judge triangle."""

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
from verdict.types import AgentId, OptionName

log = get_logger(__name__)


@protocol_registry.register("structured_debate")
class StructuredDebate(DeliberationProtocol):
    """Multi-round debate with proponent, opponent, and judge roles.

    Each round:
    1. All agents independently evaluate the decision (round 0 only).
    2. The current front-runner's supporters become proponents.
    3. Opponents present counter-arguments.
    4. A designated judge (or the LLM) scores the exchange.
    5. Agents revise their positions based on the exchange.

    Terminates when consensus is reached or max rounds exhausted.
    """

    protocol_type = "structured_debate"

    def __init__(self, *, require_evidence: bool = True, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.require_evidence = require_evidence

    async def execute(
        self,
        decision: Decision,
        agents: list[ReasoningAgent],
    ) -> ProtocolResult:
        if len(agents) < 2:
            from verdict.exceptions import InsufficientAgentsError
            raise InsufficientAgentsError(
                "StructuredDebate requires at least 2 agents",
                provided=len(agents),
                required=2,
            )

        history: list[RoundResult] = []
        conclusions: dict[AgentId, AgentConclusion] = {}
        context = DecisionContext()

        # Round 0: independent analysis
        tasks = [a._timed_reason(decision, context) for a in agents]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for agent, result in zip(agents, results):
            if isinstance(result, AgentConclusion):
                conclusions[agent.agent_id] = result
                context.prior_conclusions[agent.agent_id] = result.model_dump(
                    include={"recommendation", "confidence", "reasoning_chain"}
                )

        initial_votes = [
            VoteRecord(
                agent_id=aid,
                option=c.recommendation,
                confidence=c.confidence,
                reasoning_summary=c.reasoning_chain[-1].conclusion if c.reasoning_chain else "",
            )
            for aid, c in conclusions.items()
        ]
        leader, share = self.tally_votes(initial_votes)
        history.append(RoundResult(
            round_number=0,
            votes=initial_votes,
            consensus_score=self.consensus_score(initial_votes),
            leading_option=leader,
        ))

        # Debate rounds
        for rnd in range(1, self.max_rounds + 1):
            context.round_number = rnd
            context.protocol_phase = "debate"

            proponent_ids = [aid for aid, c in conclusions.items() if c.recommendation == leader]
            opponent_ids = [aid for aid, c in conclusions.items() if c.recommendation != leader]

            if not opponent_ids:
                break

            # Opponents present counter-arguments
            opp_agents = [a for a in agents if a.agent_id in opponent_ids]
            for opp in opp_agents:
                opp_conclusion = conclusions.get(opp.agent_id)
                if opp_conclusion and opp_conclusion.objections:
                    for obj in opp_conclusion.objections[:2]:
                        for pid in proponent_ids:
                            prop = next((a for a in agents if a.agent_id == pid), None)
                            if prop:
                                resp = await prop.respond_to_objection(obj, decision)
                                if resp.revised_confidence is not None:
                                    old_c = conclusions[pid]
                                    conclusions[pid] = old_c.model_copy(
                                        update={"confidence": resp.revised_confidence}
                                    )

            # All agents re-evaluate given new information
            context.prior_conclusions = {
                aid: c.model_dump(include={"recommendation", "confidence", "reasoning_chain"})
                for aid, c in conclusions.items()
            }
            revision_tasks = [a._timed_reason(decision, context) for a in agents]
            revisions = await asyncio.gather(*revision_tasks, return_exceptions=True)
            for agent, rev in zip(agents, revisions):
                if isinstance(rev, AgentConclusion):
                    conclusions[agent.agent_id] = rev

            round_votes = [
                VoteRecord(
                    agent_id=aid,
                    option=c.recommendation,
                    confidence=c.confidence,
                )
                for aid, c in conclusions.items()
            ]
            leader, share = self.tally_votes(round_votes)
            rr = RoundResult(
                round_number=rnd,
                votes=round_votes,
                consensus_score=self.consensus_score(round_votes),
                leading_option=leader,
            )
            history.append(rr)

            if self.check_convergence(history):
                log.info("debate_converged", round=rnd, leader=leader)
                break

        # Build dissent summary
        final_votes = history[-1].votes
        dissenters = [v for v in final_votes if v.option != leader]
        dissent_parts = [
            f"{v.agent_id} favours '{v.option}' (confidence {v.confidence:.2f})"
            for v in dissenters
        ]
        dissent_summary = "; ".join(dissent_parts) if dissent_parts else "Unanimous agreement"

        return ProtocolResult(
            protocol_id=self.protocol_id,
            recommendation=leader,
            confidence=share,
            vote_record=final_votes,
            dissent_summary=dissent_summary,
            convergence_history=[r.consensus_score for r in history],
            rounds_used=len(history),
            agent_conclusions=conclusions,
        )
