"""Nash Bargaining protocol — multi-party interest balancing with fairness guarantees."""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
from scipy.optimize import minimize

from verdict.agents.base import AgentConclusion, ReasoningAgent
from verdict.core.decision import Decision, DecisionContext
from verdict.logging import get_logger
from verdict.protocols.base import (
    DeliberationProtocol,
    ProtocolResult,
    VoteRecord,
    protocol_registry,
)
from verdict.types import AgentId, OptionName

log = get_logger(__name__)


def nash_bargaining_solution(
    utilities: np.ndarray,
    disagreement: np.ndarray,
) -> int:
    """Compute the Nash bargaining solution for an (S x O) utility matrix.

    The NBS maximises the product of surplus utilities over the
    disagreement point across all stakeholders.

    Args:
        utilities: Shape (n_stakeholders, n_options) — utility per party per option.
        disagreement: Shape (n_stakeholders,) — fallback utility if no deal.

    Returns:
        Index of the option that maximises the Nash product.
    """
    n_stk, n_opt = utilities.shape
    best_idx = 0
    best_product = -float("inf")

    for j in range(n_opt):
        surplus = utilities[:, j] - disagreement
        if np.any(surplus <= 0):
            continue
        product = float(np.prod(surplus))
        if product > best_product:
            best_product = product
            best_idx = j

    if best_product <= 0:
        social_welfare = utilities.sum(axis=0)
        best_idx = int(np.argmax(social_welfare))

    return best_idx


def weighted_nash_solution(
    utilities: np.ndarray,
    disagreement: np.ndarray,
    weights: np.ndarray,
) -> int:
    """Weighted Nash bargaining: maximise product of (surplus ** weight).

    Args:
        utilities: (n_stk, n_opt) utility matrix.
        disagreement: (n_stk,) disagreement point.
        weights: (n_stk,) bargaining weights (influence).

    Returns:
        Index of the winning option.
    """
    n_stk, n_opt = utilities.shape
    best_idx = 0
    best_val = -float("inf")

    for j in range(n_opt):
        surplus = utilities[:, j] - disagreement
        if np.any(surplus <= 0):
            continue
        log_product = float(np.sum(weights * np.log(np.maximum(surplus, 1e-12))))
        if log_product > best_val:
            best_val = log_product
            best_idx = j

    if best_val == -float("inf"):
        best_idx = int(np.argmax(utilities.sum(axis=0)))

    return best_idx


@protocol_registry.register("nash_bargaining")
class NashBargaining(DeliberationProtocol):
    """Multi-stakeholder negotiation using the Nash Bargaining Solution.

    Pipeline:
    1. Each agent independently evaluates all options.
    2. A utility matrix (stakeholders × options) is constructed.
    3. The disagreement point is estimated (worst option per stakeholder).
    4. The Nash product is maximised to find the fairest option.
    5. The weighted variant uses stakeholder influence as bargaining power.
    """

    protocol_type = "nash_bargaining"

    async def execute(
        self,
        decision: Decision,
        agents: list[ReasoningAgent],
    ) -> ProtocolResult:
        context = DecisionContext(protocol_phase="nash_bargaining")

        # Phase 1: independent evaluation
        tasks = [a._timed_reason(decision, context) for a in agents]
        raw = await asyncio.gather(*tasks, return_exceptions=True)

        conclusions: dict[AgentId, AgentConclusion] = {}
        for agent, result in zip(agents, raw):
            if isinstance(result, AgentConclusion):
                conclusions[agent.agent_id] = result

        if not conclusions:
            from verdict.exceptions import ProtocolError
            raise ProtocolError("No agent conclusions available for Nash bargaining")

        # Phase 2: build utility matrix
        n_agents = len(conclusions)
        n_opts = len(decision.options)
        utilities = np.zeros((n_agents, n_opts))
        agent_ids = list(conclusions.keys())

        for i, aid in enumerate(agent_ids):
            conc = conclusions[aid]
            score_map: dict[str, float] = {}
            for ev in conc.option_evaluations:
                score_map[ev.option_name] = ev.score
            for j, opt in enumerate(decision.options):
                utilities[i, j] = score_map.get(opt.name, 0.5)

        # Phase 3: disagreement point = min utility per agent
        disagreement = utilities.min(axis=1)

        # Phase 4: compute Nash solution
        weights = np.ones(n_agents) / n_agents
        if decision.stakeholders:
            w_map = decision.stakeholder_set.influence_weights()
            for i, aid in enumerate(agent_ids):
                for s in decision.stakeholders:
                    if s.name in aid or aid in s.name:
                        weights[i] = w_map.get(s.name, 1.0 / n_agents)
                        break

        winner_idx = weighted_nash_solution(utilities, disagreement, weights)
        winner = decision.options[winner_idx].name

        # Phase 5: compute surplus analysis
        surplus = utilities[:, winner_idx] - disagreement
        nash_product = float(np.prod(np.maximum(surplus, 1e-12)))

        votes = [
            VoteRecord(
                agent_id=aid,
                option=conclusions[aid].recommendation,
                confidence=conclusions[aid].confidence,
            )
            for aid in agent_ids
        ]

        vote_share = sum(1 for v in votes if v.option == winner) / max(len(votes), 1)
        dissenters = [v for v in votes if v.option != winner]
        dissent = "; ".join(
            f"{v.agent_id} prefers '{v.option}'" for v in dissenters
        ) or "All agents agree with Nash solution"

        return ProtocolResult(
            protocol_id=self.protocol_id,
            recommendation=winner,
            confidence=max(0.5, min(0.95, vote_share + 0.1)),
            vote_record=votes,
            dissent_summary=dissent,
            convergence_history=[vote_share],
            rounds_used=1,
            agent_conclusions=conclusions,
            metadata={
                "utility_matrix": utilities.tolist(),
                "disagreement_point": disagreement.tolist(),
                "nash_product": nash_product,
                "surplus": surplus.tolist(),
                "bargaining_weights": weights.tolist(),
            },
        )
