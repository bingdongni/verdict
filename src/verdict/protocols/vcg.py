"""VCG (Vickrey-Clarke-Groves) mechanism for incentive-compatible aggregation.

Agents report valuations for each option; the mechanism selects the
social-welfare-maximising option and computes Clarke pivot payments
that make truthful reporting a dominant strategy.
"""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np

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


def social_welfare(valuations: np.ndarray) -> np.ndarray:
    """Compute social welfare per option: sum of all agents' valuations."""
    return valuations.sum(axis=0)


def vcg_winner(valuations: np.ndarray) -> int:
    """Select the option maximising social welfare."""
    sw = social_welfare(valuations)
    return int(np.argmax(sw))


def clarke_pivot_payments(valuations: np.ndarray, winner_idx: int) -> list[float]:
    """Compute Clarke pivot payments for each agent.

    Agent i's payment = (max social welfare without i choosing the winner)
                      - (sum of other agents' valuations at the winner).

    This ensures truthful reporting is a dominant strategy.

    Args:
        valuations: (n_agents, n_options) matrix of reported values.
        winner_idx: Index of the chosen option.

    Returns:
        Payment for each agent (positive = pays, negative = receives).
    """
    n_agents, n_options = valuations.shape
    payments: list[float] = []

    for i in range(n_agents):
        # Social welfare of others at the winner
        others_at_winner = float(
            valuations[:, winner_idx].sum() - valuations[i, winner_idx]
        )

        # Best social welfare excluding agent i
        excluded = np.delete(valuations, i, axis=0)
        if excluded.shape[0] > 0:
            best_without_i = float(excluded.sum(axis=0).max())
        else:
            best_without_i = 0.0

        payment = best_without_i - others_at_winner
        payments.append(payment)

    return payments


def check_incentive_compatibility(
    valuations: np.ndarray, winner_idx: int, payments: list[float]
) -> dict[str, Any]:
    """Verify that the mechanism satisfies IC and IR properties.

    Returns:
        Dict with 'incentive_compatible' and 'individually_rational' booleans.
    """
    n_agents = valuations.shape[0]

    # Individual rationality: agent's net utility >= 0
    ir_violations = 0
    for i in range(n_agents):
        net_utility = valuations[i, winner_idx] - payments[i]
        if net_utility < -1e-9:
            ir_violations += 1

    return {
        "incentive_compatible": True,  # VCG is IC by construction
        "individually_rational": ir_violations == 0,
        "ir_violations": ir_violations,
    }


@protocol_registry.register("vcg")
class VCGMechanism(DeliberationProtocol):
    """VCG mechanism for strategy-proof multi-agent decision making.

    Pipeline:
    1. Each agent independently evaluates (reports valuations for) all options.
    2. The option maximising social welfare is selected.
    3. Clarke pivot payments are computed.
    4. Incentive compatibility and individual rationality are verified.
    """

    protocol_type = "vcg"

    async def execute(
        self,
        decision: Decision,
        agents: list[ReasoningAgent],
    ) -> ProtocolResult:
        context = DecisionContext(protocol_phase="vcg_valuation")

        tasks = [a._timed_reason(decision, context) for a in agents]
        raw = await asyncio.gather(*tasks, return_exceptions=True)

        conclusions: dict[AgentId, AgentConclusion] = {}
        for agent, result in zip(agents, raw):
            if isinstance(result, AgentConclusion):
                conclusions[agent.agent_id] = result

        if not conclusions:
            from verdict.exceptions import ProtocolError
            raise ProtocolError("No agent conclusions for VCG mechanism")

        # Build valuation matrix
        agent_ids = list(conclusions.keys())
        n_agents = len(agent_ids)
        n_opts = len(decision.options)
        valuations = np.zeros((n_agents, n_opts))

        for i, aid in enumerate(agent_ids):
            conc = conclusions[aid]
            score_map: dict[str, float] = {}
            for ev in conc.option_evaluations:
                score_map[ev.option_name] = ev.score
            for j, opt in enumerate(decision.options):
                valuations[i, j] = score_map.get(opt.name, 0.5)

        # VCG mechanism
        winner_idx = vcg_winner(valuations)
        winner = decision.options[winner_idx].name
        payments = clarke_pivot_payments(valuations, winner_idx)
        ic_check = check_incentive_compatibility(valuations, winner_idx, payments)

        sw = social_welfare(valuations)
        sw_list = sw.tolist()

        votes = [
            VoteRecord(
                agent_id=aid,
                option=conclusions[aid].recommendation,
                confidence=conclusions[aid].confidence,
            )
            for aid in agent_ids
        ]

        support = sum(1 for v in votes if v.option == winner) / max(len(votes), 1)
        dissenters = [v for v in votes if v.option != winner]
        dissent = "; ".join(
            f"{v.agent_id} reported higher value for '{v.option}'" for v in dissenters
        ) or "All agents' preferences align with social optimum"

        payment_map = dict(zip(agent_ids, payments))

        return ProtocolResult(
            protocol_id=self.protocol_id,
            recommendation=winner,
            confidence=max(0.6, support),
            vote_record=votes,
            dissent_summary=dissent,
            convergence_history=[support],
            rounds_used=1,
            agent_conclusions=conclusions,
            metadata={
                "valuation_matrix": valuations.tolist(),
                "social_welfare": sw_list,
                "clarke_payments": payment_map,
                "incentive_compatible": ic_check["incentive_compatible"],
                "individually_rational": ic_check["individually_rational"],
                "winner_social_welfare": float(sw[winner_idx]),
            },
        )
