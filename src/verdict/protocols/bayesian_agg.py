"""Bayesian belief aggregation — weighted fusion of agent probability estimates."""

from __future__ import annotations

import asyncio
import math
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


def log_linear_pool(
    beliefs: list[dict[OptionName, float]],
    weights: list[float],
) -> dict[OptionName, float]:
    """Combine probability distributions via the logarithmic opinion pool.

    Each agent supplies P(option) and a weight.  The aggregate is
    proportional to the product of weighted individual densities
    (equivalent to a linear combination in log-space).
    """
    if not beliefs:
        return {}
    all_opts = set()
    for b in beliefs:
        all_opts.update(b.keys())
    log_agg: dict[str, float] = {o: 0.0 for o in all_opts}
    total_w = sum(weights) or 1.0
    for b, w in zip(beliefs, weights):
        nw = w / total_w
        for opt in all_opts:
            p = max(1e-9, b.get(opt, 1e-9))
            log_agg[opt] += nw * math.log(p)
    # Exponentiate and normalise
    max_log = max(log_agg.values())
    raw = {o: math.exp(v - max_log) for o, v in log_agg.items()}
    total = sum(raw.values())
    return {o: v / total for o, v in raw.items()} if total > 0 else raw


def linear_pool(
    beliefs: list[dict[OptionName, float]],
    weights: list[float],
) -> dict[OptionName, float]:
    """Simple weighted average of probability distributions."""
    if not beliefs:
        return {}
    all_opts: set[str] = set()
    for b in beliefs:
        all_opts.update(b.keys())
    total_w = sum(weights) or 1.0
    agg: dict[str, float] = {o: 0.0 for o in all_opts}
    for b, w in zip(beliefs, weights):
        nw = w / total_w
        for opt in all_opts:
            agg[opt] += nw * b.get(opt, 0.0)
    return agg


@protocol_registry.register("bayesian_aggregation")
class BayesianAggregation(DeliberationProtocol):
    """Aggregate agent beliefs using Bayesian opinion pooling.

    Pipeline:
    1. Each agent reasons independently and outputs per-option scores.
    2. Scores are normalised to probability distributions.
    3. Agent weights are derived from historical calibration or confidence.
    4. Beliefs are fused via the logarithmic opinion pool.
    5. The option with the highest posterior wins.
    """

    protocol_type = "bayesian_aggregation"

    def __init__(self, *, pool_method: str = "log_linear", prior_weight: float = 0.1, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.pool_method = pool_method
        self.prior_weight = prior_weight

    async def execute(
        self,
        decision: Decision,
        agents: list[ReasoningAgent],
    ) -> ProtocolResult:
        context = DecisionContext(protocol_phase="bayesian_aggregation")

        tasks = [a._timed_reason(decision, context) for a in agents]
        raw_results = await asyncio.gather(*tasks, return_exceptions=True)

        conclusions: dict[AgentId, AgentConclusion] = {}
        beliefs: list[dict[OptionName, float]] = []
        weights: list[float] = []

        for agent, result in zip(agents, raw_results):
            if isinstance(result, AgentConclusion):
                conclusions[agent.agent_id] = result
                dist = self._scores_to_distribution(result, decision)
                beliefs.append(dist)
                weights.append(result.confidence)

        if not beliefs:
            from verdict.exceptions import ProtocolError
            raise ProtocolError("No agent produced a valid conclusion")

        # Add uniform prior
        n_opts = len(decision.options)
        uniform = {o.name: 1.0 / n_opts for o in decision.options}
        beliefs.insert(0, uniform)
        weights.insert(0, self.prior_weight)

        if self.pool_method == "log_linear":
            aggregated = log_linear_pool(beliefs, weights)
        else:
            aggregated = linear_pool(beliefs, weights)

        winner = max(aggregated, key=aggregated.get)  # type: ignore[arg-type]
        confidence = aggregated[winner]

        votes = [
            VoteRecord(
                agent_id=aid,
                option=c.recommendation,
                confidence=c.confidence,
            )
            for aid, c in conclusions.items()
        ]

        return ProtocolResult(
            protocol_id=self.protocol_id,
            recommendation=winner,
            confidence=confidence,
            vote_record=votes,
            convergence_history=[self.consensus_score(votes)],
            rounds_used=1,
            agent_conclusions=conclusions,
            metadata={"aggregated_distribution": aggregated},
        )

    @staticmethod
    def _scores_to_distribution(
        conclusion: AgentConclusion, decision: Decision
    ) -> dict[OptionName, float]:
        """Convert per-option evaluation scores into a probability distribution."""
        scores: dict[OptionName, float] = {}
        for ev in conclusion.option_evaluations:
            scores[ev.option_name] = max(1e-6, ev.score)
        for opt in decision.options:
            if opt.name not in scores:
                scores[opt.name] = 0.5
        total = sum(scores.values())
        return {k: v / total for k, v in scores.items()} if total > 0 else scores
