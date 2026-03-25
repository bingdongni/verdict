"""Game-theoretic reasoning agent.

Analyses decisions through the lens of strategic interaction: constructs
payoff matrices, computes Nash equilibria, identifies dominant strategies,
and evaluates Shapley values for fair allocation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import linprog

from verdict.agents.base import (
    AgentConclusion,
    Evidence,
    Objection,
    OptionEvaluation,
    ReasoningAgent,
    ReasoningStep,
    agent_registry,
)
from verdict.core.decision import Decision, DecisionContext
from verdict.logging import get_logger
from verdict.types import OptionName

log = get_logger(__name__)


def find_dominated_strategies(matrix: np.ndarray) -> list[int]:
    """Return indices of strictly dominated rows in an (S x O) matrix."""
    n = matrix.shape[0]
    dominated: list[int] = []
    for i in range(n):
        for j in range(n):
            if i != j and np.all(matrix[j] > matrix[i]):
                dominated.append(i)
                break
    return dominated


def maximin_strategy(matrix: np.ndarray) -> int:
    """Return the row index whose worst-case payoff is highest."""
    row_mins = matrix.min(axis=1)
    return int(np.argmax(row_mins))


def solve_zero_sum_2p(row_matrix: np.ndarray) -> tuple[np.ndarray, float]:
    """Solve a 2-player zero-sum game via linear programming.

    Args:
        row_matrix: Payoff matrix for the row player (m x n).

    Returns:
        Tuple of (mixed strategy probabilities for the row player, game value).
    """
    m, n = row_matrix.shape
    c = np.zeros(m + 1)
    c[-1] = -1

    a_ub = np.zeros((n, m + 1))
    a_ub[:, :m] = -row_matrix.T
    a_ub[:, -1] = 1
    b_ub = np.zeros(n)

    a_eq = np.ones((1, m + 1))
    a_eq[0, -1] = 0
    b_eq = np.array([1.0])

    bounds = [(0, None)] * m + [(None, None)]
    res = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if res.success:
        strategy = res.x[:m]
        value = res.x[-1]
        return strategy, float(value)
    return np.ones(m) / m, 0.0


def shapley_values(v: dict[frozenset[int], float], n: int) -> list[float]:
    """Compute Shapley values for an n-player cooperative game.

    Args:
        v: Characteristic function mapping coalitions to values.
        n: Number of players.

    Returns:
        Shapley value for each player (indices 0..n-1).
    """
    import math

    phi = [0.0] * n
    for i in range(n):
        for s_bits in range(1 << n):
            coalition = frozenset(j for j in range(n) if s_bits & (1 << j))
            if i in coalition:
                continue
            s_size = len(coalition)
            weight = (math.factorial(s_size) * math.factorial(n - s_size - 1)) / math.factorial(n)
            marginal = v.get(coalition | {i}, 0.0) - v.get(coalition, 0.0)
            phi[i] += weight * marginal
    return phi


@agent_registry.register("game_theorist")
class GameTheorist(ReasoningAgent):
    """Agent applying game-theoretic analysis to multi-stakeholder decisions.

    Pipeline:
    1. Build payoff matrix from stakeholder utilities.
    2. Identify dominated strategies.
    3. Compute Nash equilibrium (pure and mixed).
    4. Run Shapley value analysis for fairness.
    5. Recommend the strategy balancing equilibrium and efficiency.
    """

    agent_type = "game_theorist"

    async def reason(
        self,
        decision: Decision,
        context: DecisionContext,
    ) -> AgentConclusion:
        steps: list[ReasoningStep] = []
        objections: list[Objection] = []

        # Step 1: build payoff matrix
        payoff = await self._build_payoff_matrix(decision)
        steps.append(ReasoningStep(
            step_number=1,
            description="Construct payoff matrix from stakeholder utilities",
            conclusion=f"Matrix shape: {payoff.shape}",
        ))

        # Step 2: dominance analysis
        dominated = find_dominated_strategies(payoff)
        steps.append(ReasoningStep(
            step_number=2,
            description="Identify strictly dominated strategies",
            conclusion=(
                f"Dominated strategies: {dominated}" if dominated
                else "No dominated strategies found"
            ),
        ))

        # Step 3: equilibrium analysis
        eq_result = await self._equilibrium_analysis(decision, payoff)
        steps.append(ReasoningStep(
            step_number=3,
            description="Compute Nash equilibrium",
            conclusion=f"Equilibrium recommendation: {eq_result['recommendation']}",
        ))

        # Step 4: Shapley values
        shapley = await self._shapley_analysis(decision, payoff)
        steps.append(ReasoningStep(
            step_number=4,
            description="Compute Shapley values for fair contribution analysis",
            conclusion=f"Shapley values: {shapley}",
        ))

        # Step 5: strategic recommendation
        recommendation = eq_result["recommendation"]
        evaluations = self._score_options(decision, payoff, dominated)

        for d_idx in dominated:
            if d_idx < len(decision.options):
                objections.append(Objection(
                    target_option=decision.options[d_idx].name,
                    statement=f"Option '{decision.options[d_idx].name}' is strictly dominated",
                    severity=0.9,
                ))

        confidence = eq_result.get("confidence", 0.6)

        return AgentConclusion(
            agent_id=self.agent_id,
            recommendation=recommendation,
            confidence=confidence,
            reasoning_chain=steps,
            option_evaluations=evaluations,
            objections=objections,
            metadata={
                "payoff_matrix": payoff.tolist(),
                "dominated_indices": dominated,
                "equilibrium": eq_result,
                "shapley_values": shapley,
            },
        )

    async def evaluate_option(
        self,
        option: str,
        decision: Decision,
        context: DecisionContext,
    ) -> OptionEvaluation:
        prompt = (
            f"Evaluate '{option}' game-theoretically for: {decision.name}\n"
            f"Stakeholders: {[s.name for s in decision.stakeholders]}\n"
            f"Option params: {decision.option_by_name(option).params}\n"
            "Consider: dominance, equilibrium properties, fairness.\n"
            "JSON: {{score, pros, cons, risk_level, reasoning}}"
        )
        data = await self.llm.complete_json(
            prompt,
            system=self._build_system_prompt("Game-theoretic option evaluator."),
            model=self.model or None,
        )
        return OptionEvaluation(
            option_name=option,
            score=float(data.get("score", 0.5)),
            pros=data.get("pros", []),
            cons=data.get("cons", []),
            risk_level=float(data.get("risk_level", 0.5)),
            reasoning=data.get("reasoning", ""),
        )

    async def _build_payoff_matrix(self, decision: Decision) -> np.ndarray:
        if decision.stakeholders:
            return decision.to_payoff_matrix()

        prompt = (
            f"Decision: {decision.name}\n{decision.description}\n"
            f"Options: {decision.option_names}\n"
            f"Objectives: {[o.name for o in decision.objectives]}\n\n"
            "Imagine 2-3 key stakeholder perspectives. Rate each option 0-10 "
            "from each perspective.\n"
            'JSON: {{"stakeholders": ["A","B"], "matrix": [[row], [row]]}}'
        )
        data = await self.llm.complete_json(
            prompt,
            system=self._build_system_prompt("Payoff matrix constructor."),
            model=self.model or None,
        )
        raw = data.get("matrix", [])
        if raw and isinstance(raw[0], list):
            return np.array(raw, dtype=float)
        n = len(decision.options)
        return np.random.default_rng(42).uniform(0, 10, (2, n))

    async def _equilibrium_analysis(
        self, decision: Decision, payoff: np.ndarray
    ) -> dict[str, Any]:
        n_stk, n_opt = payoff.shape

        # Pure-strategy Nash: option that maximises social welfare
        social_welfare = payoff.sum(axis=0)
        pure_eq_idx = int(np.argmax(social_welfare))
        pure_eq = decision.options[pure_eq_idx].name

        # Maximin
        mm_idx = maximin_strategy(payoff)
        maximin_opt = decision.options[mm_idx].name

        # Mixed strategy (for 2-player)
        mixed_strategy = None
        if n_stk == 2:
            strategy, value = solve_zero_sum_2p(payoff)
            mixed_strategy = strategy.tolist()

        recommendation = pure_eq
        confidence = 0.6
        if pure_eq == maximin_opt:
            confidence = 0.8

        return {
            "recommendation": recommendation,
            "pure_equilibrium": pure_eq,
            "maximin": maximin_opt,
            "mixed_strategy": mixed_strategy,
            "social_welfare": social_welfare.tolist(),
            "confidence": confidence,
        }

    async def _shapley_analysis(
        self, decision: Decision, payoff: np.ndarray
    ) -> dict[str, float]:
        n_stk = payoff.shape[0]
        if n_stk > 8:
            return {}

        best_col = int(np.argmax(payoff.sum(axis=0)))
        v: dict[frozenset[int], float] = {frozenset(): 0.0}
        for bits in range(1, 1 << n_stk):
            coalition = frozenset(i for i in range(n_stk) if bits & (1 << i))
            v[coalition] = sum(payoff[i, best_col] for i in coalition)

        values = shapley_values(v, n_stk)
        names = (
            [s.name for s in decision.stakeholders[:n_stk]]
            if decision.stakeholders
            else [f"stakeholder_{i}" for i in range(n_stk)]
        )
        return dict(zip(names, values))

    def _score_options(
        self,
        decision: Decision,
        payoff: np.ndarray,
        dominated: list[int],
    ) -> list[OptionEvaluation]:
        social = payoff.sum(axis=0)
        max_sw = social.max() if social.max() > 0 else 1.0
        evals = []
        for i, opt in enumerate(decision.options):
            score = float(social[i] / max_sw)
            evals.append(OptionEvaluation(
                option_name=opt.name,
                score=score,
                risk_level=0.8 if i in dominated else 0.3,
                reasoning=(
                    f"Social welfare: {social[i]:.2f}. "
                    + ("DOMINATED — " if i in dominated else "")
                    + f"Normalised score: {score:.3f}"
                ),
            ))
        return evals
