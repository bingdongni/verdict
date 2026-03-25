"""Pareto optimality verification and frontier computation."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field

from verdict.types import OptionName, Score


class ParetoSolution(BaseModel):
    """A point on the Pareto frontier."""

    option: OptionName
    scores: dict[str, float] = Field(default_factory=dict)
    is_frontier: bool = False


class ParetoReport(BaseModel):
    """Result of a Pareto analysis."""

    frontier: list[ParetoSolution] = Field(default_factory=list)
    dominated: list[ParetoSolution] = Field(default_factory=list)
    target_on_frontier: bool = False
    nearest_frontier_point: ParetoSolution | None = None
    improvement_suggestions: list[str] = Field(default_factory=list)


def dominates(a: np.ndarray, b: np.ndarray) -> bool:
    """True if point *a* Pareto-dominates *b* (all >=, at least one >)."""
    return bool(np.all(a >= b) and np.any(a > b))


def compute_pareto_frontier(
    points: dict[OptionName, dict[str, float]],
) -> ParetoReport:
    """Identify the Pareto frontier from a set of scored options.

    Uses pairwise dominance checking with early termination.

    Args:
        points: Mapping from option name to objective scores
                (higher is better for all objectives after normalisation).

    Returns:
        A ``ParetoReport`` with frontier members and dominated options.
    """
    if not points:
        return ParetoReport()

    names = list(points.keys())
    obj_keys = sorted({k for scores in points.values() for k in scores})
    n = len(names)
    matrix = np.zeros((n, len(obj_keys)))
    for i, name in enumerate(names):
        for j, key in enumerate(obj_keys):
            matrix[i, j] = points[name].get(key, 0.0)

    is_dominated = [False] * n
    for i in range(n):
        if is_dominated[i]:
            continue
        for j in range(n):
            if i == j or is_dominated[j]:
                continue
            if dominates(matrix[j], matrix[i]):
                is_dominated[i] = True
                break

    frontier: list[ParetoSolution] = []
    dominated_list: list[ParetoSolution] = []
    for i, name in enumerate(names):
        sol = ParetoSolution(
            option=name,
            scores=points[name],
            is_frontier=not is_dominated[i],
        )
        if not is_dominated[i]:
            frontier.append(sol)
        else:
            dominated_list.append(sol)

    return ParetoReport(frontier=frontier, dominated=dominated_list)


def check_pareto_optimality(
    target: OptionName,
    points: dict[OptionName, dict[str, float]],
) -> ParetoReport:
    """Check whether a specific option lies on the Pareto frontier.

    If it does not, suggest the nearest frontier point as an improvement.
    """
    report = compute_pareto_frontier(points)
    report.target_on_frontier = any(s.option == target for s in report.frontier)

    if not report.target_on_frontier and report.frontier:
        target_scores = points.get(target, {})
        obj_keys = sorted(target_scores.keys())
        target_vec = np.array([target_scores.get(k, 0.0) for k in obj_keys])

        best_dist = float("inf")
        best_sol: ParetoSolution | None = None
        for sol in report.frontier:
            sol_vec = np.array([sol.scores.get(k, 0.0) for k in obj_keys])
            dist = float(np.linalg.norm(sol_vec - target_vec))
            if dist < best_dist:
                best_dist = dist
                best_sol = sol

        report.nearest_frontier_point = best_sol
        if best_sol:
            for k in obj_keys:
                delta = best_sol.scores.get(k, 0.0) - target_scores.get(k, 0.0)
                if delta > 0.01:
                    report.improvement_suggestions.append(
                        f"Improve '{k}' by {delta:.3f} (toward '{best_sol.option}')"
                    )

    return report
