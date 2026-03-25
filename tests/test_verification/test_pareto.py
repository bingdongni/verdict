"""Tests for verdict.verification.pareto."""

import pytest

from verdict.verification.pareto import (
    ParetoReport,
    check_pareto_optimality,
    compute_pareto_frontier,
    dominates,
)

import numpy as np


class TestDominates:
    def test_strict_dominance(self) -> None:
        assert dominates(np.array([3, 4]), np.array([2, 3])) is True

    def test_equal_no_dominance(self) -> None:
        assert dominates(np.array([3, 3]), np.array([3, 3])) is False

    def test_partial_no_dominance(self) -> None:
        assert dominates(np.array([4, 2]), np.array([3, 3])) is False


class TestParetoFrontier:
    def test_simple_frontier(self) -> None:
        points = {
            "A": {"x": 0.9, "y": 0.1},
            "B": {"x": 0.5, "y": 0.5},
            "C": {"x": 0.1, "y": 0.9},
            "D": {"x": 0.3, "y": 0.3},  # dominated by B
        }
        report = compute_pareto_frontier(points)
        frontier_names = {s.option for s in report.frontier}
        assert "A" in frontier_names
        assert "B" in frontier_names
        assert "C" in frontier_names
        assert "D" not in frontier_names
        assert len(report.dominated) == 1

    def test_all_on_frontier(self) -> None:
        points = {
            "A": {"x": 1.0, "y": 0.0},
            "B": {"x": 0.0, "y": 1.0},
        }
        report = compute_pareto_frontier(points)
        assert len(report.frontier) == 2
        assert len(report.dominated) == 0

    def test_empty_input(self) -> None:
        report = compute_pareto_frontier({})
        assert len(report.frontier) == 0


class TestCheckParetoOptimality:
    def test_on_frontier(self) -> None:
        points = {"A": {"x": 0.8}, "B": {"x": 0.5}}
        report = check_pareto_optimality("A", points)
        assert report.target_on_frontier is True

    def test_dominated(self) -> None:
        points = {
            "A": {"x": 0.9, "y": 0.8},
            "B": {"x": 0.5, "y": 0.5},
        }
        report = check_pareto_optimality("B", points)
        assert report.target_on_frontier is False
        assert report.nearest_frontier_point is not None
        assert report.nearest_frontier_point.option == "A"
        assert len(report.improvement_suggestions) > 0
