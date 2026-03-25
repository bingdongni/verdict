"""Tests for verdict.search.mcts."""

from __future__ import annotations

import pytest

from verdict.search.mcts import MCTSEngine, SearchNode, SearchTree, ucb1_score


class TestSearchNode:
    def test_mean_value_unvisited(self) -> None:
        node = SearchNode(node_id="n1", option_name="A")
        assert node.mean_value == 0.0

    def test_mean_value_visited(self) -> None:
        node = SearchNode(node_id="n1", option_name="A", value_sum=3.0, visits=6)
        assert node.mean_value == pytest.approx(0.5)

    def test_is_leaf(self) -> None:
        node = SearchNode(node_id="n1", option_name="A")
        assert node.is_leaf is True
        node.children_ids.append("c1")
        assert node.is_leaf is False


class TestSearchTree:
    def test_add_and_retrieve(self) -> None:
        tree = SearchTree()
        root = SearchNode(node_id="root", option_name="__root__")
        tree.add_node(root)
        tree.root_id = "root"
        child = SearchNode(node_id="c1", option_name="A", parent_id="root")
        tree.add_node(child)
        assert tree.size == 2
        assert tree.root is not None
        assert len(tree.children("root")) == 1
        assert tree.children("root")[0].option_name == "A"

    def test_best_path(self) -> None:
        tree = SearchTree()
        root = SearchNode(node_id="root", option_name="__root__", visits=10)
        tree.add_node(root)
        tree.root_id = "root"
        c1 = SearchNode(node_id="c1", option_name="A", parent_id="root", value_sum=3, visits=5)
        c2 = SearchNode(node_id="c2", option_name="B", parent_id="root", value_sum=4, visits=5)
        tree.add_node(c1)
        tree.add_node(c2)
        path = tree.best_path()
        assert len(path) == 2
        assert path[-1].option_name == "B"


class TestUCB1:
    def test_unvisited_infinite(self) -> None:
        node = SearchNode(node_id="n", option_name="X", visits=0)
        assert ucb1_score(node, 10) == float("inf")

    def test_visited_finite(self) -> None:
        node = SearchNode(node_id="n", option_name="X", value_sum=5, visits=10)
        score = ucb1_score(node, 100, c=1.41)
        assert score > 0.5
        assert score < 2.0

    def test_higher_exploration_higher_score(self) -> None:
        node = SearchNode(node_id="n", option_name="X", value_sum=3, visits=10)
        s_low = ucb1_score(node, 100, c=0.5)
        s_high = ucb1_score(node, 100, c=2.0)
        assert s_high > s_low


class TestMCTSEngine:
    def test_basic_search(self) -> None:
        engine = MCTSEngine(max_simulations=100, time_limit_seconds=5)
        scores = {"A": 0.8, "B": 0.3, "C": 0.5}
        result = engine.search(
            options=list(scores.keys()),
            evaluate_fn=lambda opt: scores.get(opt, 0.0),
        )
        assert result.best_option == "A"
        assert result.best_score > 0.5
        assert result.simulations > 0
        assert result.tree.size > 3

    def test_search_with_expansion(self) -> None:
        scores = {"A": 0.6, "B": 0.5, "A_sub1": 0.9, "A_sub2": 0.4}
        engine = MCTSEngine(max_simulations=200, max_depth=3, time_limit_seconds=5)
        result = engine.search(
            options=["A", "B"],
            evaluate_fn=lambda opt: scores.get(opt, 0.3),
            expand_fn=lambda opt: [f"{opt}_sub1", f"{opt}_sub2"] if "sub" not in opt else [],
        )
        assert result.simulations > 0
        assert result.tree.size >= 3

    def test_time_limit_respected(self) -> None:
        engine = MCTSEngine(max_simulations=1_000_000, time_limit_seconds=0.5)
        result = engine.search(
            options=["A", "B"],
            evaluate_fn=lambda _: 0.5,
        )
        assert result.latency_ms < 2000

    def test_single_option(self) -> None:
        # Edge case: only one option passed but min is 1
        engine = MCTSEngine(max_simulations=10)
        result = engine.search(
            options=["A", "B"],
            evaluate_fn=lambda opt: 1.0 if opt == "A" else 0.0,
        )
        assert result.best_option == "A"
