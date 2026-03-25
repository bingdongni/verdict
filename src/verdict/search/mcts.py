"""LLM-guided Monte Carlo Tree Search for decision space exploration.

Fuses classical MCTS with LLM-based node expansion and multi-agent
evaluation, producing a search tree where each node represents a
decision option or sub-option.
"""

from __future__ import annotations

import math
import time
from typing import Any

from pydantic import BaseModel, Field

from verdict.logging import get_logger
from verdict.types import JsonDict, NodeValue, OptionName, Score, VisitCount

log = get_logger(__name__)


class SearchNode(BaseModel):
    """A single node in the MCTS decision tree.

    Attributes:
        node_id: Unique identifier.
        option_name: The decision option this node represents.
        parent_id: Parent node (None for root).
        value_sum: Cumulative evaluation score from rollouts.
        visits: Number of times this node has been visited.
        children_ids: IDs of child nodes.
        depth: Depth in the tree (root = 0).
        metadata: Evaluation details from agents.
    """

    node_id: str
    option_name: OptionName
    parent_id: str | None = None
    value_sum: float = 0.0
    visits: VisitCount = 0
    children_ids: list[str] = Field(default_factory=list)
    depth: int = 0
    metadata: JsonDict = Field(default_factory=dict)

    @property
    def mean_value(self) -> NodeValue:
        return self.value_sum / self.visits if self.visits > 0 else 0.0

    @property
    def is_leaf(self) -> bool:
        return len(self.children_ids) == 0


class SearchTree(BaseModel):
    """Container for the full MCTS tree."""

    nodes: dict[str, SearchNode] = Field(default_factory=dict)
    root_id: str = ""

    @property
    def root(self) -> SearchNode | None:
        return self.nodes.get(self.root_id)

    def add_node(self, node: SearchNode) -> None:
        self.nodes[node.node_id] = node
        if node.parent_id and node.parent_id in self.nodes:
            parent = self.nodes[node.parent_id]
            if node.node_id not in parent.children_ids:
                parent.children_ids.append(node.node_id)

    def children(self, node_id: str) -> list[SearchNode]:
        node = self.nodes.get(node_id)
        if not node:
            return []
        return [self.nodes[cid] for cid in node.children_ids if cid in self.nodes]

    @property
    def size(self) -> int:
        return len(self.nodes)

    def best_path(self) -> list[SearchNode]:
        """Trace the path from root to the highest-value leaf."""
        if not self.root:
            return []
        path = [self.root]
        current = self.root
        while current.children_ids:
            kids = self.children(current.node_id)
            if not kids:
                break
            current = max(kids, key=lambda n: n.mean_value)
            path.append(current)
        return path


def ucb1_score(node: SearchNode, parent_visits: int, c: float = 1.41) -> float:
    """Upper Confidence Bound for Trees (UCT) selection score."""
    if node.visits == 0:
        return float("inf")
    exploitation = node.mean_value
    exploration = c * math.sqrt(math.log(parent_visits) / node.visits)
    return exploitation + exploration


class MCTSEngine:
    """Monte Carlo Tree Search engine for decision space exploration.

    Uses pluggable evaluation functions (typically LLM-based) instead
    of random rollouts.  The engine manages the search tree, selection,
    expansion, evaluation, and backpropagation phases.

    Args:
        max_simulations: Hard cap on iteration count.
        exploration_weight: UCB exploration parameter C.
        max_depth: Maximum tree depth.
        time_limit_seconds: Wall-clock budget.
    """

    def __init__(
        self,
        *,
        max_simulations: int = 500,
        exploration_weight: float = 1.41,
        max_depth: int = 15,
        time_limit_seconds: float = 60.0,
    ) -> None:
        self.max_simulations = max_simulations
        self.exploration_weight = exploration_weight
        self.max_depth = max_depth
        self.time_limit = time_limit_seconds

    def search(
        self,
        options: list[str],
        evaluate_fn: Any,  # callable(option_name) -> float in [0,1]
        expand_fn: Any | None = None,  # callable(option_name) -> list[str]
    ) -> SearchResult:
        """Run the MCTS loop synchronously.

        Args:
            options: Initial set of decision options.
            evaluate_fn: Scoring function for leaf nodes.
            expand_fn: Optional function to generate child options.

        Returns:
            A ``SearchResult`` with the best option and full tree.
        """
        tree = SearchTree()
        root = SearchNode(node_id="root", option_name="__root__", depth=0)
        tree.add_node(root)
        tree.root_id = root.node_id

        # Initialise children from the option set
        for i, opt in enumerate(options):
            child = SearchNode(
                node_id=f"opt_{i}",
                option_name=opt,
                parent_id=root.node_id,
                depth=1,
            )
            tree.add_node(child)

        t0 = time.perf_counter()
        sim = 0

        while sim < self.max_simulations:
            if time.perf_counter() - t0 > self.time_limit:
                log.info("mcts_time_limit", simulations=sim)
                break

            # SELECT
            leaf = self._select(tree)

            # EXPAND
            if expand_fn and leaf.depth < self.max_depth and leaf.visits > 2:
                new_options = expand_fn(leaf.option_name)
                for j, sub_opt in enumerate(new_options):
                    child = SearchNode(
                        node_id=f"{leaf.node_id}_c{j}",
                        option_name=sub_opt,
                        parent_id=leaf.node_id,
                        depth=leaf.depth + 1,
                    )
                    tree.add_node(child)
                if tree.children(leaf.node_id):
                    leaf = tree.children(leaf.node_id)[0]

            # EVALUATE
            value = evaluate_fn(leaf.option_name)
            value = max(0.0, min(1.0, float(value)))

            # BACKPROPAGATE
            self._backpropagate(tree, leaf.node_id, value)
            sim += 1

        elapsed = (time.perf_counter() - t0) * 1000

        # Determine winner
        top_children = tree.children(root.node_id)
        if top_children:
            best = max(top_children, key=lambda n: n.mean_value)
        else:
            best = root

        option_scores = {
            n.option_name: n.mean_value
            for n in top_children
        }

        return SearchResult(
            best_option=best.option_name,
            best_score=best.mean_value,
            option_scores=option_scores,
            tree=tree,
            simulations=sim,
            latency_ms=elapsed,
        )

    def _select(self, tree: SearchTree) -> SearchNode:
        """Walk from root to a leaf using UCB1 selection."""
        current = tree.root
        if current is None:
            msg = "Tree has no root"
            raise ValueError(msg)
        while current.children_ids:
            children = tree.children(current.node_id)
            if not children:
                break
            unvisited = [c for c in children if c.visits == 0]
            if unvisited:
                return unvisited[0]
            parent_visits = current.visits
            current = max(
                children,
                key=lambda n: ucb1_score(n, parent_visits, self.exploration_weight),
            )
        return current

    def _backpropagate(self, tree: SearchTree, node_id: str, value: float) -> None:
        """Propagate the evaluation score up to the root."""
        current_id: str | None = node_id
        while current_id is not None:
            node = tree.nodes.get(current_id)
            if node is None:
                break
            node.visits += 1
            node.value_sum += value
            current_id = node.parent_id


class SearchResult(BaseModel):
    """Output of an MCTS search session."""

    best_option: OptionName
    best_score: Score
    option_scores: dict[OptionName, Score] = Field(default_factory=dict)
    tree: SearchTree = Field(default_factory=SearchTree)
    simulations: int = 0
    latency_ms: float = 0.0
