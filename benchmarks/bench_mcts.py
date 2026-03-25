"""MCTS engine performance benchmark.

Measures throughput and convergence across varying simulation counts
and option-space sizes.

Run with: python benchmarks/bench_mcts.py
"""

from __future__ import annotations

import time
from typing import Any

from verdict.search.mcts import MCTSEngine


def _evaluator(scores: dict[str, float]):
    def fn(opt: str) -> float:
        return scores.get(opt, 0.3)
    return fn


def bench_simulation_count() -> None:
    """Measure throughput vs simulation budget."""
    options = [f"opt_{i}" for i in range(5)]
    scores = {f"opt_{i}": 0.2 + i * 0.15 for i in range(5)}
    evaluate = _evaluator(scores)

    print("=== Simulation Count Benchmark ===")
    print(f"{'Simulations':<15} {'Time (ms)':<12} {'Best':<10} {'Score':<10}")
    print("-" * 50)

    for n_sims in [50, 100, 500, 1000, 5000]:
        engine = MCTSEngine(max_simulations=n_sims, time_limit_seconds=30)
        t0 = time.perf_counter()
        result = engine.search(options, evaluate)
        elapsed = (time.perf_counter() - t0) * 1000
        print(f"{n_sims:<15} {elapsed:<12.1f} {result.best_option:<10} {result.best_score:<10.4f}")


def bench_option_space() -> None:
    """Measure scaling with option count."""
    print("\n=== Option Space Benchmark ===")
    print(f"{'Options':<12} {'Sims':<8} {'Time (ms)':<12} {'Tree Size':<12}")
    print("-" * 50)

    for n_opts in [3, 5, 10, 20, 50]:
        options = [f"opt_{i}" for i in range(n_opts)]
        scores = {f"opt_{i}": i / n_opts for i in range(n_opts)}
        evaluate = _evaluator(scores)
        engine = MCTSEngine(max_simulations=500, time_limit_seconds=10)
        t0 = time.perf_counter()
        result = engine.search(options, evaluate)
        elapsed = (time.perf_counter() - t0) * 1000
        print(f"{n_opts:<12} {result.simulations:<8} {elapsed:<12.1f} {result.tree.size:<12}")


def bench_expansion() -> None:
    """Benchmark with dynamic node expansion."""
    print("\n=== Expansion Benchmark ===")
    base_scores: dict[str, float] = {"A": 0.5, "B": 0.6, "A_1": 0.7, "A_2": 0.4, "B_1": 0.8, "B_2": 0.3}

    def expand(opt: str) -> list[str]:
        if "_" not in opt:
            return [f"{opt}_1", f"{opt}_2"]
        return []

    engine = MCTSEngine(max_simulations=1000, max_depth=3, time_limit_seconds=10)
    t0 = time.perf_counter()
    result = engine.search(["A", "B"], _evaluator(base_scores), expand_fn=expand)
    elapsed = (time.perf_counter() - t0) * 1000

    print(f"Best: {result.best_option} ({result.best_score:.4f})")
    print(f"Tree size: {result.tree.size}")
    print(f"Simulations: {result.simulations}")
    print(f"Time: {elapsed:.1f}ms")

    path = result.tree.best_path()
    print(f"Best path: {' -> '.join(n.option_name for n in path)}")


if __name__ == "__main__":
    bench_simulation_count()
    bench_option_space()
    bench_expansion()
