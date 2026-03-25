"""Verification layer performance benchmark.

Measures overhead of Pareto frontier computation and full verification suite.

Run with: python benchmarks/bench_verification.py
"""

from __future__ import annotations

import time

import numpy as np

from verdict.verification.pareto import compute_pareto_frontier
from verdict.verification.verifier import DecisionVerifier


def bench_pareto_scaling() -> None:
    """Measure Pareto frontier computation time vs problem size."""
    print("=== Pareto Frontier Benchmark ===")
    print(f"{'Options':<10} {'Objectives':<12} {'Frontier':<10} {'Time (ms)':<12}")
    print("-" * 48)

    rng = np.random.default_rng(42)
    for n_opts in [10, 50, 100, 500]:
        for n_obj in [2, 3, 5]:
            points = {}
            for i in range(n_opts):
                points[f"opt_{i}"] = {
                    f"obj_{j}": float(rng.random()) for j in range(n_obj)
                }
            t0 = time.perf_counter()
            report = compute_pareto_frontier(points)
            elapsed = (time.perf_counter() - t0) * 1000
            print(
                f"{n_opts:<10} {n_obj:<12} "
                f"{len(report.frontier):<10} {elapsed:<12.2f}"
            )


def bench_full_verification() -> None:
    """Measure full verification suite overhead."""
    print("\n=== Full Verification Benchmark ===")
    verifier = DecisionVerifier()

    for n_opts in [3, 10, 25]:
        scores = {
            f"opt_{i}": {f"agent_{j}": float(np.random.default_rng(i + j).random()) for j in range(5)}
            for i in range(n_opts)
        }
        chains = [
            [f"Step {s} for agent {a}" for s in range(5)]
            for a in range(5)
        ]
        votes = {f"opt_{i}": max(1, 5 - i) for i in range(min(n_opts, 4))}

        t0 = time.perf_counter()
        report = verifier.verify(
            recommendation="opt_0",
            confidence=0.75,
            option_scores=scores,
            reasoning_chains=chains,
            vote_distribution=votes,
            dissent_summary="Some agents disagree",
        )
        elapsed = (time.perf_counter() - t0) * 1000
        print(
            f"Options={n_opts:<4} Health={report.health_score:.3f} "
            f"Passed={report.passed} Failed={report.failed} "
            f"Time={elapsed:.2f}ms"
        )


if __name__ == "__main__":
    bench_pareto_scaling()
    bench_full_verification()
