# Decision Verification

Verdict's verification layer runs automated quality checks on every decision, producing a **health score** that quantifies how trustworthy the recommendation is.

## Available Checks

| Check | What It Tests | Pass Condition |
|-------|--------------|----------------|
| `logical_consistency` | Reasoning chains for contradictions | No contradictory conclusions |
| `pareto_optimality` | Recommendation on the efficient frontier | Not Pareto-dominated |
| `confidence_calibration` | Confidence vs actual vote distribution | Gap < 15% |
| `robustness` | Sensitivity to small perturbations | Margin over runner-up > 10% |
| `dissent_acknowledged` | Minority views documented | Dissent summary present |

## Using the Verifier

The `Tribunal` runs verification automatically. You can also use it standalone:

```python
from verdict.verification import DecisionVerifier

verifier = DecisionVerifier()
report = verifier.verify(
    recommendation="option_a",
    confidence=0.82,
    option_scores={
        "option_a": {"agent1": 0.9, "agent2": 0.8},
        "option_b": {"agent1": 0.5, "agent2": 0.6},
    },
    vote_distribution={"option_a": 3, "option_b": 1},
    dissent_summary="Agent 4 raised concerns about scalability",
)

print(f"Health: {report.health_score:.0%}")
for check in report.checks:
    print(f"  {check.name}: {check.status} ({check.score:.2f})")
```

## Pareto Analysis

The Pareto module can be used independently to find the efficient frontier:

```python
from verdict.verification import compute_pareto_frontier

frontier = compute_pareto_frontier({
    "A": {"cost": 0.8, "quality": 0.3},
    "B": {"cost": 0.5, "quality": 0.7},
    "C": {"cost": 0.3, "quality": 0.4},  # dominated by B
})
print([s.option for s in frontier.frontier])  # ["A", "B"]
```
