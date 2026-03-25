# Quick Start

A complete decision in under 30 lines of Python.

## 1. Define the Decision

```python
from verdict import Decision, Objective, Option

decision = Decision(
    name="Cloud Provider Selection",
    description="Choose the best cloud provider for our ML platform",
    options=[
        Option(name="aws", params={"cost": 0.7, "ml": 0.8}),
        Option(name="gcp", params={"cost": 0.6, "ml": 0.95}),
        Option(name="azure", params={"cost": 0.65, "ml": 0.75}),
    ],
    objectives=[
        Objective(name="cost", direction="minimize"),
        Objective(name="ml_capability", direction="maximize"),
    ],
)
```

## 2. Assemble the Tribunal

```python
from verdict import Tribunal
from verdict.agents import BayesianReasoner, DevilsAdvocate
from verdict.protocols import StructuredDebate

tribunal = Tribunal(
    agents=[
        BayesianReasoner(model="openai/gpt-4o"),
        DevilsAdvocate(model="openai/gpt-4o"),
    ],
    protocol=StructuredDebate(max_rounds=3),
)
```

## 3. Deliberate

```python
import asyncio

result = asyncio.run(tribunal.deliberate(decision))

print(result.recommendation)                # "gcp"
print(f"{result.confidence:.0%}")            # "78%"
print(f"{result.verification.health_score:.0%}")  # "85%"
print(result.memo.to_markdown())             # Full executive summary
```

## What Happens Under the Hood

1. Each agent independently analyses the decision using its specialised strategy.
2. The protocol orchestrates structured interaction (debate, voting, revision).
3. The verifier checks Pareto optimality, logical consistency, and robustness.
4. The distiller compresses the deliberation into an executive memo.
5. The audit trail records every step for compliance review.
