# Decision Problems

A **Decision** is the central data structure in Verdict. It captures the full specification of what needs to be decided, including options, objectives, stakeholders, uncertainties, and constraints.

## Anatomy of a Decision

```python
from verdict import Decision, Option, Objective, Stakeholder, Uncertainty, Constraint

decision = Decision(
    name="Infrastructure Choice",
    description="Select the cloud platform for our data pipeline",
    options=[
        Option(name="aws", params={"cost": 0.7, "ecosystem": 0.9}),
        Option(name="gcp", params={"cost": 0.6, "ecosystem": 0.7}),
    ],
    objectives=[
        Objective(name="cost", direction="minimize"),
        Objective(name="reliability", direction="maximize"),
    ],
    stakeholders=[
        Stakeholder(name="engineering", objectives=["reliability"]),
        Stakeholder(name="finance", objectives=["cost"]),
    ],
)
```

## Options

Each option represents a candidate action with a name and arbitrary parameters.

## Objectives

Objectives define what "good" means. Each has a direction (maximize or minimize) and a weight for aggregation.

## Stakeholders

Stakeholders are parties with interests in the outcome. Each can have different objective preferences and risk tolerances.

## Uncertainties

Uncertainties model the unknown. Verdict supports discrete, Gaussian, Beta, and uniform distributions.

## Constraints

Hard constraints eliminate infeasible options. Soft constraints add penalties.

```python
constraints=[
    Constraint.parse("equity >= 0.1"),        # Hard constraint
    Constraint(field="cost", op="<=", value=1000, hard=False, penalty=5.0),  # Soft
]
```

## Loading from Files

```python
decision = Decision.from_json("decision.json")
decision = Decision.from_yaml("decision.yaml")
```
