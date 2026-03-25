# Tutorial: Policy Analysis with VCG Mechanism

This tutorial demonstrates incentive-compatible policy evaluation using the VCG mechanism and causal impact analysis.

## The Scenario

A city evaluates three transportation policies: bus expansion, light rail, and ride-share subsidies. Multiple stakeholder groups (commuters, taxpayers, environmental groups) have conflicting priorities.

## Full Code

See [`examples/04_policy_analysis.py`](https://github.com/bingdongni/verdict/blob/main/examples/04_policy_analysis.py).

## Key Concepts Demonstrated

1. **VCG Mechanism** ensuring truthful preference reporting is dominant strategy
2. **Clarke pivot payments** quantifying each stakeholder's externality
3. **CausalAnalyst** estimating do-calculus effects of each policy
4. **GameTheorist** analysing strategic interactions between stakeholder groups
5. **Incentive compatibility verification** in the output metadata
