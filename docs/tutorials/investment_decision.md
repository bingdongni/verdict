# Tutorial: Investment Decision

This tutorial walks through a multi-stakeholder portfolio rebalancing decision with conflicting objectives, uncertainty modelling, and Nash bargaining.

## The Scenario

A fund must decide between aggressive, balanced, and defensive asset allocations. The growth team wants maximum returns, while the risk manager insists on limiting drawdown.

## Full Code

See [`examples/02_investment_decision.py`](https://github.com/bingdongni/verdict/blob/main/examples/02_investment_decision.py) for the complete runnable example.

## Key Concepts Demonstrated

1. **Stakeholder preferences** with different weights on conflicting objectives
2. **Uncertainty modelling** with discrete distributions (Fed rate, recession probability)
3. **Hard constraints** filtering infeasible allocations
4. **Nash Bargaining protocol** for multi-party fairness
5. **Three specialist agents**: Bayesian, Game Theorist, and Risk Assessor
6. **Full verification** including Pareto optimality check
