# Deliberation Protocols

Protocols define **how agents interact** to produce a collective decision. Each protocol implements a mathematically grounded interaction structure with convergence properties.

## Available Protocols

### StructuredDebate

A multi-round debate with proponent, opponent, and judge roles. Each round involves argument, counter-argument, and scoring. Terminates on convergence or round budget.

```python
from verdict.protocols import StructuredDebate
protocol = StructuredDebate(max_rounds=3, require_evidence=True)
```

### DelphiProtocol

Anonymous multi-round voting with feedback. After each round, agents see the statistical summary and anonymised rationales, then revise their positions. Converges as agents update beliefs.

```python
from verdict.protocols import DelphiProtocol
protocol = DelphiProtocol(max_rounds=5, convergence_threshold=0.05)
```

### BayesianAggregation

Fuses agent beliefs using the logarithmic opinion pool. Each agent's per-option scores are normalised into probability distributions and combined with calibration weights.

```python
from verdict.protocols import BayesianAggregation
protocol = BayesianAggregation(pool_method="log_linear", prior_weight=0.1)
```

### NashBargaining

Computes the Nash Bargaining Solution to balance multiple stakeholders' interests. The option maximising the product of surplus utilities (above the disagreement point) wins.

```python
from verdict.protocols import NashBargaining
protocol = NashBargaining()
```

### VCGMechanism

The Vickrey-Clarke-Groves mechanism ensures **incentive-compatible** aggregation. Agents report valuations; the mechanism selects the social-welfare-maximising option and computes payments that make truthful reporting dominant.

```python
from verdict.protocols import VCGMechanism
protocol = VCGMechanism()
```

### MajorityJudgment

Each agent grades every option on a continuous scale. The option with the highest **median** grade wins. More robust to strategic manipulation than simple majority voting.

```python
from verdict.protocols import MajorityJudgment
protocol = MajorityJudgment()
```

## Composing Protocols

Use `ProtocolChain` to run multiple protocols in sequence:

```python
from verdict.protocols import ProtocolChain, StructuredDebate, BayesianAggregation

chain = ProtocolChain(steps=[
    StructuredDebate(max_rounds=2),
    BayesianAggregation(),
])
```

The final protocol's result becomes the chain output. Intermediate results are preserved in metadata for audit.
