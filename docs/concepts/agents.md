# Reasoning Agents

Verdict's agents form a **heterogeneous reasoning pool** — each agent applies a distinct analytical strategy to the same decision problem. This cognitive diversity is what makes multi-agent deliberation superior to single-model reasoning.

## Available Agents

| Agent | Strategy | Best For |
|-------|----------|----------|
| `BayesianReasoner` | Prior/posterior updating, expected utility | Decisions under uncertainty |
| `GameTheorist` | Nash equilibria, Shapley values, dominance | Multi-stakeholder conflicts |
| `DevilsAdvocate` | Systematic contrarian analysis | Preventing groupthink |
| `AdversarialVerifier` | Red-team attacks, bias detection | Safety-critical decisions |
| `RiskAssessor` | VaR/CVaR, Monte Carlo simulation | Financial and risk decisions |
| `CausalAnalyst` | do-calculus, confounder identification | Policy impact assessment |
| `DomainExpert` | RAG-enhanced domain knowledge | Specialised domains |

## Using Agents

```python
from verdict.agents import BayesianReasoner, DevilsAdvocate

agents = [
    BayesianReasoner(model="openai/gpt-4o"),
    DevilsAdvocate(model="openai/gpt-4o"),
]
```

## Creating Custom Agents

```python
from verdict.agents.base import ReasoningAgent, agent_registry

@agent_registry.register("my_agent")
class MyAgent(ReasoningAgent):
    agent_type = "my_agent"

    async def reason(self, decision, context):
        # Your reasoning logic here
        ...

    async def evaluate_option(self, option, decision, context):
        ...
```

See `examples/06_custom_agent.py` for a complete walkthrough.
