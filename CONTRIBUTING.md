# Contributing to Verdict

Thank you for your interest in contributing to Verdict.

## Development Setup

```bash
git clone https://github.com/bingdongni/verdict.git
cd verdict
pip install -e ".[all]"
pre-commit install
```

## Running Tests

```bash
make test          # Full test suite
make test-fast     # Skip integration tests
make lint          # Linting
make type          # Type checking
make check         # All of the above
```

## Code Standards

- Python 3.11+ with full type annotations on all public APIs
- Google-style docstrings with Args, Returns, and Raises
- Format with `ruff format`, lint with `ruff check`
- Type-check with `mypy --strict`
- Test coverage must remain above 85%

## Pull Request Process

1. Fork the repository and create a feature branch from `main`.
2. Write tests for new functionality.
3. Ensure `make check` passes.
4. Open a PR with a clear description of the change.
5. Link any relevant issues.

## Adding a Custom Agent

Inherit from `ReasoningAgent` and register via the decorator:

```python
from verdict.agents.base import ReasoningAgent, agent_registry

@agent_registry.register("my_agent")
class MyAgent(ReasoningAgent):
    agent_type = "my_agent"

    async def reason(self, decision, context):
        ...

    async def evaluate_option(self, option, decision, context):
        ...
```

## Adding a Custom Protocol

Inherit from `DeliberationProtocol` and register similarly:

```python
from verdict.protocols.base import DeliberationProtocol, protocol_registry

@protocol_registry.register("my_protocol")
class MyProtocol(DeliberationProtocol):
    protocol_type = "my_protocol"

    async def execute(self, decision, agents):
        ...
```

## License

By contributing, you agree that your contributions will be licensed under the Apache 2.0 License.
