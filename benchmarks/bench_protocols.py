"""Protocol convergence speed benchmark.

Measures how quickly each protocol converges and the quality of
its output across multiple mock runs.

Run with: python benchmarks/bench_protocols.py
"""

from __future__ import annotations

import asyncio
import time
from typing import Any
from unittest.mock import MagicMock

from verdict.agents.bayesian import BayesianReasoner
from verdict.agents.advocate import DevilsAdvocate
from verdict.agents.game_theorist import GameTheorist
from verdict.core.decision import Decision, Option
from verdict.core.objective import Objective
from verdict.llm.client import LLMClient, LLMResponse, TokenTracker
from verdict.protocols.bayesian_agg import BayesianAggregation
from verdict.protocols.debate import StructuredDebate
from verdict.protocols.delphi import DelphiProtocol
from verdict.protocols.majority import MajorityJudgment


def _build_mock_client() -> LLMClient:
    """Build a deterministic mock LLM client for benchmarking."""
    client = LLMClient.__new__(LLMClient)
    client._cfg = MagicMock()
    client._cfg.default_model = "mock"
    client._cfg.fallback_model = "mock"
    client._cfg.temperature = 0.1
    client._cfg.max_tokens = 1024
    client._cfg.timeout_seconds = 10
    client._cfg.max_retries = 0
    client._cfg.retry_base_delay = 0.1
    client._cfg.token_budget_per_session = 500000
    client._cfg.api_base = None
    client.tracker = TokenTracker(500000)

    async def mock_json(prompt: str, **kw: Any) -> dict[str, Any]:
        if "score" in prompt.lower() or "evaluate" in prompt.lower():
            return [
                {"option_name": "A", "score": 0.7, "risk_level": 0.3, "pros": [], "cons": [], "reasoning": ""},
                {"option_name": "B", "score": 0.5, "risk_level": 0.5, "pros": [], "cons": [], "reasoning": ""},
                {"option_name": "C", "score": 0.6, "risk_level": 0.4, "pros": [], "cons": [], "reasoning": ""},
            ]
        if "worst" in prompt.lower():
            return {"A": "failure", "B": "failure", "C": "failure"}
        if "assumptions" in prompt.lower():
            return {"assumptions": ["assumption 1"]}
        return {"recommendation": "A", "confidence": 0.7, "score": 0.7}

    async def mock_text(prompt: str, **kw: Any) -> str:
        return "Mock response"

    client.complete_json = mock_json
    client.complete_text = mock_text

    async def mock_complete(messages: Any, **kw: Any) -> LLMResponse:
        return LLMResponse(content='{"recommendation":"A","confidence":0.7}', prompt_tokens=50, completion_tokens=30)

    client.complete = mock_complete
    return client


def _build_decision() -> Decision:
    return Decision(
        name="Benchmark Decision",
        options=[
            Option(name="A", params={"quality": 0.8}),
            Option(name="B", params={"quality": 0.5}),
            Option(name="C", params={"quality": 0.6}),
        ],
        objectives=[Objective(name="quality", direction="maximize")],
    )


async def _bench_protocol(name: str, proto: Any, n_agents: int = 3) -> dict[str, Any]:
    mock = _build_mock_client()
    agents = []
    for i in range(n_agents):
        if i % 3 == 0:
            a = BayesianReasoner(model="mock", agent_id=f"bench_{name}_{i}")
        elif i % 3 == 1:
            a = DevilsAdvocate(model="mock", agent_id=f"bench_{name}_{i}")
        else:
            a = GameTheorist(model="mock", agent_id=f"bench_{name}_{i}")
        a.llm = mock
        agents.append(a)

    decision = _build_decision()
    t0 = time.perf_counter()
    result = await proto.execute(decision, agents)
    elapsed = (time.perf_counter() - t0) * 1000

    return {
        "protocol": name,
        "recommendation": result.recommendation,
        "confidence": result.confidence,
        "rounds": result.rounds_used,
        "latency_ms": round(elapsed, 1),
        "convergence": result.convergence_history,
    }


async def main() -> None:
    protocols = [
        ("StructuredDebate(3)", StructuredDebate(max_rounds=3)),
        ("Delphi(3)", DelphiProtocol(max_rounds=3)),
        ("BayesianAgg", BayesianAggregation()),
        ("MajorityJudgment", MajorityJudgment()),
    ]

    print("=== Protocol Convergence Benchmark ===")
    print(f"{'Protocol':<25} {'Result':<8} {'Conf':<8} {'Rounds':<8} {'Time (ms)':<12}")
    print("-" * 65)

    for name, proto in protocols:
        result = await _bench_protocol(name, proto)
        print(
            f"{result['protocol']:<25} "
            f"{result['recommendation']:<8} "
            f"{result['confidence']:<8.3f} "
            f"{result['rounds']:<8} "
            f"{result['latency_ms']:<12.1f}"
        )


if __name__ == "__main__":
    asyncio.run(main())
