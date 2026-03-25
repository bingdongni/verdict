"""Shared fixtures for the verdict test suite."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from verdict.agents.base import AgentConclusion, OptionEvaluation, ReasoningStep
from verdict.core.decision import Decision, Option
from verdict.core.objective import Objective
from verdict.core.stakeholder import Stakeholder
from verdict.core.uncertainty import DiscreteDistribution, Uncertainty
from verdict.llm.client import LLMClient, LLMResponse


@pytest.fixture()
def sample_decision() -> Decision:
    """A minimal but complete decision for use across tests."""
    return Decision(
        name="Test Investment Decision",
        description="Choose between aggressive and conservative portfolios",
        options=[
            Option(name="aggressive", params={"equity": 0.8, "bonds": 0.1, "cash": 0.1}),
            Option(name="balanced", params={"equity": 0.5, "bonds": 0.3, "cash": 0.2}),
            Option(name="conservative", params={"equity": 0.2, "bonds": 0.5, "cash": 0.3}),
        ],
        objectives=[
            Objective(name="return", direction="maximize"),
            Objective(name="risk", direction="minimize"),
        ],
        stakeholders=[
            Stakeholder(name="growth_team", objectives=["return"]),
            Stakeholder(name="risk_manager", objectives=["risk"]),
        ],
        uncertainties=[
            Uncertainty(
                name="market_direction",
                distribution=DiscreteDistribution(
                    outcomes={"bull": 0.4, "flat": 0.35, "bear": 0.25}
                ),
                affects=["return", "risk"],
            ),
        ],
    )


@pytest.fixture()
def mock_llm_client() -> LLMClient:
    """An LLM client that returns deterministic mock responses."""
    client = LLMClient.__new__(LLMClient)
    client._cfg = MagicMock()
    client._cfg.default_model = "mock/test-model"
    client._cfg.fallback_model = "mock/fallback"
    client._cfg.temperature = 0.1
    client._cfg.max_tokens = 1024
    client._cfg.timeout_seconds = 10
    client._cfg.max_retries = 0
    client._cfg.retry_base_delay = 0.1
    client._cfg.token_budget_per_session = 100000
    client._cfg.api_base = None

    from verdict.llm.client import TokenTracker
    client.tracker = TokenTracker(100000)

    async def mock_complete(messages: Any, **kwargs: Any) -> LLMResponse:
        return LLMResponse(
            content='{"recommendation": "balanced", "confidence": 0.7}',
            model="mock/test-model",
            prompt_tokens=100,
            completion_tokens=50,
        )

    async def mock_complete_text(prompt: str, **kwargs: Any) -> str:
        return "This is a mock response for testing purposes."

    async def mock_complete_json(prompt: str, **kwargs: Any) -> dict[str, Any]:
        if "risk" in prompt.lower():
            return {
                "aggressive": {"expected_return": 0.7, "volatility": 0.6, "tail_risk": 0.3},
                "balanced": {"expected_return": 0.5, "volatility": 0.3, "tail_risk": 0.1},
                "conservative": {"expected_return": 0.3, "volatility": 0.1, "tail_risk": 0.05},
            }
        if "evaluate" in prompt.lower() or "score" in prompt.lower():
            return [
                {"option_name": "aggressive", "score": 0.6, "pros": ["high return"], "cons": ["high risk"], "risk_level": 0.7, "reasoning": "High reward high risk"},
                {"option_name": "balanced", "score": 0.8, "pros": ["balanced"], "cons": ["moderate"], "risk_level": 0.4, "reasoning": "Good balance"},
                {"option_name": "conservative", "score": 0.5, "pros": ["safe"], "cons": ["low return"], "risk_level": 0.2, "reasoning": "Safe but low"},
            ]
        if "evidence" in prompt.lower():
            return [
                {"statement": "Market indicators suggest moderate growth", "relevance": 0.8},
                {"statement": "Interest rates expected to hold steady", "relevance": 0.7},
            ]
        if "worst" in prompt.lower():
            return {
                "aggressive": "Major market crash causing 40% loss",
                "balanced": "Moderate downturn causing 15% loss",
                "conservative": "Inflation eroding real returns",
            }
        if "assumptions" in prompt.lower():
            return {"assumptions": ["Markets are efficient", "No black swan events"]}
        if "causal" in prompt.lower() or "graph" in prompt.lower():
            return {"additional_nodes": ["market_sentiment"], "additional_edges": []}
        if "confound" in prompt.lower():
            return {"confounders": ["investor_sentiment"]}
        if "effect" in prompt.lower():
            return {
                "aggressive": {"return": 0.6, "risk": -0.4},
                "balanced": {"return": 0.3, "risk": -0.1},
                "conservative": {"return": 0.1, "risk": 0.3},
            }
        if "criteria" in prompt.lower():
            return {"criteria": ["diversification", "liquidity", "tax efficiency"]}
        if "bias" in prompt.lower():
            return {"biases": ["recency bias in market outlook"]}
        if "fallac" in prompt.lower():
            return [{"statement": "Appeal to authority in risk assessment", "severity": 0.4}]
        if "scenario" in prompt.lower() or "stress" in prompt.lower():
            return {
                "aggressive": ["Black Monday replay", "Sector concentration blowup"],
                "balanced": ["Correlation spike", "Liquidity crunch"],
                "conservative": ["Hyperinflation", "Bond market crash"],
            }
        if "stakeholder" in prompt.lower() or "matrix" in prompt.lower():
            return {"stakeholders": ["A", "B"], "matrix": [[7, 5, 3], [3, 6, 8]]}
        if "spurious" in prompt.lower():
            return {"spurious": []}
        if "objection" in prompt.lower() or "attack" in prompt.lower():
            return {
                "objections": [{"statement": "Overexposed to equity risk", "severity": 0.6}],
                "evidence": [{"statement": "Historical drawdowns exceed 30%", "relevance": 0.8}],
            }
        return {"recommendation": "balanced", "confidence": 0.7, "score": 0.7}

    client.complete = mock_complete
    client.complete_text = mock_complete_text
    client.complete_json = mock_complete_json
    return client


@pytest.fixture()
def mock_conclusion() -> AgentConclusion:
    return AgentConclusion(
        agent_id="test_agent",
        recommendation="balanced",
        confidence=0.75,
        reasoning_chain=[
            ReasoningStep(step_number=1, description="Analysed options", conclusion="Balanced is optimal"),
        ],
        option_evaluations=[
            OptionEvaluation(option_name="aggressive", score=0.6),
            OptionEvaluation(option_name="balanced", score=0.8),
            OptionEvaluation(option_name="conservative", score=0.5),
        ],
    )
