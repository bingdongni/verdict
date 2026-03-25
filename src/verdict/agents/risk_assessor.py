"""Risk assessment agent with VaR/CVaR quantification and stress testing."""

from __future__ import annotations

from typing import Any

import numpy as np

from verdict.agents.base import (
    AgentConclusion,
    Evidence,
    Objection,
    OptionEvaluation,
    ReasoningAgent,
    ReasoningStep,
    agent_registry,
)
from verdict.core.decision import Decision, DecisionContext
from verdict.logging import get_logger
from verdict.types import OptionName

log = get_logger(__name__)


def compute_var(losses: np.ndarray, alpha: float = 0.95) -> float:
    """Value at Risk at the given confidence level."""
    if losses.size == 0:
        return 0.0
    return float(np.percentile(losses, alpha * 100))


def compute_cvar(losses: np.ndarray, alpha: float = 0.95) -> float:
    """Conditional Value at Risk (Expected Shortfall)."""
    var = compute_var(losses, alpha)
    tail = losses[losses >= var]
    return float(tail.mean()) if tail.size > 0 else var


@agent_registry.register("risk_assessor")
class RiskAssessor(ReasoningAgent):
    """Agent specialising in quantitative risk analysis.

    Pipeline:
    1. Elicit loss distributions per option via LLM + Monte Carlo.
    2. Compute VaR and CVaR for each option.
    3. Run stress tests under extreme scenarios.
    4. Score options by risk-adjusted return.
    5. Recommend the option with the best risk/reward profile.
    """

    agent_type = "risk_assessor"

    def __init__(self, *, n_simulations: int = 5000, var_alpha: float = 0.95, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.n_simulations = n_simulations
        self.var_alpha = var_alpha

    async def reason(
        self,
        decision: Decision,
        context: DecisionContext,
    ) -> AgentConclusion:
        steps: list[ReasoningStep] = []
        evidence_items: list[Evidence] = []
        objections: list[Objection] = []

        # Step 1: elicit risk parameters
        risk_params = await self._elicit_risk_parameters(decision)
        steps.append(ReasoningStep(
            step_number=1,
            description="Elicit risk parameters (expected return, volatility, tail risk) per option",
            conclusion=f"Parameters estimated for {len(risk_params)} options",
        ))

        # Step 2: Monte Carlo simulation
        sim_results: dict[OptionName, dict[str, float]] = {}
        rng = np.random.default_rng(42)
        for opt_name, params in risk_params.items():
            mu = params.get("expected_return", 0.0)
            sigma = params.get("volatility", 0.2)
            skew = params.get("tail_risk", 0.0)
            samples = rng.normal(mu, sigma, self.n_simulations)
            if skew > 0:
                tail_mask = rng.random(self.n_simulations) < skew
                samples[tail_mask] -= sigma * 2
            losses = -samples
            sim_results[opt_name] = {
                "mean_return": float(samples.mean()),
                "std": float(samples.std()),
                "var": compute_var(losses, self.var_alpha),
                "cvar": compute_cvar(losses, self.var_alpha),
                "max_loss": float(losses.max()),
                "sharpe": float(samples.mean() / samples.std()) if samples.std() > 0 else 0.0,
            }
        steps.append(ReasoningStep(
            step_number=2,
            description=f"Monte Carlo simulation ({self.n_simulations} paths per option)",
            conclusion="VaR/CVaR computed for all options",
        ))

        # Step 3: stress testing
        stress_results = await self._stress_test(decision, risk_params)
        steps.append(ReasoningStep(
            step_number=3,
            description="Stress testing under extreme scenarios",
            conclusion=f"Stress tested {len(stress_results)} scenarios",
        ))

        # Step 4: risk-adjusted scoring
        evaluations: list[OptionEvaluation] = []
        for opt in decision.options:
            metrics = sim_results.get(opt.name, {})
            sharpe = metrics.get("sharpe", 0.0)
            cvar = metrics.get("cvar", 0.5)
            score = max(0.0, min(1.0, 0.5 + sharpe * 0.2 - cvar * 0.1))
            risk_level = min(1.0, cvar / 2) if cvar > 0 else 0.1
            evaluations.append(OptionEvaluation(
                option_name=opt.name,
                score=score,
                risk_level=risk_level,
                pros=[f"Sharpe ratio: {sharpe:.3f}", f"Mean return: {metrics.get('mean_return', 0):.3f}"],
                cons=[f"CVaR({self.var_alpha}): {cvar:.3f}", f"Max loss: {metrics.get('max_loss', 0):.3f}"],
                reasoning=f"Risk-adjusted score incorporating VaR={metrics.get('var', 0):.3f}, CVaR={cvar:.3f}",
            ))

            if cvar > 0.5:
                objections.append(Objection(
                    target_option=opt.name,
                    statement=f"High tail risk: CVaR({self.var_alpha}) = {cvar:.3f}",
                    severity=min(1.0, cvar),
                ))

        steps.append(ReasoningStep(
            step_number=4,
            description="Compute risk-adjusted scores (Sharpe-weighted, CVaR-penalised)",
            conclusion="All options scored",
        ))

        best = max(evaluations, key=lambda e: e.score)
        margin = sorted([e.score for e in evaluations], reverse=True)
        conf = min(0.9, 0.5 + (margin[0] - margin[1]) * 3) if len(margin) > 1 else 0.6

        return AgentConclusion(
            agent_id=self.agent_id,
            recommendation=best.option_name,
            confidence=conf,
            reasoning_chain=steps,
            option_evaluations=evaluations,
            evidence=evidence_items,
            objections=objections,
            metadata={"simulations": sim_results, "stress_results": stress_results},
        )

    async def evaluate_option(
        self,
        option: str,
        decision: Decision,
        context: DecisionContext,
    ) -> OptionEvaluation:
        prompt = (
            f"Risk-assess '{option}' for: {decision.name}\n"
            f"Params: {decision.option_by_name(option).params}\n"
            "Quantify: volatility, downside risk, tail events.\n"
            "JSON: {{score, pros, cons, risk_level, reasoning}}"
        )
        data = await self.llm.complete_json(
            prompt,
            system=self._build_system_prompt("Quantitative risk analyst."),
            model=self.model or None,
        )
        return OptionEvaluation(
            option_name=option,
            score=float(data.get("score", 0.5)),
            pros=data.get("pros", []),
            cons=data.get("cons", []),
            risk_level=float(data.get("risk_level", 0.5)),
            reasoning=data.get("reasoning", ""),
        )

    async def _elicit_risk_parameters(self, decision: Decision) -> dict[OptionName, dict[str, float]]:
        prompt = (
            f"Decision: {decision.name}\n{decision.description}\n"
            f"Options: {[f'{o.name}: {o.params}' for o in decision.options]}\n\n"
            "For each option, estimate:\n"
            "- expected_return: normalised 0-1\n"
            "- volatility: 0-1 (0=certain, 1=highly volatile)\n"
            "- tail_risk: 0-1 (probability of extreme downside)\n"
            'JSON: {{"option_name": {{"expected_return": ..., "volatility": ..., "tail_risk": ...}}}}'
        )
        data = await self.llm.complete_json(
            prompt,
            system=self._build_system_prompt("Risk parameter estimator."),
            model=self.model or None,
        )
        result: dict[OptionName, dict[str, float]] = {}
        for opt in decision.options:
            raw = data.get(opt.name, {})
            result[opt.name] = {
                "expected_return": float(raw.get("expected_return", 0.5)) if isinstance(raw, dict) else 0.5,
                "volatility": float(raw.get("volatility", 0.3)) if isinstance(raw, dict) else 0.3,
                "tail_risk": float(raw.get("tail_risk", 0.1)) if isinstance(raw, dict) else 0.1,
            }
        return result

    async def _stress_test(
        self, decision: Decision, params: dict[OptionName, dict[str, float]]
    ) -> list[dict[str, Any]]:
        prompt = (
            f"Decision: {decision.name}\n"
            f"Options and risk profiles: {params}\n\n"
            "Define 3 extreme stress scenarios (e.g. market crash, regulatory change, "
            "technology failure) and estimate each option's loss severity 0-1.\n"
            'JSON: [{{"scenario": "...", "losses": {{"opt": severity}}}}, ...]'
        )
        data = await self.llm.complete_json(
            prompt,
            system=self._build_system_prompt("Stress test designer."),
            model=self.model or None,
        )
        return data if isinstance(data, list) else data.get("scenarios", [])
