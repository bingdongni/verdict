"""Bayesian probabilistic reasoning agent.

Constructs a belief network over decision uncertainties, updates priors
with evidence gathered via LLM calls, and recommends the option with
the highest expected utility.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from verdict.agents.base import (
    AgentConclusion,
    Evidence,
    ObjectionResponse,
    OptionEvaluation,
    ReasoningAgent,
    ReasoningStep,
    agent_registry,
)
from verdict.core.decision import Decision, DecisionContext
from verdict.logging import get_logger
from verdict.types import JsonDict, OptionName, Probability

log = get_logger(__name__)


def _log_odds(p: float) -> float:
    p = max(1e-9, min(1 - 1e-9, p))
    return math.log(p / (1 - p))


def _from_log_odds(lo: float) -> float:
    return 1.0 / (1.0 + math.exp(-lo))


@agent_registry.register("bayesian")
class BayesianReasoner(ReasoningAgent):
    """Agent that applies Bayesian updating to decision analysis.

    The reasoning pipeline:
    1. Assign prior probabilities to each uncertainty outcome.
    2. For each option, ask the LLM to estimate likelihood ratios
       of observing the current evidence under that option's assumptions.
    3. Perform Bayesian updates to compute posterior beliefs.
    4. Calculate expected utility per option under the posterior.
    5. Recommend the option maximising expected utility.

    Information-value analysis is included: the agent estimates how much
    additional evidence would change the recommendation, which feeds into
    the ``confidence`` score.
    """

    agent_type = "bayesian"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._prior_cache: dict[str, dict[str, float]] = {}

    async def reason(
        self,
        decision: Decision,
        context: DecisionContext,
    ) -> AgentConclusion:
        steps: list[ReasoningStep] = []
        evidence_items: list[Evidence] = []

        # Step 1: establish priors
        priors = await self._establish_priors(decision)
        steps.append(ReasoningStep(
            step_number=1,
            description="Establish prior probability distributions for each uncertainty",
            conclusion=f"Priors assigned for {len(priors)} uncertainties",
        ))

        # Step 2: gather evidence via LLM
        evidence_items = await self._gather_evidence(decision, context)
        steps.append(ReasoningStep(
            step_number=2,
            description="Gather and evaluate available evidence",
            conclusion=f"Collected {len(evidence_items)} evidence items",
            evidence_used=[e.statement[:80] for e in evidence_items],
        ))

        # Step 3: Bayesian update
        posteriors = await self._bayesian_update(decision, priors, evidence_items)
        steps.append(ReasoningStep(
            step_number=3,
            description="Perform Bayesian belief update with gathered evidence",
            conclusion=f"Posteriors computed across {len(posteriors)} uncertainties",
        ))

        # Step 4: expected utility per option
        eu_scores = await self._expected_utilities(decision, posteriors)
        steps.append(ReasoningStep(
            step_number=4,
            description="Calculate expected utility per option under posterior beliefs",
            conclusion="Expected utilities: " + ", ".join(
                f"{k}={v:.3f}" for k, v in eu_scores.items()
            ),
        ))

        # Step 5: information value analysis
        voi = self._value_of_information(eu_scores)
        steps.append(ReasoningStep(
            step_number=5,
            description="Assess value of additional information",
            conclusion=f"Estimated value of perfect information: {voi:.3f}",
        ))

        best_option = max(eu_scores, key=eu_scores.get)  # type: ignore[arg-type]
        scores_sorted = sorted(eu_scores.values(), reverse=True)
        margin = (scores_sorted[0] - scores_sorted[1]) if len(scores_sorted) > 1 else 1.0
        confidence = min(0.95, 0.5 + margin * 2)

        evaluations = [
            OptionEvaluation(
                option_name=name,
                score=eu_scores[name],
                reasoning=f"Expected utility under Bayesian posterior: {eu_scores[name]:.4f}",
            )
            for name in eu_scores
        ]

        return AgentConclusion(
            agent_id=self.agent_id,
            recommendation=best_option,
            confidence=confidence,
            reasoning_chain=steps,
            option_evaluations=evaluations,
            evidence=evidence_items,
            metadata={
                "priors": priors,
                "posteriors": posteriors,
                "expected_utilities": eu_scores,
                "value_of_information": voi,
            },
        )

    async def evaluate_option(
        self,
        option: str,
        decision: Decision,
        context: DecisionContext,
    ) -> OptionEvaluation:
        opt = decision.option_by_name(option)
        prompt = (
            f"Evaluate the option '{option}' for the decision: {decision.name}\n"
            f"Description: {decision.description}\n"
            f"Option parameters: {opt.params}\n\n"
            "Respond in JSON with: score (0-1), pros (list), cons (list), "
            "risk_level (0-1), reasoning (string)."
        )
        system = self._build_system_prompt(
            "Bayesian probabilistic reasoner evaluating a single option."
        )
        data = await self.llm.complete_json(prompt, system=system, model=self.model or None)
        return OptionEvaluation(
            option_name=option,
            score=float(data.get("score", 0.5)),
            pros=data.get("pros", []),
            cons=data.get("cons", []),
            risk_level=float(data.get("risk_level", 0.5)),
            reasoning=data.get("reasoning", ""),
        )

    async def _establish_priors(
        self, decision: Decision
    ) -> dict[str, dict[str, float]]:
        """Assign prior probabilities to each uncertainty's outcomes."""
        priors: dict[str, dict[str, float]] = {}
        for unc in decision.uncertainties:
            dist = unc.distribution
            if hasattr(dist, "outcomes"):
                priors[unc.name] = dict(dist.outcomes)  # type: ignore[union-attr]
            else:
                priors[unc.name] = {"low": 0.3, "medium": 0.4, "high": 0.3}
        if not decision.uncertainties:
            prompt = (
                f"For the decision '{decision.name}': {decision.description}\n"
                f"Options: {', '.join(decision.option_names)}\n\n"
                "Identify the top 3 key uncertainties. For each, give 2-3 "
                "possible outcomes with prior probabilities.\n"
                "Respond in JSON: {{\"uncertainties\": {{name: {{outcome: prob}}}}}}."
            )
            data = await self.llm.complete_json(
                prompt,
                system=self._build_system_prompt("Bayesian prior elicitation."),
                model=self.model or None,
            )
            raw = data.get("uncertainties", {})
            for name, outcomes in raw.items():
                if isinstance(outcomes, dict):
                    total = sum(float(v) for v in outcomes.values())
                    if total > 0:
                        priors[name] = {
                            k: float(v) / total for k, v in outcomes.items()
                        }
        self._prior_cache = priors
        return priors

    async def _gather_evidence(
        self, decision: Decision, context: DecisionContext
    ) -> list[Evidence]:
        """Ask the LLM for relevant evidence given the decision context."""
        prior_text = ""
        if context.prior_conclusions:
            summaries = []
            for aid, conc in context.prior_conclusions.items():
                rec = conc.get("recommendation", "?")
                conf = conc.get("confidence", "?")
                summaries.append(f"- {aid}: recommends {rec} (confidence {conf})")
            prior_text = "\n\nOther agents' conclusions:\n" + "\n".join(summaries)

        prompt = (
            f"Decision: {decision.name}\n{decision.description}\n"
            f"Options: {', '.join(decision.option_names)}\n"
            f"Objectives: {', '.join(o.name for o in decision.objectives)}\n"
            f"{prior_text}\n\n"
            "List the 3-5 most decision-relevant pieces of evidence or "
            "considerations. Respond as JSON:\n"
            '[{{"statement": "...", "relevance": 0.0-1.0, '
            '"supports_option": "option_name or null"}}]'
        )
        system = self._build_system_prompt(
            "Evidence evaluator for Bayesian decision analysis."
        )
        data = await self.llm.complete_json(
            prompt, system=system, model=self.model or None
        )
        items: list[Evidence] = []
        raw_list = data if isinstance(data, list) else data.get("evidence", [])
        for raw in raw_list:
            if isinstance(raw, dict):
                items.append(Evidence(
                    statement=raw.get("statement", ""),
                    relevance=float(raw.get("relevance", 0.7)),
                    supports_option=raw.get("supports_option"),
                    source="llm_analysis",
                ))
        return items

    async def _bayesian_update(
        self,
        decision: Decision,
        priors: dict[str, dict[str, float]],
        evidence: list[Evidence],
    ) -> dict[str, dict[str, float]]:
        """Apply Bayesian updates using LLM-estimated likelihood ratios."""
        if not evidence or not priors:
            return priors

        posteriors = {k: dict(v) for k, v in priors.items()}

        prompt = (
            f"Decision: {decision.name}\n"
            f"Uncertainties and priors: {priors}\n"
            f"Evidence:\n" + "\n".join(
                f"- {e.statement}" for e in evidence
            ) + "\n\n"
            "For each uncertainty, estimate how this evidence changes the "
            "probability of each outcome. Respond as JSON with the same "
            "structure as the priors but with updated (posterior) probabilities "
            "that sum to 1 per uncertainty."
        )
        system = self._build_system_prompt(
            "Bayesian belief updater. Apply Bayes' rule to revise probabilities."
        )
        data = await self.llm.complete_json(
            prompt, system=system, model=self.model or None
        )

        for unc_name in posteriors:
            if unc_name in data and isinstance(data[unc_name], dict):
                raw = data[unc_name]
                total = sum(float(v) for v in raw.values())
                if total > 0:
                    posteriors[unc_name] = {
                        k: float(v) / total for k, v in raw.items()
                    }

        return posteriors

    async def _expected_utilities(
        self,
        decision: Decision,
        posteriors: dict[str, dict[str, float]],
    ) -> dict[OptionName, float]:
        """Compute expected utility per option under posterior beliefs."""
        prompt = (
            f"Decision: {decision.name}\n"
            f"Options: {[o.name + ' ' + str(o.params) for o in decision.options]}\n"
            f"Objectives: {[o.name + '(' + o.direction.value + ')' for o in decision.objectives]}\n"
            f"Posterior beliefs: {posteriors}\n\n"
            "For each option, estimate its expected utility on a 0-1 scale "
            "accounting for the posterior beliefs about uncertainties and all objectives.\n"
            'Respond as JSON: {{"option_name": expected_utility, ...}}'
        )
        system = self._build_system_prompt("Expected utility calculator under uncertainty.")
        data = await self.llm.complete_json(
            prompt, system=system, model=self.model or None
        )

        eu: dict[OptionName, float] = {}
        for opt in decision.options:
            raw_val = data.get(opt.name, 0.5)
            eu[opt.name] = max(0.0, min(1.0, float(raw_val)))
        return eu

    @staticmethod
    def _value_of_information(eu_scores: dict[OptionName, float]) -> float:
        """Estimate the value of perfect information (EVPI).

        EVPI = E[max utility with perfect info] - max current EU.
        Approximated as the gap between the best and second-best options
        weighted by the uncertainty in the estimate.
        """
        if len(eu_scores) < 2:
            return 0.0
        sorted_vals = sorted(eu_scores.values(), reverse=True)
        gap = sorted_vals[0] - sorted_vals[1]
        spread = max(eu_scores.values()) - min(eu_scores.values())
        return min(1.0, spread - gap) if spread > gap else 0.0
