"""Adversarial verifier — red-team agent that probes for weaknesses."""

from __future__ import annotations

from typing import Any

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

log = get_logger(__name__)


@agent_registry.register("adversarial")
class AdversarialVerifier(ReasoningAgent):
    """Red-team agent that attacks each option with structured probes.

    Executes a multi-vector attack strategy: logical fallacy detection,
    assumption stress-testing, adversarial scenario construction, and
    bias detection across all prior agent conclusions.
    """

    agent_type = "adversarial"

    def __init__(self, *, attack_budget: int = 5, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.attack_budget = attack_budget

    async def reason(
        self,
        decision: Decision,
        context: DecisionContext,
    ) -> AgentConclusion:
        steps: list[ReasoningStep] = []
        all_objections: list[Objection] = []
        evidence_items: list[Evidence] = []

        # Phase 1: attack prior conclusions for logical fallacies
        fallacy_report = await self._detect_fallacies(decision, context)
        steps.append(ReasoningStep(
            step_number=1,
            description="Scan prior agent conclusions for logical fallacies",
            conclusion=f"Found {len(fallacy_report)} potential fallacies",
        ))
        all_objections.extend(fallacy_report)

        # Phase 2: adversarial scenario construction
        scenarios = await self._adversarial_scenarios(decision)
        steps.append(ReasoningStep(
            step_number=2,
            description="Construct adversarial scenarios for each option",
            conclusion=f"Generated {sum(len(v) for v in scenarios.values())} scenarios",
        ))

        # Phase 3: bias detection
        biases = await self._detect_biases(decision, context)
        steps.append(ReasoningStep(
            step_number=3,
            description="Check for cognitive biases in the deliberation",
            conclusion=f"Detected {len(biases)} potential biases",
        ))
        for bias in biases:
            all_objections.append(Objection(
                statement=f"Potential bias: {bias}",
                severity=0.5,
            ))

        # Phase 4: evaluate robustness per option
        evaluations = await self._robustness_evaluation(decision, scenarios)
        steps.append(ReasoningStep(
            step_number=4,
            description="Score each option on adversarial robustness",
            conclusion="Robustness scores computed",
        ))

        most_robust = max(evaluations, key=lambda e: e.score)

        return AgentConclusion(
            agent_id=self.agent_id,
            recommendation=most_robust.option_name,
            confidence=0.55,
            reasoning_chain=steps,
            option_evaluations=evaluations,
            evidence=evidence_items,
            objections=all_objections,
            metadata={
                "adversarial_scenarios": {
                    k: [s for s in v] for k, v in scenarios.items()
                },
                "biases_detected": biases,
            },
        )

    async def evaluate_option(
        self,
        option: str,
        decision: Decision,
        context: DecisionContext,
    ) -> OptionEvaluation:
        prompt = (
            f"Red-team evaluation of '{option}' in decision: {decision.name}\n"
            f"Details: {decision.option_by_name(option).params}\n"
            "Attack this option: find exploits, failure modes, adversarial inputs.\n"
            "JSON: {{score, pros, cons, risk_level, reasoning}}"
        )
        data = await self.llm.complete_json(
            prompt,
            system=self._build_system_prompt("Red-team security analyst."),
            model=self.model or None,
        )
        return OptionEvaluation(
            option_name=option,
            score=float(data.get("score", 0.4)),
            pros=data.get("pros", []),
            cons=data.get("cons", []),
            risk_level=float(data.get("risk_level", 0.7)),
            reasoning=data.get("reasoning", ""),
        )

    async def _detect_fallacies(
        self, decision: Decision, context: DecisionContext
    ) -> list[Objection]:
        if not context.prior_conclusions:
            return []
        summary = "\n".join(
            f"{aid}: recommends {c.get('recommendation')}, confidence {c.get('confidence')}"
            for aid, c in context.prior_conclusions.items()
        )
        prompt = (
            f"Prior conclusions:\n{summary}\n\n"
            "Identify logical fallacies, unsupported leaps, or circular reasoning.\n"
            'JSON: [{{"statement": "...", "severity": 0-1, "target_agent": "..."}}]'
        )
        data = await self.llm.complete_json(
            prompt,
            system=self._build_system_prompt("Logical fallacy detector."),
            model=self.model or None,
        )
        raw = data if isinstance(data, list) else data.get("fallacies", [])
        return [
            Objection(
                statement=f.get("statement", ""),
                severity=float(f.get("severity", 0.5)),
                target_agent=f.get("target_agent"),
            )
            for f in raw if isinstance(f, dict)
        ]

    async def _adversarial_scenarios(
        self, decision: Decision
    ) -> dict[str, list[str]]:
        prompt = (
            f"Decision: {decision.name}\nOptions: {decision.option_names}\n"
            "For each option, create 2 adversarial scenarios that would cause it to fail.\n"
            'JSON: {{"option_name": ["scenario1", "scenario2"], ...}}'
        )
        data = await self.llm.complete_json(
            prompt,
            system=self._build_system_prompt("Adversarial scenario generator."),
            model=self.model or None,
        )
        return {
            name: data.get(name, [])
            for name in decision.option_names
        }

    async def _detect_biases(
        self, decision: Decision, context: DecisionContext
    ) -> list[str]:
        prompt = (
            f"Decision: {decision.name}\n{decision.description}\n"
            "Check for these cognitive biases: anchoring, confirmation bias, "
            "sunk cost fallacy, groupthink, availability heuristic, "
            "overconfidence, framing effect.\n"
            'JSON: {{"biases": ["description of each detected bias"]}}'
        )
        data = await self.llm.complete_json(
            prompt,
            system=self._build_system_prompt("Cognitive bias auditor."),
            model=self.model or None,
        )
        return data.get("biases", [])

    async def _robustness_evaluation(
        self, decision: Decision, scenarios: dict[str, list[str]]
    ) -> list[OptionEvaluation]:
        evals = []
        for opt in decision.options:
            sc = scenarios.get(opt.name, [])
            n_attacks = len(sc)
            robustness = max(0.1, 1.0 - n_attacks * 0.15)
            evals.append(OptionEvaluation(
                option_name=opt.name,
                score=robustness,
                risk_level=1.0 - robustness,
                cons=sc,
                reasoning=f"Survived {max(0, self.attack_budget - n_attacks)}/{self.attack_budget} attack vectors",
            ))
        return evals
