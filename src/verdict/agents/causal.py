"""Causal reasoning agent using do-calculus and intervention analysis."""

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
from verdict.types import OptionName

log = get_logger(__name__)


@agent_registry.register("causal")
class CausalAnalyst(ReasoningAgent):
    """Agent applying causal inference to decision analysis.

    Pipeline:
    1. Construct a causal DAG from the decision structure.
    2. Identify confounders and mediators.
    3. Estimate causal effects of each option on each objective
       using do-calculus reasoning (via LLM).
    4. Distinguish correlation from causation in evidence.
    5. Recommend the option with the strongest positive causal pathway.
    """

    agent_type = "causal"

    async def reason(
        self,
        decision: Decision,
        context: DecisionContext,
    ) -> AgentConclusion:
        steps: list[ReasoningStep] = []
        evidence_items: list[Evidence] = []
        objections: list[Objection] = []

        # Step 1: build causal graph
        causal_graph = await self._build_causal_graph(decision)
        steps.append(ReasoningStep(
            step_number=1,
            description="Construct causal DAG from decision structure",
            conclusion=f"Graph has {len(causal_graph.get('nodes', []))} nodes, "
                        f"{len(causal_graph.get('edges', []))} edges",
        ))

        # Step 2: identify confounders
        confounders = await self._identify_confounders(decision, causal_graph)
        steps.append(ReasoningStep(
            step_number=2,
            description="Identify confounding variables and backdoor paths",
            conclusion=f"Found {len(confounders)} potential confounders",
        ))
        for c in confounders:
            evidence_items.append(Evidence(
                statement=f"Confounder: {c}",
                source="causal_analysis",
                relevance=0.8,
            ))

        # Step 3: estimate causal effects via do-calculus
        causal_effects = await self._estimate_causal_effects(decision, causal_graph)
        steps.append(ReasoningStep(
            step_number=3,
            description="Estimate causal effects do(option) → objectives",
            conclusion="Causal effects estimated for all option-objective pairs",
        ))

        # Step 4: distinguish correlation from causation
        spurious = await self._detect_spurious_correlations(decision, context)
        for s in spurious:
            objections.append(Objection(
                statement=f"Potentially spurious correlation: {s}",
                severity=0.6,
            ))
        steps.append(ReasoningStep(
            step_number=4,
            description="Screen for spurious correlations in prior evidence",
            conclusion=f"Flagged {len(spurious)} potential spurious associations",
        ))

        # Step 5: score and recommend
        evaluations: list[OptionEvaluation] = []
        for opt in decision.options:
            effects = causal_effects.get(opt.name, {})
            avg_effect = sum(effects.values()) / max(len(effects), 1)
            score = max(0.0, min(1.0, 0.5 + avg_effect))
            evaluations.append(OptionEvaluation(
                option_name=opt.name,
                score=score,
                reasoning=f"Average causal effect: {avg_effect:.3f}. "
                          f"Effects: {effects}",
            ))

        best = max(evaluations, key=lambda e: e.score)
        steps.append(ReasoningStep(
            step_number=5,
            description="Rank options by net positive causal impact",
            conclusion=f"Recommendation: {best.option_name}",
        ))

        return AgentConclusion(
            agent_id=self.agent_id,
            recommendation=best.option_name,
            confidence=0.6,
            reasoning_chain=steps,
            option_evaluations=evaluations,
            evidence=evidence_items,
            objections=objections,
            metadata={
                "causal_graph": causal_graph,
                "confounders": confounders,
                "causal_effects": causal_effects,
            },
        )

    async def evaluate_option(
        self,
        option: str,
        decision: Decision,
        context: DecisionContext,
    ) -> OptionEvaluation:
        prompt = (
            f"Causally evaluate '{option}' for: {decision.name}\n"
            f"Objectives: {[o.name for o in decision.objectives]}\n"
            "Estimate the causal effect of choosing this option on each objective.\n"
            "JSON: {{score, pros, cons, risk_level, reasoning}}"
        )
        data = await self.llm.complete_json(
            prompt,
            system=self._build_system_prompt("Causal inference analyst."),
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

    async def _build_causal_graph(self, decision: Decision) -> dict[str, Any]:
        nodes = [f"do({o.name})" for o in decision.options]
        nodes += [o.name for o in decision.objectives]
        nodes += [u.name for u in decision.uncertainties]
        edges: list[dict[str, str]] = []
        for opt in decision.options:
            for obj in decision.objectives:
                edges.append({"from": f"do({opt.name})", "to": obj.name})
        for unc in decision.uncertainties:
            for affected in unc.affects:
                edges.append({"from": unc.name, "to": affected})

        prompt = (
            f"Decision: {decision.name}\n{decision.description}\n"
            f"Existing nodes: {nodes}\nExisting edges: {edges}\n\n"
            "Add 2-4 hidden causal variables (confounders, mediators) and their edges.\n"
            'JSON: {{"additional_nodes": [...], "additional_edges": [{{"from": "...", "to": "..."}}]}}'
        )
        data = await self.llm.complete_json(
            prompt,
            system=self._build_system_prompt("Causal graph constructor."),
            model=self.model or None,
        )
        nodes.extend(data.get("additional_nodes", []))
        edges.extend(data.get("additional_edges", []))
        return {"nodes": nodes, "edges": edges}

    async def _identify_confounders(
        self, decision: Decision, graph: dict[str, Any]
    ) -> list[str]:
        prompt = (
            f"Causal graph: {graph}\n\n"
            "Identify confounding variables that create backdoor paths "
            "between options and objectives.\n"
            'JSON: {{"confounders": ["...", "..."]}}'
        )
        data = await self.llm.complete_json(
            prompt,
            system=self._build_system_prompt("Confounder identification."),
            model=self.model or None,
        )
        return data.get("confounders", [])

    async def _estimate_causal_effects(
        self, decision: Decision, graph: dict[str, Any]
    ) -> dict[OptionName, dict[str, float]]:
        prompt = (
            f"Decision: {decision.name}\nCausal graph: {graph}\n"
            f"Options: {decision.option_names}\n"
            f"Objectives: {[o.name for o in decision.objectives]}\n\n"
            "Using do-calculus reasoning, estimate P(objective improves | do(option)) "
            "for each option-objective pair. Scale: -1 (strong negative) to +1 (strong positive).\n"
            'JSON: {{"option_name": {{"objective_name": causal_effect}}, ...}}'
        )
        data = await self.llm.complete_json(
            prompt,
            system=self._build_system_prompt("Causal effect estimator via do-calculus."),
            model=self.model or None,
        )
        result: dict[OptionName, dict[str, float]] = {}
        for opt in decision.options:
            raw = data.get(opt.name, {})
            result[opt.name] = {
                k: max(-1.0, min(1.0, float(v)))
                for k, v in raw.items()
            } if isinstance(raw, dict) else {}
        return result

    async def _detect_spurious_correlations(
        self, decision: Decision, context: DecisionContext
    ) -> list[str]:
        if not context.prior_conclusions:
            return []
        prompt = (
            f"Decision: {decision.name}\n"
            f"Prior conclusions: {list(context.prior_conclusions.keys())}\n\n"
            "Identify any claims that confuse correlation with causation.\n"
            'JSON: {{"spurious": ["description", ...]}}'
        )
        data = await self.llm.complete_json(
            prompt,
            system=self._build_system_prompt("Spurious correlation detector."),
            model=self.model or None,
        )
        return data.get("spurious", [])
