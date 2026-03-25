"""Devil's Advocate agent — systematically argues against the majority view.

Forces rigorous examination of every option by constructing the strongest
possible counter-arguments, identifying hidden risks, and stress-testing
assumptions.
"""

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


@agent_registry.register("devils_advocate")
class DevilsAdvocate(ReasoningAgent):
    """Agent dedicated to stress-testing the emerging consensus.

    Strategy:
    1. Identify which option the majority is leaning toward (from context).
    2. Build the strongest possible case *against* that option.
    3. Surface worst-case scenarios, hidden assumptions, and tail risks.
    4. Recommend the *second-best* option or flag critical weaknesses.

    The adversarial posture is deliberate: this agent exists so the
    tribunal does not suffer from groupthink.
    """

    agent_type = "devils_advocate"

    async def reason(
        self,
        decision: Decision,
        context: DecisionContext,
    ) -> AgentConclusion:
        steps: list[ReasoningStep] = []
        evidence_items: list[Evidence] = []
        objections: list[Objection] = []

        # Step 1: identify the front-runner
        front_runner = self._identify_front_runner(decision, context)
        steps.append(ReasoningStep(
            step_number=1,
            description="Identify the option most favoured by other agents",
            conclusion=f"Front-runner: {front_runner or 'none identified'}",
        ))

        # Step 2: attack the front-runner
        if front_runner:
            attack = await self._attack_option(front_runner, decision, context)
            objections.extend(attack["objections"])
            evidence_items.extend(attack["evidence"])
            steps.append(ReasoningStep(
                step_number=2,
                description=f"Construct counter-arguments against '{front_runner}'",
                conclusion=f"Raised {len(attack['objections'])} objections",
            ))

        # Step 3: worst-case analysis for all options
        worst_cases = await self._worst_case_analysis(decision)
        steps.append(ReasoningStep(
            step_number=3,
            description="Analyse worst-case scenarios for every option",
            conclusion=f"Worst-case scenarios mapped for {len(decision.options)} options",
        ))

        # Step 4: hidden assumption audit
        assumptions = await self._audit_assumptions(decision, context)
        steps.append(ReasoningStep(
            step_number=4,
            description="Audit hidden assumptions in the decision framing",
            conclusion=f"Identified {len(assumptions)} implicit assumptions",
        ))

        # Step 5: recommend the contrarian pick
        evaluations = await self._evaluate_all(decision, worst_cases)
        contrarian = self._select_contrarian(evaluations, front_runner)
        steps.append(ReasoningStep(
            step_number=5,
            description="Select contrarian recommendation based on adversarial analysis",
            conclusion=f"Contrarian pick: {contrarian}",
        ))

        return AgentConclusion(
            agent_id=self.agent_id,
            recommendation=contrarian,
            confidence=0.45,
            reasoning_chain=steps,
            option_evaluations=evaluations,
            evidence=evidence_items,
            objections=objections,
            metadata={
                "front_runner": front_runner,
                "worst_cases": worst_cases,
                "hidden_assumptions": assumptions,
            },
        )

    async def evaluate_option(
        self,
        option: str,
        decision: Decision,
        context: DecisionContext,
    ) -> OptionEvaluation:
        prompt = (
            f"You are a devil's advocate. Critically evaluate '{option}' "
            f"for the decision: {decision.name}.\n"
            f"Description: {decision.description}\n"
            f"Option details: {decision.option_by_name(option).params}\n\n"
            "Focus on weaknesses, risks, and hidden costs.\n"
            "Respond in JSON: {{score, pros, cons, risk_level, reasoning}}"
        )
        data = await self.llm.complete_json(
            prompt,
            system=self._build_system_prompt(
                "Adversarial evaluator. Find flaws others miss."
            ),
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

    def _identify_front_runner(
        self, decision: Decision, context: DecisionContext
    ) -> OptionName | None:
        if not context.prior_conclusions:
            return None
        vote_count: dict[str, int] = {}
        for conc in context.prior_conclusions.values():
            rec = conc.get("recommendation", "")
            if rec:
                vote_count[rec] = vote_count.get(rec, 0) + 1
        if not vote_count:
            return None
        return max(vote_count, key=vote_count.get)  # type: ignore[arg-type]

    async def _attack_option(
        self,
        option: OptionName,
        decision: Decision,
        context: DecisionContext,
    ) -> dict[str, Any]:
        opt = decision.option_by_name(option)
        prompt = (
            f"Decision: {decision.name}\n{decision.description}\n"
            f"The emerging favourite is '{option}' with params {opt.params}.\n\n"
            "Build the strongest possible case AGAINST this option:\n"
            "1. Identify 3-5 critical weaknesses or risks.\n"
            "2. Find evidence that undermines the case for it.\n"
            "3. Describe the worst realistic outcome.\n\n"
            "Respond in JSON:\n"
            '{{"objections": [{{"statement": "...", "severity": 0-1}}], '
            '"evidence": [{{"statement": "...", "relevance": 0-1}}], '
            '"worst_outcome": "..."}}'
        )
        data = await self.llm.complete_json(
            prompt,
            system=self._build_system_prompt(
                "Devil's advocate attacking the front-runner option."
            ),
            model=self.model or None,
        )
        objs = [
            Objection(
                target_option=option,
                statement=o.get("statement", ""),
                severity=float(o.get("severity", 0.6)),
            )
            for o in data.get("objections", [])
            if isinstance(o, dict)
        ]
        evs = [
            Evidence(
                statement=e.get("statement", ""),
                relevance=float(e.get("relevance", 0.7)),
                source="adversarial_analysis",
            )
            for e in data.get("evidence", [])
            if isinstance(e, dict)
        ]
        return {"objections": objs, "evidence": evs}

    async def _worst_case_analysis(
        self, decision: Decision
    ) -> dict[OptionName, str]:
        prompt = (
            f"Decision: {decision.name}\n{decision.description}\n"
            f"Options: {decision.option_names}\n\n"
            "For each option, describe the worst realistic outcome "
            "that could occur if it were chosen.\n"
            'Respond in JSON: {{"option_name": "worst case description", ...}}'
        )
        data = await self.llm.complete_json(
            prompt,
            system=self._build_system_prompt("Worst-case scenario analyst."),
            model=self.model or None,
        )
        return {
            name: str(data.get(name, "Unknown"))
            for name in decision.option_names
        }

    async def _audit_assumptions(
        self, decision: Decision, context: DecisionContext
    ) -> list[str]:
        prior_text = ""
        if context.prior_conclusions:
            for aid, conc in context.prior_conclusions.items():
                chain = conc.get("reasoning_chain", [])
                if chain:
                    prior_text += f"\n{aid}'s reasoning: " + "; ".join(
                        s.get("conclusion", "") for s in chain[:3] if isinstance(s, dict)
                    )
        prompt = (
            f"Decision: {decision.name}\n{decision.description}\n"
            f"{prior_text}\n\n"
            "Identify 3-5 implicit assumptions that could be wrong.\n"
            'Respond in JSON: {{"assumptions": ["...", "..."]}}'
        )
        data = await self.llm.complete_json(
            prompt,
            system=self._build_system_prompt("Hidden assumption auditor."),
            model=self.model or None,
        )
        return data.get("assumptions", [])

    async def _evaluate_all(
        self, decision: Decision, worst_cases: dict[str, str]
    ) -> list[OptionEvaluation]:
        prompt = (
            f"Decision: {decision.name}\n"
            f"Options and worst cases:\n" +
            "\n".join(f"- {n}: worst case = {worst_cases.get(n, '?')}"
                      for n in decision.option_names) +
            "\n\nRate each option 0-1 from a risk-aware perspective.\n"
            "Respond in JSON: [{{"
            '"option_name": "...", "score": 0-1, "risk_level": 0-1, '
            '"pros": [...], "cons": [...], "reasoning": "..."}}]'
        )
        data = await self.llm.complete_json(
            prompt,
            system=self._build_system_prompt("Risk-weighted option scorer."),
            model=self.model or None,
        )
        raw_list = data if isinstance(data, list) else data.get("evaluations", [])
        evals = []
        for item in raw_list:
            if isinstance(item, dict) and "option_name" in item:
                evals.append(OptionEvaluation(
                    option_name=item["option_name"],
                    score=float(item.get("score", 0.4)),
                    pros=item.get("pros", []),
                    cons=item.get("cons", []),
                    risk_level=float(item.get("risk_level", 0.6)),
                    reasoning=item.get("reasoning", ""),
                ))
        for opt in decision.options:
            if not any(e.option_name == opt.name for e in evals):
                evals.append(OptionEvaluation(option_name=opt.name, score=0.4))
        return evals

    @staticmethod
    def _select_contrarian(
        evaluations: list[OptionEvaluation],
        front_runner: OptionName | None,
    ) -> OptionName:
        candidates = [e for e in evaluations if e.option_name != front_runner]
        if not candidates:
            candidates = evaluations
        return max(candidates, key=lambda e: e.score).option_name
