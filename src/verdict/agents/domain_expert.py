"""Domain expert agent with RAG-enhanced knowledge retrieval."""

from __future__ import annotations

from typing import Any

from verdict.agents.base import (
    AgentConclusion,
    Evidence,
    OptionEvaluation,
    ReasoningAgent,
    ReasoningStep,
    agent_registry,
)
from verdict.core.decision import Decision, DecisionContext
from verdict.logging import get_logger

log = get_logger(__name__)


@agent_registry.register("domain_expert")
class DomainExpert(ReasoningAgent):
    """Agent that leverages domain-specific knowledge for evaluation.

    Enriches its reasoning with external context documents provided at
    construction time, functioning as a lightweight RAG pipeline.

    Pipeline:
    1. Retrieve the most relevant context chunks for the decision.
    2. Synthesise domain knowledge into evaluation criteria.
    3. Score each option against domain-specific best practices.
    4. Flag domain-specific risks invisible to generalist agents.
    """

    agent_type = "domain_expert"

    def __init__(
        self,
        *,
        domain: str = "general",
        knowledge_base: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.domain = domain
        self.knowledge_base = knowledge_base or []

    async def reason(
        self,
        decision: Decision,
        context: DecisionContext,
    ) -> AgentConclusion:
        steps: list[ReasoningStep] = []
        evidence_items: list[Evidence] = []

        # Step 1: retrieve relevant knowledge
        relevant = self._retrieve(decision.description + " " + decision.name)
        steps.append(ReasoningStep(
            step_number=1,
            description=f"Retrieve domain knowledge from {self.domain} corpus",
            conclusion=f"Retrieved {len(relevant)} relevant chunks",
        ))
        for chunk in relevant:
            evidence_items.append(Evidence(
                statement=chunk[:200],
                source=f"knowledge_base/{self.domain}",
                relevance=0.8,
            ))

        # Step 2: domain-specific evaluation criteria
        criteria = await self._derive_criteria(decision, relevant)
        steps.append(ReasoningStep(
            step_number=2,
            description="Derive domain-specific evaluation criteria",
            conclusion=f"Established {len(criteria)} evaluation criteria",
        ))

        # Step 3: score options
        evaluations = await self._score_options(decision, criteria, relevant)
        steps.append(ReasoningStep(
            step_number=3,
            description="Score each option against domain criteria",
            conclusion="Scoring complete",
        ))

        # Step 4: domain risk flagging
        risks = await self._flag_domain_risks(decision, relevant)
        steps.append(ReasoningStep(
            step_number=4,
            description="Flag domain-specific risks",
            conclusion=f"Identified {len(risks)} domain risks",
        ))

        best = max(evaluations, key=lambda e: e.score)
        return AgentConclusion(
            agent_id=self.agent_id,
            recommendation=best.option_name,
            confidence=0.65,
            reasoning_chain=steps,
            option_evaluations=evaluations,
            evidence=evidence_items,
            metadata={
                "domain": self.domain,
                "criteria": criteria,
                "domain_risks": risks,
            },
        )

    async def evaluate_option(
        self,
        option: str,
        decision: Decision,
        context: DecisionContext,
    ) -> OptionEvaluation:
        relevant = self._retrieve(f"{option} {decision.name}")
        kb_text = "\n".join(relevant[:3]) if relevant else "No domain knowledge available."
        prompt = (
            f"As a {self.domain} domain expert, evaluate '{option}' for: {decision.name}\n"
            f"Domain knowledge:\n{kb_text}\n"
            f"Option: {decision.option_by_name(option).params}\n"
            "JSON: {{score, pros, cons, risk_level, reasoning}}"
        )
        data = await self.llm.complete_json(
            prompt,
            system=self._build_system_prompt(f"{self.domain} domain expert."),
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

    def _retrieve(self, query: str, top_k: int = 5) -> list[str]:
        """Simple keyword-overlap retrieval over the knowledge base."""
        if not self.knowledge_base:
            return []
        query_terms = set(query.lower().split())
        scored: list[tuple[float, str]] = []
        for chunk in self.knowledge_base:
            chunk_terms = set(chunk.lower().split())
            overlap = len(query_terms & chunk_terms)
            if overlap > 0:
                scored.append((overlap / max(len(query_terms), 1), chunk))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [s[1] for s in scored[:top_k]]

    async def _derive_criteria(
        self, decision: Decision, context_chunks: list[str]
    ) -> list[str]:
        kb_text = "\n".join(context_chunks[:3]) if context_chunks else ""
        prompt = (
            f"As a {self.domain} expert reviewing: {decision.name}\n"
            f"Background:\n{kb_text}\n\n"
            "List 3-5 domain-specific evaluation criteria.\n"
            'JSON: {{"criteria": ["...", "..."]}}'
        )
        data = await self.llm.complete_json(
            prompt,
            system=self._build_system_prompt(f"{self.domain} criteria designer."),
            model=self.model or None,
        )
        return data.get("criteria", [])

    async def _score_options(
        self,
        decision: Decision,
        criteria: list[str],
        context_chunks: list[str],
    ) -> list[OptionEvaluation]:
        kb_text = "\n".join(context_chunks[:3]) if context_chunks else ""
        prompt = (
            f"Decision: {decision.name}\n"
            f"Domain: {self.domain}\n"
            f"Criteria: {criteria}\n"
            f"Knowledge:\n{kb_text}\n"
            f"Options: {[f'{o.name}: {o.params}' for o in decision.options]}\n\n"
            "Score each option 0-1 on domain criteria.\n"
            'JSON: [{{"option_name": "...", "score": 0-1, "pros": [...], '
            '"cons": [...], "reasoning": "..."}}]'
        )
        data = await self.llm.complete_json(
            prompt,
            system=self._build_system_prompt(f"{self.domain} option scorer."),
            model=self.model or None,
        )
        raw = data if isinstance(data, list) else data.get("evaluations", [])
        evals = []
        for item in raw:
            if isinstance(item, dict) and "option_name" in item:
                evals.append(OptionEvaluation(
                    option_name=item["option_name"],
                    score=float(item.get("score", 0.5)),
                    pros=item.get("pros", []),
                    cons=item.get("cons", []),
                    reasoning=item.get("reasoning", ""),
                ))
        for opt in decision.options:
            if not any(e.option_name == opt.name for e in evals):
                evals.append(OptionEvaluation(option_name=opt.name, score=0.5))
        return evals

    async def _flag_domain_risks(
        self, decision: Decision, context_chunks: list[str]
    ) -> list[str]:
        kb_text = "\n".join(context_chunks[:3]) if context_chunks else ""
        prompt = (
            f"As a {self.domain} expert, what domain-specific risks does "
            f"'{decision.name}' face that a generalist might miss?\n"
            f"Context:\n{kb_text}\n"
            'JSON: {{"risks": ["...", "..."]}}'
        )
        data = await self.llm.complete_json(
            prompt,
            system=self._build_system_prompt(f"{self.domain} risk specialist."),
            model=self.model or None,
        )
        return data.get("risks", [])
