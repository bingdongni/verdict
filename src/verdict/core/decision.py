"""Decision problem definition — the central data structure of verdict.

A ``Decision`` captures the full specification of a multi-stakeholder,
multi-objective decision under uncertainty.  It serves as the input to
every Agent, Protocol, and Verification module.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Self
from uuid import uuid4

import numpy as np
from pydantic import BaseModel, Field, field_validator, model_validator

from verdict.core.constraint import Constraint, ConstraintSet
from verdict.core.objective import Objective, ObjectiveSet
from verdict.core.stakeholder import Stakeholder, StakeholderSet
from verdict.core.uncertainty import Uncertainty
from verdict.types import DecisionId, JsonDict, ObjectiveName, OptionName, StakeholderName


class Option(BaseModel):
    """A candidate action or strategy that the decision-maker can choose.

    Attributes:
        name: Unique label for this option.
        description: Human-readable summary.
        params: Arbitrary numeric / categorical parameters
                (e.g. ``{"equity": 0.8, "bonds": 0.1}``).
        metadata: Extra context forwarded to agent prompts.
    """

    name: OptionName
    description: str = ""
    params: JsonDict = Field(default_factory=dict)
    metadata: JsonDict = Field(default_factory=dict)


class DecisionContext(BaseModel):
    """Mutable state that accumulates as a Tribunal session progresses.

    Agents receive this so they can condition on earlier conclusions.

    Attributes:
        round_number: Current deliberation round (0-indexed).
        prior_conclusions: agent_id → serialised ``AgentConclusion``.
        shared_evidence: Evidence surfaced by any agent so far.
        protocol_phase: Which protocol phase is active.
        metadata: Protocol-specific extras.
    """

    round_number: int = 0
    prior_conclusions: dict[str, JsonDict] = Field(default_factory=dict)
    shared_evidence: list[str] = Field(default_factory=list)
    protocol_phase: str = ""
    metadata: JsonDict = Field(default_factory=dict)


class Decision(BaseModel):
    """Complete specification of a decision problem.

    This is the primary input handed to ``Tribunal.deliberate()``.

    Attributes:
        id: Globally unique identifier (auto-generated).
        name: Short human-readable title.
        description: Detailed natural-language problem statement.
        options: The set of candidate actions.
        stakeholders: Parties affected by the outcome.
        uncertainties: Sources of randomness or unknown information.
        objectives: Criteria used to evaluate options.
        constraints: Hard and soft constraints filtering the option space.
        metadata: Arbitrary extra context.
    """

    id: DecisionId = Field(default_factory=uuid4)
    name: str
    description: str = ""
    options: list[Option] = Field(min_length=2)
    stakeholders: list[Stakeholder] = Field(default_factory=list)
    uncertainties: list[Uncertainty] = Field(default_factory=list)
    objectives: list[Objective] = Field(min_length=1)
    constraints: list[Constraint] = Field(default_factory=list)
    metadata: JsonDict = Field(default_factory=dict)

    # ---- validators ----

    @field_validator("options")
    @classmethod
    def _unique_option_names(cls, v: list[Option]) -> list[Option]:
        seen: set[str] = set()
        for o in v:
            if o.name in seen:
                msg = f"Duplicate option name: {o.name}"
                raise ValueError(msg)
            seen.add(o.name)
        return v

    @model_validator(mode="after")
    def _cross_validate(self) -> Self:
        obj_names = {o.name for o in self.objectives}
        for s in self.stakeholders:
            for pref in s.preferences:
                if pref.objective not in obj_names:
                    msg = (
                        f"Stakeholder '{s.name}' references unknown "
                        f"objective '{pref.objective}'"
                    )
                    raise ValueError(msg)
        for u in self.uncertainties:
            for affected in u.affects:
                if affected not in obj_names:
                    msg = (
                        f"Uncertainty '{u.name}' references unknown "
                        f"objective '{affected}'"
                    )
                    raise ValueError(msg)
        return self

    # ---- convenience accessors ----

    @property
    def option_names(self) -> list[OptionName]:
        return [o.name for o in self.options]

    @property
    def objective_set(self) -> ObjectiveSet:
        return ObjectiveSet(objectives=self.objectives)

    @property
    def stakeholder_set(self) -> StakeholderSet:
        return StakeholderSet(stakeholders=self.stakeholders)

    @property
    def constraint_set(self) -> ConstraintSet:
        return ConstraintSet(constraints=self.constraints)

    def option_by_name(self, name: OptionName) -> Option:
        for o in self.options:
            if o.name == name:
                return o
        msg = f"No option named '{name}'"
        raise KeyError(msg)

    # ---- feasibility ----

    def feasible_options(self) -> list[Option]:
        """Return options that satisfy all hard constraints."""
        cs = self.constraint_set
        return [o for o in self.options if cs.all_satisfied(o.params)]

    def validate_option(self, name: OptionName) -> list[Constraint]:
        """Return the list of constraints violated by the named option."""
        opt = self.option_by_name(name)
        return self.constraint_set.violations(opt.params)

    # ---- game-theoretic transforms ----

    def to_payoff_matrix(
        self,
        evaluator: dict[tuple[StakeholderName, OptionName], float] | None = None,
    ) -> np.ndarray:
        """Build an (S x O) payoff matrix for S stakeholders and O options.

        When ``evaluator`` is None, payoffs are computed from stakeholder
        utility over objective scores stored in ``option.params``.

        Returns:
            2-D numpy array of shape (num_stakeholders, num_options).
        """
        n_s = len(self.stakeholders)
        n_o = len(self.options)
        matrix = np.zeros((n_s, n_o))
        for si, s in enumerate(self.stakeholders):
            for oi, o in enumerate(self.options):
                if evaluator:
                    matrix[si, oi] = evaluator.get((s.name, o.name), 0.0)
                else:
                    matrix[si, oi] = s.utility(o.params)
        return matrix

    def to_decision_tree(self) -> dict[str, Any]:
        """Serialise as a simple decision-tree dict (for visualisation).

        Structure::

            {
              "root": decision_name,
              "branches": [
                {"option": name, "uncertainties": [...], "outcomes": [...]}
              ]
            }
        """
        branches = []
        for opt in self.options:
            unc_nodes = []
            for u in self.uncertainties:
                if hasattr(u.distribution, "outcomes"):
                    unc_nodes.append({
                        "uncertainty": u.name,
                        "outcomes": list(u.distribution.outcomes.keys()),  # type: ignore[union-attr]
                    })
                else:
                    unc_nodes.append({
                        "uncertainty": u.name,
                        "outcomes": ["low", "medium", "high"],
                    })
            branches.append({
                "option": opt.name,
                "uncertainties": unc_nodes,
            })
        return {"root": self.name, "branches": branches}

    # ---- serialisation ----

    @classmethod
    def from_yaml(cls, path: str | Path) -> Decision:
        """Load a Decision from a YAML file.

        Requires PyYAML (not a core dependency); raises ImportError if absent.
        """
        import yaml  # noqa: local import to keep yaml optional

        with open(path) as fh:
            data = yaml.safe_load(fh)
        return cls.model_validate(data)

    @classmethod
    def from_json(cls, path: str | Path) -> Decision:
        """Load a Decision from a JSON file."""
        with open(path) as fh:
            data = json.load(fh)
        return cls.model_validate(data)

    def to_json(self, path: str | Path | None = None) -> str:
        """Serialise to a JSON string, optionally writing to a file."""
        payload = self.model_dump_json(indent=2)
        if path:
            Path(path).write_text(payload)
        return payload

    def summary(self) -> str:
        """One-paragraph human-readable summary for agent prompts."""
        lines = [
            f"Decision: {self.name}",
            f"Description: {self.description}" if self.description else "",
            f"Options ({len(self.options)}): {', '.join(self.option_names)}",
            f"Objectives ({len(self.objectives)}): "
            + ", ".join(o.name for o in self.objectives),
        ]
        if self.stakeholders:
            lines.append(
                f"Stakeholders ({len(self.stakeholders)}): "
                + ", ".join(s.name for s in self.stakeholders)
            )
        if self.uncertainties:
            lines.append(
                f"Uncertainties ({len(self.uncertainties)}): "
                + ", ".join(u.name for u in self.uncertainties)
            )
        if self.constraints:
            lines.append(f"Constraints: {len(self.constraints)} defined")
        return "\n".join(ln for ln in lines if ln)
