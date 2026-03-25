"""Stakeholder representation for multi-party decision problems."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from verdict.types import JsonDict, ObjectiveName, Probability, StakeholderName


class Preference(BaseModel):
    """A stakeholder's preference over a specific objective.

    Attributes:
        objective: Name of the objective this preference applies to.
        ideal_value: The value this stakeholder considers ideal.
        tolerance: Acceptable deviation from the ideal (same unit as the objective).
        weight: How much this stakeholder cares about this objective relative to others.
    """

    objective: ObjectiveName
    ideal_value: float | None = None
    tolerance: float = Field(default=0.1, ge=0)
    weight: float = Field(default=1.0, gt=0)


class Stakeholder(BaseModel):
    """A party whose interests are affected by the decision.

    Attributes:
        name: Unique identifier for this stakeholder.
        description: Natural-language role description.
        objectives: Ordered list of objectives this stakeholder cares about.
        preferences: Fine-grained preference per objective (optional).
        influence: Relative voting / bargaining weight in [0, 1].
        risk_tolerance: 0 = fully risk-averse, 1 = risk-neutral.
        information_set: Keys describing what data this stakeholder can access.
        metadata: Arbitrary extra context passed to agent prompts.
    """

    name: StakeholderName
    description: str = ""
    objectives: list[ObjectiveName] = Field(default_factory=list)
    preferences: list[Preference] = Field(default_factory=list)
    influence: float = Field(default=1.0, ge=0, le=1.0)
    risk_tolerance: float = Field(default=0.5, ge=0, le=1.0)
    information_set: list[str] = Field(default_factory=list)
    metadata: JsonDict = Field(default_factory=dict)

    @field_validator("preferences")
    @classmethod
    def _unique_pref_objectives(cls, v: list[Preference]) -> list[Preference]:
        seen: set[str] = set()
        for p in v:
            if p.objective in seen:
                msg = f"Duplicate preference for objective: {p.objective}"
                raise ValueError(msg)
            seen.add(p.objective)
        return v

    def preference_for(self, objective: ObjectiveName) -> Preference | None:
        """Return this stakeholder's preference for a given objective, or None."""
        for p in self.preferences:
            if p.objective == objective:
                return p
        return None

    def utility(self, scores: dict[ObjectiveName, float]) -> float:
        """Compute a scalar utility from per-objective raw scores.

        Uses preference weights when available, falls back to equal weighting.

        Args:
            scores: Raw score per objective name.

        Returns:
            Weighted utility (not normalised to [0,1]).
        """
        if not self.objectives:
            return 0.0

        total_weight = 0.0
        weighted_sum = 0.0
        for obj_name in self.objectives:
            raw = scores.get(obj_name, 0.0)
            pref = self.preference_for(obj_name)
            w = pref.weight if pref else 1.0
            total_weight += w
            weighted_sum += w * raw

        return weighted_sum / total_weight if total_weight > 0 else 0.0


class StakeholderSet(BaseModel):
    """Collection of stakeholders involved in a decision."""

    stakeholders: list[Stakeholder] = Field(default_factory=list)

    @field_validator("stakeholders")
    @classmethod
    def _unique_names(cls, v: list[Stakeholder]) -> list[Stakeholder]:
        seen: set[str] = set()
        for s in v:
            if s.name in seen:
                msg = f"Duplicate stakeholder name: {s.name}"
                raise ValueError(msg)
            seen.add(s.name)
        return v

    def by_name(self, name: StakeholderName) -> Stakeholder:
        for s in self.stakeholders:
            if s.name == name:
                return s
        msg = f"No stakeholder named '{name}'"
        raise KeyError(msg)

    @property
    def names(self) -> list[StakeholderName]:
        return [s.name for s in self.stakeholders]

    @property
    def count(self) -> int:
        return len(self.stakeholders)

    def influence_weights(self) -> dict[StakeholderName, float]:
        """Return normalised influence weights summing to 1."""
        total = sum(s.influence for s in self.stakeholders)
        if total == 0:
            n = len(self.stakeholders)
            return {s.name: 1.0 / n for s in self.stakeholders}
        return {s.name: s.influence / total for s in self.stakeholders}
