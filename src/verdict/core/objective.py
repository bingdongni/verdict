"""Objective function modelling for multi-criteria decisions."""

from __future__ import annotations

from typing import Any, Callable

from pydantic import BaseModel, Field, field_validator

from verdict.types import Direction, ObjectiveName, Score


class Objective(BaseModel):
    """A single optimisation objective within a decision problem.

    Attributes:
        name: Machine-friendly identifier (unique within a decision).
        description: Human-readable explanation of what this objective measures.
        direction: Whether to maximize or minimize.
        weight: Relative importance weight used during aggregation.
        scale_min: Lower bound of the raw score range.
        scale_max: Upper bound of the raw score range.
        unit: Optional measurement unit label.
    """

    name: ObjectiveName
    description: str = ""
    direction: Direction = Direction.MAXIMIZE
    weight: float = Field(default=1.0, gt=0)
    scale_min: float = 0.0
    scale_max: float = 1.0
    unit: str = ""

    @field_validator("scale_max")
    @classmethod
    def _max_gt_min(cls, v: float, info: Any) -> float:
        scale_min = info.data.get("scale_min", 0.0)
        if v <= scale_min:
            msg = f"scale_max ({v}) must exceed scale_min ({scale_min})"
            raise ValueError(msg)
        return v

    def normalize(self, raw: float) -> Score:
        """Map a raw measurement into the [0, 1] range.

        When direction is MINIMIZE the result is flipped so that
        higher normalised scores always mean *better*.

        Args:
            raw: Value on the original scale.

        Returns:
            Normalised score in [0, 1].
        """
        clamped = max(self.scale_min, min(self.scale_max, raw))
        span = self.scale_max - self.scale_min
        ratio = (clamped - self.scale_min) / span if span > 0 else 0.5
        if self.direction == Direction.MINIMIZE:
            ratio = 1.0 - ratio
        return ratio

    def denormalize(self, score: Score) -> float:
        """Inverse of ``normalize`` — map [0, 1] back to the raw scale."""
        effective = score if self.direction == Direction.MAXIMIZE else 1.0 - score
        span = self.scale_max - self.scale_min
        return self.scale_min + effective * span


class ObjectiveSet(BaseModel):
    """Ordered collection of objectives with aggregate utilities."""

    objectives: list[Objective] = Field(default_factory=list, min_length=1)

    @field_validator("objectives")
    @classmethod
    def _unique_names(cls, v: list[Objective]) -> list[Objective]:
        seen: set[str] = set()
        for obj in v:
            if obj.name in seen:
                msg = f"Duplicate objective name: {obj.name}"
                raise ValueError(msg)
            seen.add(obj.name)
        return v

    def weighted_sum(self, scores: dict[ObjectiveName, float]) -> float:
        """Compute the weighted-sum aggregate over normalised scores.

        Args:
            scores: Raw (un-normalised) score per objective name.

        Returns:
            Aggregate utility in [0, 1].
        """
        total_weight = sum(o.weight for o in self.objectives)
        agg = 0.0
        for obj in self.objectives:
            raw = scores.get(obj.name, (obj.scale_min + obj.scale_max) / 2)
            agg += obj.weight * obj.normalize(raw)
        return agg / total_weight if total_weight > 0 else 0.0

    def by_name(self, name: ObjectiveName) -> Objective:
        """Look up an objective by name, raising ``KeyError`` if absent."""
        for obj in self.objectives:
            if obj.name == name:
                return obj
        msg = f"No objective named '{name}'"
        raise KeyError(msg)

    @property
    def names(self) -> list[ObjectiveName]:
        return [o.name for o in self.objectives]
