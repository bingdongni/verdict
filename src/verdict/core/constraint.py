"""Constraint modelling for decision problems."""

from __future__ import annotations

import operator
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field


_OPS: dict[str, Callable[[float, float], bool]] = {
    ">=": operator.ge,
    "<=": operator.le,
    ">": operator.gt,
    "<": operator.lt,
    "==": operator.eq,
    "!=": operator.ne,
}


class Constraint(BaseModel):
    """A hard or soft constraint on option parameters.

    A hard constraint eliminates any option that violates it.  A soft
    constraint contributes a penalty to the option's utility but does not
    disqualify it outright.

    Attributes:
        expression: Human-readable constraint string (e.g. ``"equity >= 0.1"``).
        field: The option parameter name referenced by this constraint.
        op: Comparison operator as a string.
        value: The threshold value.
        hard: If True the constraint is hard (violation = infeasible).
        penalty: For soft constraints, the utility penalty per unit of violation.
        description: Optional explanation of why this constraint exists.
    """

    expression: str = ""
    field: str
    op: Literal[">=", "<=", ">", "<", "==", "!="] = ">="
    value: float = 0.0
    hard: bool = True
    penalty: float = Field(default=0.0, ge=0)
    description: str = ""

    def satisfied(self, option_params: dict[str, Any]) -> bool:
        """Check whether an option satisfies this constraint.

        Args:
            option_params: Parameter dict of the option under test.

        Returns:
            True when the constraint is met.  Missing fields are treated
            as violations for hard constraints and as satisfied for soft ones.
        """
        raw = option_params.get(self.field)
        if raw is None:
            return not self.hard
        try:
            numeric = float(raw)
        except (TypeError, ValueError):
            return not self.hard
        cmp = _OPS[self.op]
        return cmp(numeric, self.value)

    def violation_magnitude(self, option_params: dict[str, Any]) -> float:
        """Return how far the option is from satisfying the constraint.

        A value of 0 means the constraint is met; positive values indicate
        violation magnitude (always non-negative).

        Args:
            option_params: Parameter dict of the option under test.
        """
        raw = option_params.get(self.field)
        if raw is None:
            return 1.0 if self.hard else 0.0
        try:
            numeric = float(raw)
        except (TypeError, ValueError):
            return 1.0 if self.hard else 0.0
        if self.satisfied(option_params):
            return 0.0
        return abs(numeric - self.value)

    @classmethod
    def parse(cls, expr: str, *, hard: bool = True) -> Constraint:
        """Parse a simple constraint expression like ``"equity >= 0.1"``.

        Supports operators: ``>=  <=  >  <  ==  !=``.
        """
        expr = expr.strip()
        for token in (">=", "<=", "!=", "==", ">", "<"):
            if token in expr:
                parts = expr.split(token, maxsplit=1)
                if len(parts) == 2:
                    field_name = parts[0].strip()
                    threshold = float(parts[1].strip())
                    return cls(
                        expression=expr,
                        field=field_name,
                        op=token,  # type: ignore[arg-type]
                        value=threshold,
                        hard=hard,
                    )
        msg = f"Cannot parse constraint expression: '{expr}'"
        raise ValueError(msg)


class ConstraintSet(BaseModel):
    """Collection of constraints with batch evaluation."""

    constraints: list[Constraint] = Field(default_factory=list)

    def all_satisfied(self, option_params: dict[str, Any]) -> bool:
        """True only when every hard constraint is satisfied."""
        return all(
            c.satisfied(option_params)
            for c in self.constraints
            if c.hard
        )

    def violations(self, option_params: dict[str, Any]) -> list[Constraint]:
        """Return the subset of constraints violated by the given option."""
        return [c for c in self.constraints if not c.satisfied(option_params)]

    def total_penalty(self, option_params: dict[str, Any]) -> float:
        """Sum of soft-constraint penalties for violated soft constraints."""
        return sum(
            c.penalty * c.violation_magnitude(option_params)
            for c in self.constraints
            if not c.hard and not c.satisfied(option_params)
        )

    @classmethod
    def from_expressions(cls, exprs: list[str], *, hard: bool = True) -> ConstraintSet:
        """Convenience factory to parse a list of expression strings."""
        return cls(constraints=[Constraint.parse(e, hard=hard) for e in exprs])
