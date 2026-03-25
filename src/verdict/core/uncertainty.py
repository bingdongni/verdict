"""Uncertainty modelling for decision problems under risk."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, field_validator, model_validator


class DiscreteDistribution(BaseModel):
    """Finite set of outcomes with explicit probabilities.

    Attributes:
        outcomes: Mapping from outcome label to probability.
    """

    kind: Literal["discrete"] = "discrete"
    outcomes: dict[str, float]

    @field_validator("outcomes")
    @classmethod
    def _valid_probabilities(cls, v: dict[str, float]) -> dict[str, float]:
        if not v:
            msg = "At least one outcome required"
            raise ValueError(msg)
        for label, p in v.items():
            if p < 0 or p > 1:
                msg = f"Probability for '{label}' out of [0,1]: {p}"
                raise ValueError(msg)
        total = sum(v.values())
        if abs(total - 1.0) > 1e-6:
            msg = f"Probabilities must sum to 1, got {total}"
            raise ValueError(msg)
        return v

    def sample(self, rng: np.random.Generator | None = None) -> str:
        gen = rng or np.random.default_rng()
        labels = list(self.outcomes.keys())
        probs = list(self.outcomes.values())
        idx: int = int(gen.choice(len(labels), p=probs))
        return labels[idx]

    def expected_value(self, values: dict[str, float]) -> float:
        """Compute E[X] given a numeric mapping for each outcome."""
        return sum(self.outcomes[k] * values.get(k, 0.0) for k in self.outcomes)

    def entropy(self) -> float:
        return -sum(p * math.log2(p) for p in self.outcomes.values() if p > 0)


class GaussianDistribution(BaseModel):
    """Normal distribution parameterised by mean and standard deviation."""

    kind: Literal["gaussian"] = "gaussian"
    mean: float
    std: float = Field(gt=0)

    def sample(self, rng: np.random.Generator | None = None) -> float:
        gen = rng or np.random.default_rng()
        return float(gen.normal(self.mean, self.std))

    def pdf(self, x: float) -> float:
        coeff = 1.0 / (self.std * math.sqrt(2 * math.pi))
        exponent = -0.5 * ((x - self.mean) / self.std) ** 2
        return coeff * math.exp(exponent)

    def cdf(self, x: float) -> float:
        return 0.5 * (1.0 + math.erf((x - self.mean) / (self.std * math.sqrt(2))))

    def interval(self, confidence: float = 0.95) -> tuple[float, float]:
        from scipy.stats import norm  # local to avoid top-level scipy import

        z = norm.ppf(0.5 + confidence / 2)
        return (self.mean - z * self.std, self.mean + z * self.std)


class BetaDistribution(BaseModel):
    """Beta distribution on [0, 1], useful for probability estimates."""

    kind: Literal["beta"] = "beta"
    alpha: float = Field(gt=0)
    beta_param: float = Field(gt=0)

    def sample(self, rng: np.random.Generator | None = None) -> float:
        gen = rng or np.random.default_rng()
        return float(gen.beta(self.alpha, self.beta_param))

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta_param)

    @property
    def variance(self) -> float:
        ab = self.alpha + self.beta_param
        return (self.alpha * self.beta_param) / (ab * ab * (ab + 1))

    def update(self, successes: int, failures: int) -> BetaDistribution:
        """Return a posterior Beta after observing Bernoulli outcomes."""
        return BetaDistribution(
            alpha=self.alpha + successes,
            beta_param=self.beta_param + failures,
        )


class UniformDistribution(BaseModel):
    """Continuous uniform distribution on [low, high]."""

    kind: Literal["uniform"] = "uniform"
    low: float = 0.0
    high: float = 1.0

    @model_validator(mode="after")
    def _check_bounds(self) -> UniformDistribution:
        if self.high <= self.low:
            msg = f"high ({self.high}) must exceed low ({self.low})"
            raise ValueError(msg)
        return self

    def sample(self, rng: np.random.Generator | None = None) -> float:
        gen = rng or np.random.default_rng()
        return float(gen.uniform(self.low, self.high))

    @property
    def mean(self) -> float:
        return (self.low + self.high) / 2

    @property
    def variance(self) -> float:
        return ((self.high - self.low) ** 2) / 12


DistributionUnion = DiscreteDistribution | GaussianDistribution | BetaDistribution | UniformDistribution


class Uncertainty(BaseModel):
    """A named source of uncertainty within a decision problem.

    Attributes:
        name: Machine-friendly identifier (unique within a decision).
        description: What this uncertain factor represents.
        distribution: The prior probability model.
        observable: Whether the true value can be revealed before deciding.
        affects: List of objective names influenced by this uncertainty.
    """

    name: str
    description: str = ""
    distribution: DistributionUnion = Field(discriminator="kind")
    observable: bool = False
    affects: list[str] = Field(default_factory=list)

    def sample(self, rng: np.random.Generator | None = None) -> float | str:
        return self.distribution.sample(rng=rng)

    def expected_value(self, values: dict[str, float] | None = None) -> float:
        dist = self.distribution
        if isinstance(dist, DiscreteDistribution):
            return dist.expected_value(values or {k: float(i) for i, k in enumerate(dist.outcomes)})
        if isinstance(dist, GaussianDistribution):
            return dist.mean
        if isinstance(dist, BetaDistribution):
            return dist.mean
        if isinstance(dist, UniformDistribution):
            return dist.mean
        msg = f"Unsupported distribution type: {type(dist)}"
        raise TypeError(msg)
