"""Tests for verdict.core.uncertainty."""

import numpy as np
import pytest

from verdict.core.uncertainty import (
    BetaDistribution,
    DiscreteDistribution,
    GaussianDistribution,
    Uncertainty,
    UniformDistribution,
)


class TestDiscreteDistribution:
    def test_valid_probabilities(self) -> None:
        d = DiscreteDistribution(outcomes={"a": 0.6, "b": 0.4})
        assert d.outcomes["a"] == pytest.approx(0.6)

    def test_probabilities_must_sum_to_one(self) -> None:
        with pytest.raises(ValueError, match="sum to 1"):
            DiscreteDistribution(outcomes={"a": 0.5, "b": 0.3})

    def test_empty_outcomes(self) -> None:
        with pytest.raises(ValueError, match="At least one"):
            DiscreteDistribution(outcomes={})

    def test_sample(self) -> None:
        d = DiscreteDistribution(outcomes={"x": 1.0})
        assert d.sample() == "x"

    def test_entropy(self) -> None:
        d = DiscreteDistribution(outcomes={"a": 0.5, "b": 0.5})
        assert d.entropy() == pytest.approx(1.0)

    def test_expected_value(self) -> None:
        d = DiscreteDistribution(outcomes={"low": 0.3, "high": 0.7})
        ev = d.expected_value({"low": 10.0, "high": 100.0})
        assert ev == pytest.approx(73.0)


class TestGaussianDistribution:
    def test_sample_in_range(self) -> None:
        d = GaussianDistribution(mean=0.0, std=1.0)
        rng = np.random.default_rng(42)
        samples = [d.sample(rng) for _ in range(100)]
        assert -5 < min(samples) < 5

    def test_pdf_peak(self) -> None:
        d = GaussianDistribution(mean=5.0, std=1.0)
        assert d.pdf(5.0) > d.pdf(3.0)

    def test_cdf_bounds(self) -> None:
        d = GaussianDistribution(mean=0.0, std=1.0)
        assert d.cdf(-10) < 0.01
        assert d.cdf(10) > 0.99
        assert d.cdf(0.0) == pytest.approx(0.5)

    def test_interval(self) -> None:
        d = GaussianDistribution(mean=100, std=10)
        lo, hi = d.interval(0.95)
        assert lo < 100 < hi
        assert hi - lo > 30


class TestBetaDistribution:
    def test_mean(self) -> None:
        d = BetaDistribution(alpha=2, beta_param=5)
        assert d.mean == pytest.approx(2.0 / 7.0)

    def test_update(self) -> None:
        d = BetaDistribution(alpha=1, beta_param=1)
        posterior = d.update(successes=3, failures=2)
        assert posterior.alpha == 4
        assert posterior.beta_param == 3

    def test_sample_in_unit(self) -> None:
        d = BetaDistribution(alpha=2, beta_param=2)
        for _ in range(50):
            s = d.sample()
            assert 0 <= s <= 1


class TestUniformDistribution:
    def test_mean(self) -> None:
        d = UniformDistribution(low=0, high=10)
        assert d.mean == pytest.approx(5.0)

    def test_variance(self) -> None:
        d = UniformDistribution(low=0, high=12)
        assert d.variance == pytest.approx(12.0)

    def test_invalid_bounds(self) -> None:
        with pytest.raises(ValueError, match="high"):
            UniformDistribution(low=5, high=3)


class TestUncertainty:
    def test_sample_discrete(self) -> None:
        u = Uncertainty(
            name="weather",
            distribution=DiscreteDistribution(outcomes={"rain": 0.3, "sun": 0.7}),
        )
        result = u.sample()
        assert result in ("rain", "sun")

    def test_expected_value_gaussian(self) -> None:
        u = Uncertainty(
            name="temp",
            distribution=GaussianDistribution(mean=20.0, std=5.0),
        )
        assert u.expected_value() == pytest.approx(20.0)
