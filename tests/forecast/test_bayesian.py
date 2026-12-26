"""Exercise the PyMC production model."""

from __future__ import annotations

import numpy as np
import pytest

from bluebonnet.flow import IdealReservoir
from bluebonnet.forecast import BayesianForecasterOnePhase


def test_bayesian_forecast():
    pytest.importorskip("pymc")
    scaled = np.linspace(0, 12, 150)
    model = BayesianForecasterOnePhase(scaled, -np.expm1(-scaled))
    t = np.linspace(0.1, 8, 40)
    y = -300 * np.expm1(-t / 2) + np.random.default_rng(42).normal(0, 4, t.size)
    data = model.fit(
        t,
        y,
        draws=100,
        tune=200,
        chains=1,
        nuts={"step_scale": 0.01},
        random_seed=42,
        progressbar=False,
    )
    np.testing.assert_allclose(model.forecast_cum(t), data.posterior["Np"])
    future = model.forecast_cum([10, 12])
    assert future.shape == (1, 100, 2)
    np.testing.assert_allclose(np.median(future, axis=(0, 1)), 300, rtol=0.05)
    noisy = model.forecast_cum([10, 12], predictive=True, random_seed=42)
    assert not np.allclose(noisy, future)


def test_unfitted():
    model = BayesianForecasterOnePhase([0, 1, 2, 3], [0, 0.4, 0.6, 0.7])
    with pytest.raises(RuntimeError, match="fit"):
        model.forecast_cum([1])


@pytest.fixture(scope="module")
def reservoir_fit():
    """Fit once across chains, reserving the last two time units for forecasts."""
    pytest.importorskip("pymc")
    scaled = np.linspace(0, 6, 601)
    reservoir = IdealReservoir(50, 1000, 9000)
    reservoir.simulate(scaled)
    recovery = reservoir.recovery_factor()
    model = BayesianForecasterOnePhase(scaled, recovery)
    # M = 300, tau = 2. Use simulation outputs directly as ground truth.
    t = 2 * scaled[2:201:2]
    truth = 300 * recovery[2:201:2]
    observed = truth + np.random.default_rng(42).normal(0, 5, len(t))
    model.fit(
        t[:50],
        observed[:50],
        draws=500,
        tune=500,
        chains=2,
        cores=1,
        nuts={"step_scale": 0.01},
        random_seed=42,
        progressbar=False,
    )
    return model, t[50:], truth[50:]


@pytest.mark.parametrize(("parameter", "expected"), [("M", 300), ("tau", 2)])
def test_parameter_recovery(reservoir_fit, parameter, expected):
    model, _, _ = reservoir_fit
    draws = model.idata_.posterior[parameter].values
    low, median, high = np.quantile(draws, [0.025, 0.5, 0.975])
    assert median == pytest.approx(expected, rel=0.05)
    assert low < expected < high


def test_convergence(reservoir_fit):
    az = pytest.importorskip("arviz")

    model, _, _ = reservoir_fit
    data = model.idata_
    params = data.posterior[["M", "tau", "sigma"]]
    assert not data.sample_stats["diverging"].any()
    assert (az.rhat(params).to_dataarray() < 1.05).all()
    for method in ("bulk", "tail"):
        assert (az.ess(params, method=method).to_dataarray() > 100).all()


def test_reservoir_forecast_coverage(reservoir_fit):
    model, t, truth = reservoir_fit
    draws = model.forecast_cum(t)
    low, median, high = np.quantile(draws, [0.025, 0.5, 0.975], axis=(0, 1))
    np.testing.assert_allclose(median, truth, rtol=0.03)
    assert np.mean((low <= truth) & (truth <= high)) >= 0.9
