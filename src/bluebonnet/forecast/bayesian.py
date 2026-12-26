"""Bayesian one-phase production forecasts with optional PyMC support."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import UnivariateSpline


def _times(values):
    times = np.asarray(values, dtype=float)
    if times.ndim != 1 or not times.size or not np.isfinite(times).all() or (times < 0).any():
        msg = "Expected a nonempty vector of finite, nonnegative times"
        raise ValueError(msg)
    return times


class BayesianForecasterOnePhase:
    """Fit cumulative production using the priors in bayesian_fitting.ipynb.

    Supply scaled times (strictly increasing from zero) and corresponding
    recovery factors at four or more points. The cubic interpolant holds
    recovery constant past the last point, so include the recovery plateau.
    Install bluebonnet[bayesian] to sample the model.
    """

    def __init__(self, time_scaled, recovery_factor):
        t = _times(time_scaled)
        rf = np.asarray(recovery_factor, dtype=float)
        if t.size < 4 or t[0] != 0 or (np.diff(t) <= 0).any():
            msg = "Provide at least four increasing scaled times from zero"
            raise ValueError(msg)
        if rf.shape != t.shape or not np.isfinite(rf).all():
            msg = "Provide one finite recovery factor per scaled time"
            raise ValueError(msg)
        self.rf_curve = UnivariateSpline(t, rf, s=0, ext="const")

    def fit(self, time_on_production, cum_production, **sample_kwargs):
        """Return PyMC inference data with M, tau, sigma and latent production Np.

        Pass sampler options such as draws, tune and random_seed to pm.sample.
        Use the same units as the notebook for time and production because
        the tau and sigma priors are scale dependent.
        """
        import pymc as pm  # noqa: PLC0415
        from pymc.distributions.dist_math import SplineWrapper  # noqa: PLC0415

        t = _times(time_on_production)
        y = np.asarray(cum_production, dtype=float)
        if y.shape != t.shape or not np.isfinite(y).all() or y[-1] <= 0:
            msg = "Provide finite cumulative data matching times and ending positive"
            raise ValueError(msg)
        with pm.Model():
            M = pm.LogNormal("M", mu=np.log(y[-1]), sigma=1)
            tau = pm.LogNormal("tau", mu=1, sigma=1)
            sigma = pm.HalfCauchy("sigma", beta=20)
            mean = pm.Deterministic("Np", M * SplineWrapper(self.rf_curve)(t / tau))
            pm.Normal("cum", mu=mean, sigma=sigma, observed=y)
            self.idata_ = pm.sample(return_inferencedata=True, **sample_kwargs)
        return self.idata_

    def forecast_cum(self, time_on_production, *, predictive=False, random_seed=None):
        """Return cumulative draws indexed by chain, draw and time.

        By default return latent curves. Set predictive=True to include
        independent Gaussian observation noise from each draw's sigma.
        """
        if not hasattr(self, "idata_"):
            msg = "Call fit before forecasting"
            raise RuntimeError(msg)
        t = _times(time_on_production)
        p = self.idata_.posterior
        scaled = t / p["tau"].values[..., None]
        mean = p["M"].values[..., None] * self.rf_curve(scaled)
        if predictive:
            return np.random.default_rng(random_seed).normal(mean, p["sigma"].values[..., None])
        return mean
