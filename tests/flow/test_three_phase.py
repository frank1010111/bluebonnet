"""Three-phase component balance tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bluebonnet.flow import FlowPropertiesMultiPhase, MultiPhaseReservoir, RelPermParams


@pytest.fixture
def reservoir():
    """A compressible mixture with dissolved gas and vaporized oil."""
    table = {
        "pressure": [1, 2],
        "Bo": [1.1, 1],
        "Bg": [1, 0.5],
        "Bw": [1.02, 1],
        "Rs": [0.1, 0.3],
        "Rv": [0.04, 0.02],
        "mu_o": [2, 2],
        "mu_g": [0.5, 0.5],
        "mu_w": [1, 1],
    }
    fluid = FlowPropertiesMultiPhase(
        table,
        RelPermParams(1, 1, 1, 0, 0, 0, 1, 1, 1),
        {"rho_o0": 8, "rho_g0": 1, "rho_w0": 10},
    )
    return MultiPhaseReservoir(5, 1, 2, fluid, So_init=0.6, Sg_init=0.2, Sw_init=0.2)


def test_drawdown(reservoir):
    """Internal fluxes cancel, leaving only the producing boundary."""
    time = np.array([0, 0.001, 0.01, 0.1])
    reservoir.simulate(time)
    sat = reservoir.saturations
    np.testing.assert_allclose(sat["So"] + sat["Sg"] + sat["Sw"], 1)
    for name in sat.dtype.names:
        assert np.all(sat[name] >= 0)
        assert not np.allclose(sat[name][0], sat[name][-1])
    assert np.all(np.diff(reservoir.pressure[-1]) > 0)
    np.testing.assert_allclose(reservoir.inventory[0], [0.608, 0.58, 0.2])
    dp = reservoir.pressure[1:, 0] - 1
    oil = sat["So"][1:, 0] / (2 * (1.1 - 0.1 * dp))
    gas = sat["Sg"][1:, 0] / (0.5 * (1 - 0.5 * dp))
    water = sat["Sw"][1:, 0] / (1.02 - 0.02 * dp)
    mobility = np.column_stack(
        (oil + (0.04 - 0.02 * dp) * gas, gas + (0.1 + 0.2 * dp) * oil, water)
    )
    produced = (2 * reservoir.nx * dp * np.diff(time))[:, None] * mobility
    np.testing.assert_allclose(-np.diff(reservoir.inventory, axis=0), produced, atol=1e-10)
    assert np.all(np.diff(reservoir.recovery_factor()) > 0)


def test_delayed_drawdown(reservoir):
    reservoir.pressure_fracface = [2, 2, 1]
    reservoir.simulate([0, 0.01, 0.02])
    np.testing.assert_allclose(reservoir.pressure[:2], 2)
    np.testing.assert_allclose(reservoir.recovery_factor()[:2], 0, atol=1e-14)
    assert reservoir.recovery_factor()[-1] > 0


def test_invalid_saturations(reservoir):
    reservoir.Sw_init = 0.5
    with pytest.raises(ValueError, match="saturations"):
        reservoir.simulate([0, 1])


def test_oil_table():
    """Exercise nonlinear relative permeability across a wide pressure range."""
    pvt = pd.read_csv("tests/data/pvt_multiphase_oil.csv")
    pvt["Rs"] /= 5.61458  # scf/STB to scf per stock-tank cubic foot
    fluid = FlowPropertiesMultiPhase(
        pvt,
        RelPermParams(2, 2, 2, 0.1, 0.1, 0.05, 1, 1, 1),
        {"rho_o0": 50, "rho_g0": 0.05, "rho_w0": 62},
    )
    model = MultiPhaseReservoir(20, 1000, 3000, fluid, So_init=0.6, Sw_init=0.2, Sg_init=0.2)
    model.simulate(np.r_[0, np.geomspace(1e-9, 1e-4, 30)])
    assert model.saturations["Sg"][-1, 0] > model.Sg_init
    assert model.saturations["Sw"][-1, 0] < model.Sw_init
    assert np.all(np.diff(model.inventory, axis=0) <= 0)


def test_adaptive_oil_diffusion():
    """Unit mobility and storage derivative give the heat equation."""
    p = np.linspace(1, 2, 4097)
    one = np.ones_like(p)
    table = {
        "pressure": p,
        "Bo": 1 / p,
        "mu_o": p,
        "Bg": one,
        "Bw": one,
        "mu_g": one,
        "mu_w": one,
        "Rs": 0 * one,
        "Rv": 0 * one,
    }
    fluid = FlowPropertiesMultiPhase(
        table, RelPermParams(1, 1, 1, 0, 0, 0, 1, 1, 1), {"rho_o0": 1, "rho_g0": 1, "rho_w0": 1}
    )
    model = MultiPhaseReservoir(24, 1, 2, fluid)
    times = np.array([0, 0.001, 0.01, 0.1])
    edges = np.linspace(0, 1, 25) ** 2
    model.simulate(times, edges=edges, adaptive_tol=0.001)
    modes = (np.arange(100) + 0.5) * np.pi
    exact = 0.5 - np.exp(-times[1:, None] * modes**2) @ (1 / modes**2)
    np.testing.assert_allclose(model.recovery_factor()[1:], exact, rtol=0.03)
    np.testing.assert_array_equal(model.saturations["So"], 1)
    np.testing.assert_allclose(model.inventory[:, 0], model.pressure @ np.diff(edges), rtol=1e-7)
    assert model.step_sizes[0] < model.step_sizes[-1]
    for t in times[1:]:
        assert np.any(np.isclose(model.step_sizes.cumsum(), t))


def test_nonuniform_balance(reservoir):
    """The well flux uses the distance to the first center."""
    edges = np.linspace(0, 1, reservoir.nx + 1) ** 2
    dt = 0.001
    reservoir.simulate([0, dt], edges=edges)
    storage, mobility = reservoir.fluid.components(
        reservoir.pressure[-1], reservoir.saturations[-1]
    )
    np.testing.assert_allclose(reservoir.inventory[-1], np.diff(edges) @ storage)
    produced = dt * mobility[0] * (reservoir.pressure[-1, 0] - 1) / (edges[1] / 2)
    np.testing.assert_allclose(reservoir.inventory[0] - reservoir.inventory[-1], produced)


def test_bad_controls(reservoir):
    with pytest.raises(ValueError, match="edges"):
        reservoir.simulate([0, 1], edges=[0, 0.2, 0.2, 0.5, 0.7, 1])
    with pytest.raises(ValueError, match="adaptive_tol"):
        reservoir.simulate([0, 1], adaptive_tol=0)
