"""Compare the graded-grid black-oil solution to OPM Flow 2026.10."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from opm_case import BAR, DARCY, DAYS, EDGES, NX, properties

from bluebonnet.flow import FlowPropertiesMultiPhase, MultiPhaseReservoir, RelPermParams


@pytest.mark.parametrize(
    ("filename", "tol", "limits", "opm_pct", "bluebonnet_pct"),
    [
        ("opm.csv", None, (0.01, 3e-5, 1e-5, 0.01, [3e-5, 0.1, 3e-5], 1e-5), 8.648, 8.648),
        ("refined.csv", 1e-5, (0.07, 1e-4, 1e-5, 0.06, [3e-4, 1.2, 4e-5], 1e-4), 8.754, 8.761),
    ],
    ids=["matched-steps", "adaptive-steps"],
)
def test_opm_flow(filename, tol, limits, opm_pct, bluebonnet_pct):
    """Check all cell states and cumulative surface production at each report."""
    ref = np.loadtxt(Path(__file__).with_name(filename), delimiter=",", skiprows=1)
    np.testing.assert_allclose(ref[:, 0], DAYS)
    table = properties()
    fluid = FlowPropertiesMultiPhase(
        table,
        RelPermParams(2, 2, 2, 0, 0, 0, 1, 1, 1),
        {"rho_o0": 800, "rho_w0": 1000, "rho_g0": 0.8},
    )
    model = MultiPhaseReservoir(
        NX, 1000 * BAR, 2000 * BAR, fluid, So_init=0.6, Sw_init=0.2, Sg_init=0.2
    )
    # Scale days for permeability 1 mD, length 100 m.
    model.simulate(np.r_[0, DAYS] * DARCY / (0.2 * 100**2), edges=EDGES, adaptive_tol=tol)
    pressure, sg, sw, rs = np.split(ref[:, 4:], 4, axis=1)
    produced = (model.inventory[0] - model.inventory[1:]) * 20
    recovery = ref[:, 1:4] @ fluid.densities / (20 * (model.inventory[0] @ fluid.densities))
    p_tol, sg_tol, sw_tol, rs_tol, volume_tol, mass_tol = limits
    assert np.max(abs(pressure - model.pressure[1:])) < p_tol
    assert np.max(abs(sg - model.saturations["Sg"][1:])) < sg_tol
    assert np.max(abs(sw - model.saturations["Sw"][1:])) < sw_tol
    assert np.max(abs(np.interp(model.pressure[1:], table["pressure"], table["Rs"]) - rs)) < rs_tol
    assert np.all(np.max(abs(produced - ref[:, 1:4]), axis=0) < volume_tol)
    assert np.max(abs(recovery - model.recovery[1:])) < mass_tol

    # Pin the published 100-day percentages to half the last reported digit.
    assert model.time[-1] == pytest.approx(100 * DARCY / (0.2 * 100**2))
    assert 100 * recovery[-1] == pytest.approx(opm_pct, abs=0.0005)
    assert 100 * model.recovery_factor()[-1] == pytest.approx(bluebonnet_pct, abs=0.0005)
