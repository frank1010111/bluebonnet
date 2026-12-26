"""Run the independent OPM Flow reference in a scratch directory."""

from __future__ import annotations

from pathlib import Path

import numpy as np

NX = 12
EDGES = np.linspace(0, 1, NX + 1) ** 1.5
BAR = 0.06894757293168
DARCY = 0.008527017
DAYS = np.geomspace(0.01, 100, 81)

DATA = Path(__file__).resolve().parents[1] / "data/pvt_multiphase_oil.csv"


def properties():
    data = np.genfromtxt(
        DATA, delimiter=",", names="index" + DATA.read_text().splitlines()[0], skip_header=1
    )
    data = data[(data["pressure"] >= 900) & (data["pressure"] <= 2100)]
    table = {key: data[key] for key in ("pressure", "Rs", "Bo", "Bg", "mu_o", "mu_g")}
    table["pressure"] *= BAR
    table["Rs"] /= 5.61458
    table.update(
        Bw=np.full(len(data), 1.036), mu_w=np.full(len(data), 0.384), Rv=np.zeros(len(data))
    )
    return table


def deck(steps):
    t = properties()
    pvto = ""
    pvdg = ""
    for i, p in enumerate(t["pressure"]):
        pvto += f"{t['Rs'][i]} {p} {t['Bo'][i]} {t['mu_o'][i]} {p + 100} {t['Bo'][i] * 0.99} {t['mu_o'][i] * 1.01} /\n"
        pvdg += f"{p} {t['Bg'][i]} {t['mu_g'][i]}\n"
    sat = np.linspace(0, 1, 101)
    kr = "\n".join(f"{x} {x * x} 0" for x in sat)
    kro = "\n".join(f"{x} {x * x} {x * x}" for x in sat)
    dx = 100 * np.diff(EDGES)
    rs = np.interp(2000 * BAR, t["pressure"], t["Rs"])
    # Flow truncates TSTEP to milliseconds. Round absolute times first to
    # avoid accumulated drift and guard against floating-point truncation.
    milliseconds = np.rint(np.r_[0, steps] * 86400000)
    increments = (np.diff(milliseconds) + 0.01) / 86400000
    return f"""RUNSPEC
METRIC
UNIFOUT
OIL
GAS
WATER
DISGAS
DIMENS
 {NX} 1 1 /
TABDIMS
 1 1 101 150 1 150 /
WELLDIMS
 1 1 1 1 /
GRID
DX
 {" ".join(map(str, dx))} /
DY
 {NX}*1 /
DZ
 {NX}*1 /
TOPS
 {NX}*1000 /
PORO
 {NX}*0.2 /
PERMX
 {NX}*1 /
PERMY
 {NX}*1 /
PERMZ
 {NX}*1 /
PROPS
DENSITY
 800 1000 0.8 /
PVTW
 100 1.036 0 0.384 0 /
PVTO
{pvto}/
PVDG
{pvdg}/
SWFN
{kr} /
SGFN
{kr} /
SOF3
{kro} /
SOLUTION
PRESSURE
 {NX}*{2000 * BAR} /
SWAT
 {NX}*0.2 /
SGAS
 {NX}*0.2 /
RS
 {NX}*{rs} /
SUMMARY
FOPT
FGPT
FWPT
SCHEDULE
WELSPECS
 'FRAC' 'FIELD' 1 1 1000.5 'OIL' /
/
COMPDAT
 'FRAC' 1 1 1 1 OPEN 1* {2 * DARCY / dx[0]} 0.1 /
/
WCONPROD
 'FRAC' OPEN BHP 5* {1000 * BAR} /
/
TSTEP
 {" ".join(map(str, increments))} /
END
"""


if __name__ == "__main__":
    import argparse

    from opm.simulators import BlackOilSimulator

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refined", action="store_true")
    refined = parser.parse_args().refined
    steps = np.geomspace(1e-4, 100, 1201) if refined else DAYS
    reports = np.arange(400, 1201, 10) if refined else np.arange(len(DAYS))
    np.testing.assert_allclose(steps[reports], DAYS)
    Path("CHECK.DATA").write_text(deck(steps))
    sim = BlackOilSimulator("CHECK.DATA")
    sim.step_init()
    rows = []
    for _ in steps:
        sim.step()
        rows.append([sim.get_fluidstate_variable(k).copy() for k in ("po", "Sg", "Sw", "Rs")])
    sim.step_cleanup()
    from resdata.summary import Summary

    summary = Summary("CHECK")
    np.testing.assert_allclose(summary.days, steps, rtol=1e-5, atol=1e-8)
    totals = [summary.numpy_vector(k) for k in ("FOPT", "FGPT", "FWPT")]
    states = np.array(rows)
    states[:, 0] /= 1e5
    names = [f"{key}_{i + 1}" for key in ("bar", "Sg", "Sw", "Rs") for i in range(NX)]
    np.savetxt(
        "refined.csv" if refined else "opm.csv",
        np.column_stack([steps, *totals, states.reshape(len(steps), -1)])[reports],
        delimiter=",",
        header="days,FOPT,FGPT,FWPT," + ",".join(names),
        comments="",
        fmt="%.11g",
    )
