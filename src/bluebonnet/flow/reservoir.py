"""reservoir: scaling solutions for hydrofractured wells.

This module calculates the scaling curves, using flow properties and finite
difference methods.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from numpy import ndarray
from scipy import integrate, interpolate, optimize, sparse

from bluebonnet.flow.flowproperties import FlowProperties, FlowPropertiesMultiPhase

_ATOL = 1e-12


@dataclass
class IdealReservoir:
    """
    Class for building scaling solutions of production from hydrofractured wells.

    This maintains simulation parameters and fluid properties.

    Parameters
    ----------
    nx : int
        number of spatial nodes
    pressure_fracface : float | NDArray
        drawdown pressure at x=0 (psi)
    pressure_initial : float
        reservoir pressure before production (psi)
    fluid : FlowProperties
        reservoir fluid PVT/flow properties
    """

    nx: int
    """number of spatial nodes"""
    pressure_fracface: float | npt.NDArray
    """drawdown pressure at :math:`x=0` (psi)"""
    pressure_initial: float
    """reservoir pressure before production (psi)"""
    fluid: FlowProperties | None = None
    """reservoir fluid PVT/flow properties"""

    def __post_init__(self):
        """Last initialization steps."""

    def simulate(self, time: ndarray):
        """
        Calculate simulation pressure over time.

        Parameters
        ----------
        time : ndarray
            times to solve for pressure
        """
        self.time = time
        x = np.linspace(0, 1, self.nx)
        dx_squared = (x[1] - x[0]) ** 2
        pseudopressure = np.empty((len(time), self.nx))
        pseudopressure[0, :] = 1.0
        for i in range(time.shape[0] - 1):
            b = pseudopressure[i]
            mesh_ratio = (time[i + 1] - time[i]) / dx_squared
            alpha_scaled = self.alpha_scaled(b)
            kt_h2 = mesh_ratio * alpha_scaled
            a_matrix = _build_matrix(kt_h2)
            pseudopressure[i + 1], _ = sparse.linalg.bicgstab(a_matrix, b, atol=_ATOL)
        self.pseudopressure = pseudopressure

    def recovery_factor(self, time: ndarray | None = None, density=False) -> ndarray:
        """Calculate recovery factor over time.

        If time has is not specified, requires that `simulate` has been run

        Parameters
        ----------
        time : ndarray, Optional
            times to calculate recovery factor at

        Returns
        -------
        recovery : ndarray
            recovery factor over time
        """
        if time is None:
            try:
                time = self.time
            except AttributeError as e:
                msg = "Need to run simulate before calculating recovery factor"
                raise RuntimeError(msg) from e
        h_inv = self.nx - 1.0
        if density:
            pseudopressure_to_mass = interpolate.interp1d(
                self.fluid.pvt_props["m-scaled"],
                self.fluid.pvt_props["density"],
                fill_value="extrapolate",
            )
            mass = pseudopressure_to_mass(self.pseudopressure)
            mass_over_time = np.sum(mass, 1)
            cumulative = 1.0 - mass_over_time / mass_over_time[0]
        else:
            pp = self.pseudopressure[:, :3]
            rate = (-pp[:, 2] + 4 * pp[:, 1] - 3 * pp[:, 0]) * h_inv * 0.5  # dp_dx
            cumulative = integrate.cumulative_trapezoid(rate, self.time, initial=0)
        self.recovery = cumulative * self.fvf_scale()
        return self.recovery

    def recovery_factor_interpolator(self) -> Callable:
        """Generate a function to get recovery factor from time.

        Requires that `recovery_factor` has been run

        Returns
        -------
        scipy interpolator object that takes in time and spits out recovery factor
        """
        try:
            time = self.time
        except AttributeError as e:
            msg = "Need to run simulate"
            raise RuntimeError(msg) from e
        try:
            recovery = self.recovery
        except AttributeError:
            recovery = self.recovery_factor(time)

        interpolator = interpolate.interp1d(
            time, recovery, bounds_error=False, fill_value=(0, recovery[-1])
        )
        return interpolator

    def alpha_scaled(self, pseudopressure: ndarray) -> ndarray:
        """Calculate scaled diffusivity."""
        return np.ones_like(pseudopressure)

    def fvf_scale(self) -> float:
        """Scaling for formation volume factor.

        Returns
        -------
        FVF : float
        """
        return 1 - self.pressure_fracface / self.pressure_initial


class SinglePhaseReservoir(IdealReservoir):
    """Single-phase real fluid reservoir."""

    def alpha_scaled(self, pseudopressure: ndarray) -> ndarray:
        """Calculate scaled diffusivity."""
        alpha = self.fluid.alpha
        return alpha(pseudopressure) / alpha(self.fluid.m_i)

    def fvf_scale(self) -> float:
        """Scaling for formation volume factor.

        Returns
        -------
        FVF : float
        """
        return 1

    def simulate(self, time: ndarray[float], pressure_fracface: ndarray[float] | None = None):
        """Calculate simulation pressure over time.

        Args
        ----
        time : ndarray
            times to solve for pressure
        pressure_fracface : Iterable[float] | None, optional
            pressure at frac-face over time. Defaults to None, which is no change

        Raises
        ------
        ValueError: wrong length changing pressure at frac-face
        """
        self.time = time
        dx_squared = (1 / self.nx) ** 2
        pseudopressure = np.empty((len(time), self.nx))
        if pressure_fracface is None:
            pressure_fracface = np.full(len(time), self.pressure_fracface)
        else:
            if len(pressure_fracface) != len(time):
                msg = (
                    "Pressure time series does not match time variable:"
                    f" {len(pressure_fracface)} versus {len(time)}"
                )
                raise ValueError(msg)
            self.pressure_fracface = pressure_fracface
        m_i = self.fluid.m_i
        m_f = self.fluid.m_scaled_func(pressure_fracface)
        pseudopressure_initial = np.full(self.nx, m_i)
        pseudopressure_initial[0] = m_f[0]
        pseudopressure[0, :] = pseudopressure_initial

        for i in range(len(time) - 1):
            mesh_ratio = (time[i + 1] - time[i]) / dx_squared
            b = np.minimum(pseudopressure[i].copy(), m_i)
            # Enforce the boundary condition at x=0
            b[0] = m_f[i] + self.alpha_scaled(m_f[i]) * m_f[i] * mesh_ratio
            try:
                alpha_scaled = self.alpha_scaled(b)
            except ValueError as e:
                msg = f"scaling failed where m_initial={m_i}  m_fracface={m_f}"
                raise ValueError(msg) from e
            kt_h2 = mesh_ratio * alpha_scaled
            a_matrix = _build_matrix(kt_h2)
            pseudopressure[i + 1], _ = sparse.linalg.bicgstab(a_matrix, b, atol=_ATOL)
        self.pseudopressure = pseudopressure


@dataclass
class TwoPhaseReservoir(SinglePhaseReservoir):
    """Oil-gas reservoir simulation.

    References
    ----------
    Ruiz Maraggi, L.M., Lake, L.W. and Walsh, M.P., 2020. "A Two-Phase Non-Linear One-
    Dimensional Flow Model for Reserves Estimation in Tight Oil and Gas
    Condensate Reservoirs Using Scaling Principles." In SPE Latin American and
    Caribbean Petroleum Engineering Conference. OnePetro.
    https://doi.org/10.2118/199032-MS
    """

    Sw_init: float = 0.0

    def simulate(self, time: ndarray):
        """Calculate simulation pressure over time.

        Parameters
        ----------
        time : ndarray
            times to solve for pressure
        """
        super().simulate(time)


@dataclass
class MultiPhaseReservoir(IdealReservoir):
    r"""Reservoir with three flowing phases and a producing fracture.

    A one-dimensional grid extends from the fracture at :math:`x=0` to
    a closed boundary at :math:`x=1`. Each cell starts at the same pressure
    and phase saturations. The solver advances pressure, gas saturation,
    and water saturation together. Oil fills the remaining pore space.

    Parameters
    ----------
    nx : int
        Number of finite-volume cells between the fracture and the closed end.
    pressure_fracface : float or ndarray
        Pressure at the fracture face, in the units of the PVT table.
        Supply a constant or one value per requested simulation time.
        Production requires a fracture pressure at or below the initial
        reservoir pressure and no flow from the fracture into the reservoir.
    pressure_initial : float
        Reservoir pressure before production. Both this pressure and the
        fracture pressures must lie within the PVT table.
    fluid : FlowPropertiesMultiPhase
        PVT data, relative permeability parameters, and standard densities
        required by :meth:`simulate`.
    So_init : float, optional
        Initial oil saturation. Defaults to 1.
    Sw_init : float, optional
        Initial water saturation. Defaults to 0.
    Sg_init : float, optional
        Initial free gas saturation. Defaults to 0. All three initial
        saturations must be nonnegative and sum to one.

    Attributes
    ----------
    time : ndarray of shape (nt,)
        Requested output times for the most recent simulation.
    edges : ndarray of shape (nx + 1,)
        Cell faces as fractions of the fracture-to-boundary distance.
    pressure : ndarray of shape (nt, nx)
        Cell pressures, ordered from the fracture to the closed end.
    saturations : structured ndarray of shape (nt, nx)
        Oil, free gas, and water fractions in fields ``So``, ``Sg``, and ``Sw``.
    inventory : ndarray of shape (nt, 3)
        Surface volumes of oil, gas, and water per total pore volume,
        averaged over the grid with weights proportional to cell width.
    step_sizes : ndarray
        Lengths of accepted internal steps, including both half steps
        for each accepted adaptive trial.
    recovery : ndarray of shape (nt,)
        Fraction of initial total mass produced at each output time.
    """

    fluid: FlowPropertiesMultiPhase | None = None
    So_init: float = 1.0
    """Initial oil saturation."""
    Sw_init: float = 0.0
    """Initial water saturation."""
    Sg_init: float = 0.0
    """Initial free gas saturation."""

    def simulate(
        self, time: ndarray, *, edges: ndarray | None = None, adaptive_tol: float | None = None
    ):
        r"""Solve the oil, gas, and water balances with backward Euler steps.

        Parameters
        ----------
        time : ndarray of shape (nt,)
            Finite, strictly increasing output times scaled as
            :math:`kt/(\phi d^2)`, where :math:`k` is absolute permeability,
            :math:`\phi` is porosity, and :math:`d` is the distance from the
            fracture to the closed boundary. Use units consistent with
            viscosity divided by pressure. The first time denotes the
            initial state. For a pressure schedule, interval ``i-1`` to ``i``
            uses ``pressure_fracface[i]`` throughout.
        edges : ndarray of shape (nx + 1,), optional
            Strictly increasing cell faces from 0 to 1. The default grid is
            uniform. Squaring uniform edges concentrates cells near the
            fracture, where pressure changes fastest at early times.
        adaptive_tol : float, optional
            Positive tolerance for the largest local difference between one
            full step and two half steps. Saturation differences are absolute.
            Pressure differences are divided by the maximum scheduled
            drawdown, or by one pressure unit at zero drawdown. By default
            the solver takes one step per output interval.

        Raises
        ------
        TypeError
            The reservoir lacks a :class:`FlowPropertiesMultiPhase` fluid.
        ValueError
            The grid, times, pressures, initial saturations, or tolerance
            are invalid.
        RuntimeError
            A fixed step fails to produce a physical solution, or adaptive
            retries cannot advance the solution within tolerance.

        Notes
        -----
        Each interior face uses the mobility of the higher-pressure cell.
        The fracture is half a cell width from the first center. Adaptive
        trials retry with shorter steps after a nonlinear failure or excessive
        local error. Only the requested output states are stored.

        Examples
        --------
        Resolve the early pressure front in a synthetic three-phase fluid
        and extract gas saturation in the first cell.

        >>> from bluebonnet.flow import RelPermParams
        >>> pvt = {
        ...     "pressure": [1, 2], "Bo": [1.1, 1], "Bg": [1, 0.5],
        ...     "Bw": [1.02, 1], "Rs": [0.1, 0.3], "Rv": [0.04, 0.02],
        ...     "mu_o": [2, 2], "mu_g": [0.5, 0.5], "mu_w": [1, 1],
        ... }
        >>> corey = RelPermParams(1, 1, 1, 0, 0, 0, 1, 1, 1)
        >>> densities = {"rho_o0": 8, "rho_g0": 1, "rho_w0": 10}
        >>> fluid = FlowPropertiesMultiPhase(pvt, corey, densities)
        >>> reservoir = MultiPhaseReservoir(
        ...     5, 1, 2, fluid, So_init=0.6, Sg_init=0.2, Sw_init=0.2
        ... )
        >>> times = np.array([0, 0.001, 0.01, 0.1])
        >>> edges = np.linspace(0, 1, reservoir.nx + 1) ** 2
        >>> reservoir.simulate(times, edges=edges, adaptive_tol=1e-3)
        >>> gas_near_fracture = reservoir.saturations["Sg"][:, 0]
        """
        time = np.asarray(time, dtype=float)
        if (
            time.ndim != 1
            or not time.size
            or not np.all(np.isfinite(time))
            or np.any(np.diff(time) <= 0)
            or self.nx < 1
        ):
            msg = "Require positive nx and finite, strictly increasing times"
            raise ValueError(msg)
        if not isinstance(self.fluid, FlowPropertiesMultiPhase):
            msg = "Three-phase simulation requires FlowPropertiesMultiPhase"
            raise TypeError(msg)
        face = np.broadcast_to(self.pressure_fracface, time.shape)
        low, high = self.fluid.pvt.x[[0, -1]]
        if not (
            low <= self.pressure_initial <= high
            and np.all((face >= low) & (face <= self.pressure_initial))
        ):
            msg = "Pressures must be in the PVT range with fracture pressure <= initial"
            raise ValueError(msg)
        initial = (self.So_init, self.Sg_init, self.Sw_init)
        if min(initial) < 0 or not np.isclose(sum(initial), 1, rtol=0, atol=1e-12):
            msg = "Initial saturations must be nonnegative and sum to one"
            raise ValueError(msg)

        if edges is None:
            edges = np.linspace(0, 1, self.nx + 1)
        edges = np.asarray(edges, dtype=float)
        if (
            edges.shape != (self.nx + 1,)
            or edges[0] != 0
            or edges[-1] != 1
            or not np.all(np.diff(edges) > 0)
        ):
            msg = "Expected nx+1 strictly increasing edges from 0 to 1"
            raise ValueError(msg)
        if adaptive_tol is not None and not (np.isfinite(adaptive_tol) and adaptive_tol > 0):
            msg = "adaptive_tol must be positive and finite"
            raise ValueError(msg)
        widths = np.diff(edges)
        sizes = []
        next_dt = np.inf
        drawdown = self.pressure_initial - face.min() or 1.0

        pressure = np.full((time.size, self.nx), self.pressure_initial, dtype=float)
        sat = np.empty(pressure.shape, dtype=[(name, float) for name in ("So", "Sg", "Sw")])
        sat[0] = initial
        inventory = np.empty((time.size, 3))
        storage, _ = self.fluid.components(pressure[0], sat[0])
        inventory[0] = widths @ storage
        for i, interval in enumerate(np.diff(time), 1):
            state = pressure[i - 1], sat[i - 1], storage
            if adaptive_tol is None:
                state = self._step(*state, face[i], interval, widths)
                sizes.append(interval)
            else:
                remaining = interval
                while remaining > 0:
                    dt = min(next_dt, remaining)
                    state, accepted_dt, next_dt = self._adaptive_step(
                        state, face[i], dt, widths, drawdown, adaptive_tol
                    )
                    if remaining - accepted_dt == remaining:
                        msg = "Adaptive time step is too small to advance the solution"
                        raise RuntimeError(msg)
                    sizes.extend((accepted_dt / 2, accepted_dt / 2))
                    remaining -= accepted_dt
            pressure[i], sat[i], storage = state
            inventory[i] = widths @ storage

        self.edges = edges.copy()
        self.step_sizes = np.asarray(sizes)
        self.time = time
        self.pressure = pressure
        self.saturations = sat
        self.inventory = inventory
        mass = inventory @ self.fluid.densities
        self.recovery = 1 - mass / mass[0]

    def _adaptive_step(self, state, face, dt, widths, drawdown, tol):
        """Advance a trial interval using step doubling.

        Each trial starts from the same pressure, saturations, and component
        storage. A failed nonlinear solve halves the trial interval. Otherwise,
        the local error estimate determines the next trial size.

        Returns
        -------
        state : tuple of ndarray
            Pressure, saturations, and storage after the two accepted half steps.
        dt : float
            Total scaled time covered by the accepted pair.
        next_dt : float
            Suggested trial length before clipping to the next output time.
        """
        for _ in range(30):
            try:
                coarse = self._step(*state, face, dt, widths)
                mid = self._step(*state, face, dt / 2, widths)
                fine = self._step(*mid, face, dt / 2, widths)
            except RuntimeError:
                dt *= 0.5
                continue
            error = np.max(np.abs(coarse[0] - fine[0])) / drawdown
            for name in fine[1].dtype.names:
                error = max(error, np.max(np.abs(coarse[1][name] - fine[1][name])))
            # Backward Euler local truncation error scales as dt squared.
            factor = 2.0 if error == 0 else np.clip(0.9 * np.sqrt(tol / error), 0.2, 2.0)
            if error <= tol:
                return fine, dt, dt * factor
            dt *= factor
        msg = f"Adaptive solver exhausted retries at dt={dt:g}"
        raise RuntimeError(msg)

    def _step(self, pressure, saturation, previous, face, dt, widths):
        """Advance all component balances by one implicit time step.

        Parameters
        ----------
        pressure, saturation : ndarray
            Cell pressures and structured phase fractions at the start of the step.
        previous : ndarray of shape (nx, 3)
            Oil, gas, and water storage per unit pore volume in each cell.
        face : float
            Fracture pressure held constant during this step.
        dt : float
            Scaled time increment.
        widths : ndarray of shape (nx,)
            Cell widths as fractions of the total flow distance.

        Returns
        -------
        tuple of ndarray
            Updated cell pressures, phase fractions, and component storage.

        Raises
        ------
        RuntimeError
            The component residual is too large or the resulting pressure
            or saturation lies outside its physical bounds.
        """
        scale = self.fluid.pvt.x[-1] - self.fluid.pvt.x[0]
        # Negative pressure keeps forward Jacobian probes inside the upper PVT bound.
        guess = np.column_stack((-pressure / scale, saturation["Sg"], saturation["Sw"]))
        sat = np.empty_like(saturation)
        weights = np.maximum(previous.max(axis=0), 1)

        distances = (widths[:-1] + widths[1:]) / 2

        def residual(state):
            p, sg, sw = state.reshape(-1, 3).T
            p = -p * scale
            sat["So"], sat["Sg"], sat["Sw"] = 1 - sg - sw, sg, sw
            storage, mobility = self.fluid.components(p, sat)
            # Positive flux points toward the fracture, half a cell from center.
            flux = np.zeros((self.nx + 1, 3))
            flux[0] = 2 * (p[0] - face) * mobility[0] / widths[0]
            dp = (np.diff(p) / distances)[:, None]
            flux[1:-1] = dp * np.where(dp >= 0, mobility[1:], mobility[:-1])
            balance = storage - previous - dt * np.diff(flux, axis=0) / widths[:, None]
            return (balance / weights).ravel()

        # Each equation depends only on three variables in each neighboring cell.
        result = optimize.root(residual, guess.ravel(), options={"band": (5, 5), "xtol": 1e-13})
        error = np.max(np.abs(residual(result.x)))
        p = -result.x[::3] * scale
        if (
            not error < 1e-9
            or min(sat[name].min() for name in sat.dtype.names) < -1e-12
            or p.min() < face - 1e-10 * scale
            or p.max() > self.pressure_initial + 1e-10 * scale
        ):
            msg = f"No physical three-phase solution for dt={dt} (residual {error:g})"
            raise RuntimeError(msg)
        for name in sat.dtype.names:
            sat[name] = np.maximum(sat[name], 0)
        storage, _ = self.fluid.components(p, sat)
        return p, sat, storage

    def recovery_factor(self, time: ndarray | None = None, density=False) -> ndarray:  # noqa: ARG002
        """Calculate cumulative recovery from the change in component inventories.

        Parameters
        ----------
        time : ndarray, optional
            Scaled times at which to return recovery. Values between output
            times are linearly interpolated. Values outside the simulation
            interval use the nearest endpoint. Defaults to all output times.
        density : bool, optional
            Accepted for compatibility with the other reservoir classes.
            Three-phase recovery always uses standard component densities.

        Returns
        -------
        ndarray
            Total mass produced divided by initial mass, including oil
            and gas transported in solution.

        Raises
        ------
        RuntimeError
            No simulation has been run.
        """
        if not hasattr(self, "recovery"):
            msg = "Need to run simulate before calculating recovery factor"
            raise RuntimeError(msg)
        return self.recovery if time is None else np.interp(time, self.time, self.recovery)


def _build_matrix(kt_h2: ndarray) -> sparse.spmatrix:
    r"""
    Set up A matrix for timestepping.

    Follows :math: `A x = b` -> :math: `x = A \ b`

    Parameters
    ----------
    kt_h2: ndarray
        diffusivity * dt / dx^2

    Returns
    -------
    a_matrix: sp.sparse.matrix
        The A matrix
    """
    diagonal_long = 1.0 + 2 * kt_h2
    # diagonal_long[0] = -1.0
    # diagonal_low = np.concatenate([[0], -kt_h2[2:-1], [-2 * kt_h2[-1]]])
    # diagonal_upper = np.concatenate([[0, -kt_h2[1]], -kt_h2[2:-1]])
    diagonal_long[-1] = 1.0 + kt_h2[-1]
    diagonal_low = -kt_h2[1:]
    diagonal_upper = -kt_h2[0:-1]
    a_matrix = sparse.diags(
        [diagonal_low, diagonal_long, diagonal_upper], [-1, 0, 1], format="csr"
    )
    return a_matrix
