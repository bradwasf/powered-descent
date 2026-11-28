from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np
from numpy.typing import NDArray

from pdg import quat
from pdg.params import IM, IQ, IR, IV, NU, NX, Vehicle
from pdg.scvx import Trajectory

Array = NDArray[np.floating]

_GOLDEN = 0.5 * (np.sqrt(5.0) - 1.0)


@dataclass(frozen=True)
class LcvxSolution:
    t: Array
    r: Array
    v: Array
    m: Array
    T: Array
    gamma: Array
    n_solves: int

    @property
    def tf(self) -> float:
        return float(self.t[-1])

    @property
    def fuel(self) -> float:
        return float(self.m[0] - self.m[-1])

    @property
    def gap(self) -> Array:
        return (self.gamma - np.linalg.norm(self.T, axis=1)) / self.gamma

    @property
    def tightness(self) -> float:
        return float(np.max(self.gap))


class LcvxSolver:
    def __init__(
        self,
        vehicle: Vehicle,
        K: int = 30,
        pointing_max: float | None = None,
        solver: str = "CLARABEL",
    ) -> None:
        self.vehicle = vehicle
        self.units = vehicle.units
        self.K = K
        self.solver = solver
        p = vehicle.model(self.units)
        self._p = p
        self.pointing_max = (
            vehicle.tilt_max + vehicle.gimbal_max if pointing_max is None else pointing_max
        )

        r = cp.Variable((K, 3))
        v = cp.Variable((K, 3))
        w = cp.Variable(K)
        u = cp.Variable((K, 3))
        s = cp.Variable(K)

        dt = cp.Parameter(nonneg=True)
        dt2 = cp.Parameter(nonneg=True)
        z0 = cp.Parameter(K)
        mu1 = cp.Parameter(K, nonneg=True)
        mu2 = cp.Parameter(K, nonneg=True)
        w_max = cp.Parameter(K, nonneg=True)
        r0 = cp.Parameter(3)
        v0 = cp.Parameter(3)
        z_init = cp.Parameter()

        z = w + z0
        g = p.g
        cons = [r[0] == r0, v[0] == v0, z[0] == z_init]
        cons += [
            v[1:] == v[:-1] + 0.5 * dt * (u[:-1] + u[1:]) + cp.reshape(dt * g, (1, 3), order="C"),
            r[1:]
            == r[:-1]
            + dt * v[:-1]
            + dt2 * (u[:-1] / 3.0 + u[1:] / 6.0)
            + cp.reshape(0.5 * dt2 * g, (1, 3), order="C"),
            z[1:] == z[:-1] - 0.5 * p.alpha * dt * (s[:-1] + s[1:]),
        ]
        cons += [
            cp.norm(u, 2, axis=1) <= s,
            u[:, 2] >= np.cos(self.pointing_max) * s,
            cp.multiply(mu1, 1.0 - w + 0.5 * cp.square(w)) <= s,
            s <= cp.multiply(mu2, 1.0 - w),
            w >= 0.0,
            w <= w_max,
            cp.norm(r[1:, 0:2], 2, axis=1) <= r[1:, 2] / p.tan_glide,
            r[K - 1] == np.array([0.0, 0.0, p.h_gate]),
            v[K - 1] == np.array([0.0, 0.0, -p.v_touchdown]),
            u[K - 1] == -g,
            z[K - 1] >= np.log(p.m_dry),
        ]
        self._prob = cp.Problem(cp.Maximize(z[K - 1]), cons)
        assert self._prob.is_dcp(dpp=True)
        self._var = {"r": r, "v": v, "w": w, "u": u, "s": s}
        self._par = {
            "dt": dt,
            "dt2": dt2,
            "z0": z0,
            "mu1": mu1,
            "mu2": mu2,
            "w_max": w_max,
            "r0": r0,
            "v0": v0,
            "z_init": z_init,
        }
        self._n_solves = 0

    def _solve_fixed_tf(self, tf: float) -> float:
        K, p, par = self.K, self._p, self._par
        t = np.linspace(0.0, tf, K)
        m0 = float(np.exp(par["z_init"].value))
        m_fast = m0 - p.alpha * p.T_max * t
        if m_fast[-1] <= 0.0:
            return np.inf
        z0 = np.log(m_fast)
        par["dt"].value = tf / (K - 1)
        par["dt2"].value = (tf / (K - 1)) ** 2
        par["z0"].value = z0
        t_min = np.full(K, p.T_min)
        t_min[-1] = self.vehicle.throttle_engine[0] * self.vehicle.thrust_max / self.units.force
        par["mu1"].value = t_min * np.exp(-z0)
        par["mu2"].value = p.T_max * np.exp(-z0)
        par["w_max"].value = np.log(m0 - p.alpha * p.T_min * t) - z0
        self._n_solves += 1
        try:
            self._prob.solve(solver=self.solver, warm_start=False)
        except cp.SolverError:
            return np.inf
        if self._prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            return np.inf
        return m0 - float(np.exp(self._prob.value))

    def _set_initial(self, x0_si: Array) -> None:
        units, par = self.units, self._par
        par["r0"].value = x0_si[IR] / units.length
        par["v0"].value = x0_si[IV] / units.speed
        par["z_init"].value = np.log(x0_si[IM] / units.mass)

    def fuel_curve(self, x0_si: Array, tf: Array) -> Array:
        self._set_initial(x0_si)
        return np.array([self._solve_fixed_tf(t / self.units.time) for t in tf]) * self.units.mass

    def solve(
        self, x0_si: Array, tf_range: tuple[float, float] = (5.0, 80.0), tol: float = 0.02
    ) -> LcvxSolution | None:
        units, par = self.units, self._par
        self._set_initial(x0_si)
        self._n_solves = 0

        grid = np.linspace(tf_range[0], tf_range[1], 16) / units.time
        fuel = np.array([self._solve_fixed_tf(tf) for tf in grid])
        if not np.isfinite(fuel).any():
            return None
        i = int(np.argmin(fuel))
        lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
        a, b = hi - _GOLDEN * (hi - lo), lo + _GOLDEN * (hi - lo)
        fa, fb = self._solve_fixed_tf(a), self._solve_fixed_tf(b)
        while (hi - lo) * units.time > tol:
            if fa <= fb:
                hi, b, fb = b, a, fa
                a = hi - _GOLDEN * (hi - lo)
                fa = self._solve_fixed_tf(a)
            else:
                lo, a, fa = a, b, fb
                b = lo + _GOLDEN * (hi - lo)
                fb = self._solve_fixed_tf(b)
        tf = a if fa <= fb else b
        if not np.isfinite(self._solve_fixed_tf(tf)):
            return None

        var = self._var
        m = np.exp(var["w"].value + par["z0"].value)
        return LcvxSolution(
            t=np.linspace(0.0, tf * units.time, self.K),
            r=var["r"].value * units.length,
            v=var["v"].value * units.speed,
            m=m * units.mass,
            T=var["u"].value * m[:, None] * units.force,
            gamma=var["s"].value * m * units.force,
            n_solves=self._n_solves,
        )


def warm_start(sol: LcvxSolution, x0_si: Array, vehicle: Vehicle) -> Trajectory:
    K = len(sol.t)
    X = np.zeros((K, NX))
    X[:, IM] = sol.m
    X[:, IR] = sol.r
    X[:, IV] = sol.v
    thrust = np.linalg.norm(sol.T, axis=1)
    max_tilt = 0.95 * vehicle.tilt_max
    for k in range(K):
        d = sol.T[k] / thrust[k]
        tilt = np.arccos(np.clip(d[2], -1.0, 1.0))
        if tilt > max_tilt:
            horiz = d[0:2] / np.linalg.norm(d[0:2])
            d = np.array([*(np.sin(max_tilt) * horiz), np.cos(max_tilt)])
        X[k, IQ] = quat.from_body_z(d)
    X[0] = x0_si
    U = np.zeros((K, NU))
    U[:, 2] = thrust
    return Trajectory(t=sol.t.copy(), X=X, U=U)
