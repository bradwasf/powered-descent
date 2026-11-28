from __future__ import annotations

import time
from dataclasses import dataclass, field

import cvxpy as cp
import numpy as np
from numpy.typing import NDArray

from pdg import quat
from pdg.discretize import Discretization, discretize
from pdg.params import IM, IQ, IR, IV, IW, NU, NX, Model, Vehicle

Array = NDArray[np.floating]


@dataclass(frozen=True)
class SCvxConfig:
    K: int = 30
    n_sub: int = 10
    w_vc: float = 1e4
    w_soft: float = 0.05
    w_thrust: float = 0.05
    ds_max: float = 0.15
    w_tr: float = 1e-3
    w_tau: float = 0.1
    w_gimbal: float = 1.0
    eps_vc: float = 1e-6
    eps_tr: float = 2e-3
    max_iter: int = 30
    tf_bounds: tuple[float, float] = (2.0, 120.0)
    solver: str = "CLARABEL"


@dataclass(frozen=True)
class Trajectory:
    t: Array
    X: Array
    U: Array

    @property
    def tf(self) -> float:
        return float(self.t[-1])

    @property
    def fuel(self) -> float:
        return float(self.X[0, IM] - self.X[-1, IM])

    def control(self, t: float | Array) -> Array:
        tq = np.clip(t, self.t[0], self.t[-1])
        return np.stack([np.interp(tq, self.t, self.U[:, j]) for j in range(NU)], axis=-1)


@dataclass(frozen=True)
class IterationLog:
    iteration: int
    virtual_control: float
    path_slack: float
    thrust_over: float
    step_state: float
    step_sigma: float
    step_control: float
    fuel: float
    tf: float
    defect: float
    cost: float
    t_discretize: float
    t_solve: float
    t_solver: float
    status: str


@dataclass
class SCvxResult:
    trajectory: Trajectory
    converged: bool
    history: list[IterationLog] = field(default_factory=list)
    final_defect: float = np.nan
    solve_time: float = 0.0

    @property
    def iterations(self) -> int:
        return len(self.history)


class SCvxSolver:
    def __init__(self, vehicle: Vehicle, config: SCvxConfig | None = None) -> None:
        self.vehicle = vehicle
        self.cfg = config or SCvxConfig()
        self.units = vehicle.units
        self.model: Model = vehicle.model(self.units)
        p = self.model

        self.Sx = np.ones(NX)
        self.Sx[IM] = p.m_wet
        self.Sx[IW] = p.w_max
        self.Su = np.array([p.T_max, p.T_max, p.T_max, p.tau_max])
        self.Ss = 20.0 / self.units.time
        self._build()

    def _build(self) -> None:
        K, p, cfg = self.cfg.K, self.model, self.cfg
        Sx, Su, Ss = self.Sx, self.Su, self.Ss

        Xh = cp.Variable((K, NX))
        Uh = cp.Variable((K, NU))
        sh = cp.Variable()
        nu = cp.Variable((K - 1, NX))
        nu_s = cp.Variable(K - 1, nonneg=True)
        slack = cp.Variable((K - 1, 3), nonneg=True)
        over = cp.Variable(K, nonneg=True)

        A = cp.Parameter(((K - 1) * NX, NX))
        Bm = cp.Parameter(((K - 1) * NX, NU))
        Bp = cp.Parameter(((K - 1) * NX, NU))
        S = cp.Parameter((K - 1, NX))
        z = cp.Parameter((K - 1, NX))
        Xref = cp.Parameter((K, NX))
        Uref = cp.Parameter((K, NU))
        sref = cp.Parameter()
        Tdir = cp.Parameter((K, 3))
        x0 = cp.Parameter(NX)

        X = cp.multiply(Xh, Sx[None, :])
        U = cp.multiply(Uh, Su[None, :])
        T = U[:, 0:3]

        cons = [Xh[0] == x0]
        for k in range(K - 1):
            rows = slice(k * NX, (k + 1) * NX)
            cons.append(
                Xh[k + 1]
                == A[rows] @ Xh[k]
                + Bm[rows] @ Uh[k]
                + Bp[rows] @ Uh[k + 1]
                + S[k] * sh
                + z[k]
                + nu[k]
            )

        cons += [
            X[K - 1, IR] == np.array([0.0, 0.0, p.h_gate]),
            X[K - 1, IV] == np.array([0.0, 0.0, -p.v_touchdown]),
            X[K - 1, 8:10] == 0,
            X[K - 1, IW] == 0,
            U[K - 1, 0:2] == 0,
            U[K - 1, 2] == float(np.linalg.norm(p.g)) * X[K - 1, IM],
        ]

        cons += [
            X[1:, IM] >= p.m_dry,
            cp.norm(X[1:, 1:3], 2, axis=1) <= X[1:, 3] / p.tan_glide + slack[:, 0],
            cp.norm(X[1:, 8:10], 2, axis=1) <= p.sin_half_tilt * (1.0 + slack[:, 1]),
            cp.norm(Xh[1:, IW], 2, axis=1) <= 1.0 + slack[:, 2],
        ]

        thrust = cp.norm(T, 2, axis=1)
        cons += [
            thrust <= p.T_max + p.T_hard * over,
            thrust <= p.T_hard,
            p.cos_gimbal * thrust <= T[:, 2],
            p.T_min - cp.sum(cp.multiply(Tdir[:-1], T[:-1]), axis=1) <= nu_s,
            cp.abs(Uh[:, 3]) <= 1.0,
            sh >= cfg.tf_bounds[0] / self.units.time / Ss,
            sh <= cfg.tf_bounds[1] / self.units.time / Ss,
            cp.abs(sh - sref) <= cfg.ds_max * sref,
        ]

        fuel = -Xh[K - 1, IM]
        regularization = (
            cfg.w_tau * cp.sum(cp.abs(Uh[:, 3])) + cfg.w_gimbal * cp.sum_squares(Uh[:, 0:2])
        ) / K
        virtual = (
            cfg.w_vc * (cp.sum(cp.abs(nu)) + cp.sum(nu_s))
            + cfg.w_soft * cp.sum(slack)
            + cfg.w_thrust * cp.sum(over)
        )
        trust = cfg.w_tr * (
            cp.sum_squares(Xh - Xref) + cp.sum_squares(Uh - Uref) + cp.square(sh - sref)
        )
        self._prob = cp.Problem(cp.Minimize(fuel + regularization + virtual + trust), cons)
        assert self._prob.is_dcp(dpp=True)
        self._var = {
            "X": Xh,
            "U": Uh,
            "s": sh,
            "nu": nu,
            "nu_s": nu_s,
            "slack": slack,
            "over": over,
        }
        self._par = {
            "A": A,
            "Bm": Bm,
            "Bp": Bp,
            "S": S,
            "z": z,
            "Xref": Xref,
            "Uref": Uref,
            "sref": sref,
            "Tdir": Tdir,
            "x0": x0,
        }

    def _set_linearization(self, d: Discretization, X: Array, U: Array, sigma: float) -> None:
        K, Sx, Su, Ss, par = self.cfg.K, self.Sx, self.Su, self.Ss, self._par
        par["A"].value = (d.A * (Sx[None, None, :] / Sx[None, :, None])).reshape((K - 1) * NX, NX)
        par["Bm"].value = (d.Bm * (Su[None, None, :] / Sx[None, :, None])).reshape((K - 1) * NX, NU)
        par["Bp"].value = (d.Bp * (Su[None, None, :] / Sx[None, :, None])).reshape((K - 1) * NX, NU)
        par["S"].value = d.S * (Ss / Sx)
        par["z"].value = d.z / Sx
        par["Xref"].value = X / Sx
        par["Uref"].value = U / Su
        par["sref"].value = sigma / Ss
        T = U[:, 0:3]
        par["Tdir"].value = T / np.linalg.norm(T, axis=1, keepdims=True)

    def straight_line_guess(self, x0: Array, tf: float) -> tuple[Array, Array, float]:
        K, p = self.cfg.K, self.model
        s = np.linspace(0.0, 1.0, K)
        sigma = tf / self.units.time
        X = np.zeros((K, NX))
        m_f = max(p.m_dry, x0[IM] - p.alpha * 0.5 * (p.T_min + p.T_max) * sigma)
        X[:, IM] = (1 - s) * x0[IM] + s * m_f
        X[:, IR] = np.outer(1 - s, x0[IR]) + np.outer(s, [0.0, 0.0, p.h_gate])
        X[:, IV] = np.outer(1 - s, x0[IV]) + np.outer(s, [0.0, 0.0, -p.v_touchdown])
        X[:, IQ] = quat.slerp(x0[IQ], quat.IDENTITY, s)
        U = np.zeros((K, NU))
        U[:, 2] = np.clip(X[:, IM] * np.linalg.norm(p.g), p.T_min, p.T_max)
        return X, U, sigma

    def solve(
        self,
        x0_si: Array,
        guess: Trajectory | None = None,
        tf_guess: float | None = None,
        max_iter: int | None = None,
    ) -> SCvxResult:
        cfg, units, p = self.cfg, self.units, self.model
        t_start = time.perf_counter()
        x0 = np.asarray(x0_si, dtype=float) / units.state

        if guess is not None:
            X = guess.X / units.state
            U = guess.U / units.control
            sigma = guess.tf / units.time
            X[0] = x0
        else:
            tf0 = tf_guess if tf_guess is not None else default_tf_guess(x0_si, self.vehicle)
            X, U, sigma = self.straight_line_guess(x0, tf0)

        par, var = self._par, self._var
        par["x0"].value = x0 / self.Sx

        history: list[IterationLog] = []
        converged = False
        for it in range(max_iter or cfg.max_iter):
            t0 = time.perf_counter()
            disc = discretize(X, U, sigma, p, cfg.n_sub)
            self._set_linearization(disc, X, U, sigma)
            t1 = time.perf_counter()
            try:
                self._prob.solve(solver=cfg.solver, warm_start=False)
                status = self._prob.status
            except cp.SolverError:
                status = "solver_error"
            t2 = time.perf_counter()
            if status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                history.append(
                    IterationLog(
                        it,
                        np.inf,
                        np.inf,
                        np.inf,
                        np.inf,
                        np.inf,
                        np.inf,
                        np.nan,
                        sigma * units.time,
                        float(np.abs(disc.defect / self.Sx).max()),
                        np.inf,
                        t1 - t0,
                        t2 - t1,
                        0.0,
                        status,
                    )
                )
                break

            Xh, Uh, sh = var["X"].value, var["U"].value, float(var["s"].value)
            vc = float(np.abs(var["nu"].value).sum() + var["nu_s"].value.sum())
            step_x = float(np.abs(Xh - X / self.Sx).max())
            step_u = float(np.abs(Uh - U / self.Su).max())
            step_s = abs(sh - sigma / self.Ss)
            X, U, sigma = Xh * self.Sx, Uh * self.Su, sh * self.Ss
            stats = self._prob.solver_stats
            history.append(
                IterationLog(
                    iteration=it,
                    virtual_control=vc,
                    path_slack=float(var["slack"].value.max()),
                    thrust_over=float(var["over"].value.max()),
                    step_state=step_x,
                    step_sigma=step_s,
                    step_control=step_u,
                    fuel=float((x0[IM] - X[-1, IM]) * units.mass),
                    tf=sigma * units.time,
                    defect=float(np.abs(disc.defect / self.Sx).max()),
                    cost=float(self._prob.value),
                    t_discretize=t1 - t0,
                    t_solve=t2 - t1,
                    t_solver=float(stats.solve_time or 0.0),
                    status=status,
                )
            )
            if vc <= cfg.eps_vc and max(step_x, step_s) <= cfg.eps_tr:
                converged = True
                break

        final_defect = float(np.abs(discretize(X, U, sigma, p, cfg.n_sub).defect / self.Sx).max())
        traj = Trajectory(
            t=np.linspace(0.0, sigma * units.time, cfg.K),
            X=X * units.state,
            U=U * units.control,
        )
        return SCvxResult(traj, converged, history, final_defect, time.perf_counter() - t_start)


def default_tf_guess(x0_si: Array, vehicle: Vehicle) -> float:
    m = x0_si[IM]
    thrust = 0.5 * sum(vehicle.throttle_guidance) * vehicle.thrust_max
    decel = max(thrust / m - vehicle.g, 0.5)
    speed = float(np.linalg.norm(x0_si[IV]))
    dist = float(np.linalg.norm(x0_si[IR]))
    return float(np.clip(speed / decel + dist / max(speed, 30.0), 8.0, 60.0))
