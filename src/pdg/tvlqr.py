from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from numpy.typing import NDArray

from pdg import quat
from pdg.dynamics import dynamics, jacobians
from pdg.params import IM, IQ, IR, IV, IW, NU, NX, Vehicle
from pdg.scvx import Trajectory

Array = NDArray[np.floating]

NE = 12


@dataclass(frozen=True)
class LqrWeights:
    pos: float = 1.0
    vel: float = 1.0
    att: float = np.deg2rad(2.0)
    rate: float = np.deg2rad(3.0)
    thrust_lateral: float = 20e3
    thrust_axial: float = 40e3
    roll_torque: float = 2e3
    pos_clamp: float = 3.0
    vel_clamp: float = 3.0


@dataclass(frozen=True)
class TrackingPlan:
    t0: float
    traj: Trajectory
    tg: Array
    Xg: Array
    K: Array
    K_hover: Array

    @property
    def t_end(self) -> float:
        return self.t0 + self.traj.tf


@njit(cache=True)
def _riccati_step(A: Array, B: Array, Q: Array, R: Array, P: Array) -> tuple[Array, Array]:
    BtP = B.T @ P
    K = np.linalg.solve(R + BtP @ B, BtP @ A)
    Acl = A - B @ K
    P = Q + K.T @ R @ K + Acl.T @ P @ Acl
    return K, 0.5 * (P + P.T)


@njit(cache=True)
def _riccati(A: Array, B: Array, Q: Array, R: Array, Pf: Array) -> Array:
    N = A.shape[0]
    K = np.empty((N, B.shape[2], A.shape[1]))
    P = Pf.copy()
    for i in range(N - 1, -1, -1):
        K[i], P = _riccati_step(np.ascontiguousarray(A[i]), np.ascontiguousarray(B[i]), Q, R, P)
    return K


@njit(cache=True)
def _riccati_steady(A: Array, B: Array, Q: Array, R: Array, tol: float) -> tuple[Array, Array]:
    P = Q.copy()
    K = np.zeros((B.shape[1], A.shape[0]))
    for _ in range(100_000):
        K, P_next = _riccati_step(A, B, Q, R, P)
        done = np.abs(P_next - P).max() <= tol * np.abs(P_next).max()
        P = P_next
        if done:
            break
    return K, P


def _error_maps(q: Array) -> tuple[Array, Array]:
    n = q.shape[0]
    xi = quat.xi(q)
    E = np.zeros((n, NX, NE))
    Einv = np.zeros((n, NE, NX))
    for blk, sl in ((0, IR), (3, IV), (9, IW)):
        idx = np.arange(3)
        E[:, sl.start + idx, blk + idx] = 1.0
        Einv[:, blk + idx, sl.start + idx] = 1.0
    E[:, IQ, 6:9] = 0.5 * xi
    Einv[:, 6:9, IQ] = 2.0 * np.swapaxes(xi, -1, -2)
    return E, Einv


def _error_scale(vehicle: Vehicle) -> Array:
    u = vehicle.units
    return np.concatenate(
        [np.full(3, u.length), np.full(3, u.speed), np.ones(3), np.full(3, 1 / u.time)]
    )


def _cost_matrices(vehicle: Vehicle, weights: LqrWeights) -> tuple[Array, Array]:
    w = weights
    tol_x = np.repeat([w.pos, w.vel, w.att, w.rate], 3) / _error_scale(vehicle)
    tol_u = (
        np.array([w.thrust_lateral, w.thrust_lateral, w.thrust_axial, w.roll_torque])
        / vehicle.units.control
    )
    return np.diag(1.0 / tol_x**2), np.diag(1.0 / tol_u**2)


def _discretize_error_dynamics(
    x0: Array, x1: Array, u_mid: Array, h: float, vehicle: Vehicle
) -> tuple[Array, Array]:
    A, B = jacobians(0.5 * (x0 + x1), u_mid, vehicle.model(vehicle.units))
    eye = np.eye(NX)
    hA = h * A
    Ad = eye + hA + 0.5 * hA @ hA
    Bd = h * (eye + 0.5 * hA) @ B
    E, _ = _error_maps(x0[:, IQ])
    _, Einv = _error_maps(x1[:, IQ])
    return np.ascontiguousarray(Einv @ Ad @ E), np.ascontiguousarray(Einv @ Bd)


def hover_regulator(
    vehicle: Vehicle, weights: LqrWeights, mass: float, control_dt: float = 0.02
) -> tuple[Array, Array]:
    units = vehicle.units
    x = np.zeros((1, NX))
    x[0, IM] = mass / units.mass
    x[0, IQ] = quat.IDENTITY
    u = np.array([[0.0, 0.0, mass * vehicle.g / units.force, 0.0]])
    A, B = _discretize_error_dynamics(x, x, u, control_dt / units.time, vehicle)
    Q, R = _cost_matrices(vehicle, weights)
    K, P = _riccati_steady(A[0], B[0], Q, R, 1e-9)
    return K * (units.control[:, None] / _error_scale(vehicle)[None, :]), P


def build_plan(
    traj: Trajectory,
    vehicle: Vehicle,
    weights: LqrWeights,
    t0: float = 0.0,
    control_dt: float = 0.02,
) -> TrackingPlan:
    units = vehicle.units
    model = vehicle.model(units)
    K = len(traj.t)
    X = traj.X / units.state
    U = traj.U / units.control
    dt_node = traj.tf / (K - 1)
    n = max(int(np.ceil(dt_node / control_dt - 1e-9)), 1)
    h = dt_node / n / units.time

    Xf = np.empty((K - 1, n + 1, NX))
    Uf = np.empty((K - 1, n + 1, NU))
    x = X[:-1].copy()
    Xf[:, 0] = x
    for j in range(n):
        ua = U[:-1] + (U[1:] - U[:-1]) * (j / n)
        ub = U[:-1] + (U[1:] - U[:-1]) * ((j + 0.5) / n)
        uc = U[:-1] + (U[1:] - U[:-1]) * ((j + 1) / n)
        k1 = dynamics(x, ua, model)
        k2 = dynamics(x + 0.5 * h * k1, ub, model)
        k3 = dynamics(x + 0.5 * h * k2, ub, model)
        k4 = dynamics(x + h * k3, uc, model)
        x = x + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        Uf[:, j] = ua
        Xf[:, j + 1] = x
    Uf[:, n] = U[1:]
    Xg = np.concatenate([Xf[:, :-1].reshape(-1, NX), X[-1:]], axis=0)
    Ug = np.concatenate([Uf[:, :-1].reshape(-1, NU), U[-1:]], axis=0)
    Xg[:, IQ] = quat.normalize(Xg[:, IQ])
    N = Xg.shape[0] - 1

    Ae, Be = _discretize_error_dynamics(Xg[:-1], Xg[1:], 0.5 * (Ug[:-1] + Ug[1:]), h, vehicle)
    Q, R = _cost_matrices(vehicle, weights)
    K_hover, P_hover = hover_regulator(vehicle, weights, float(traj.X[-1, IM]), control_dt)
    gains = _riccati(Ae, Be, Q, R, P_hover)

    return TrackingPlan(
        t0=t0,
        traj=traj,
        tg=np.arange(N + 1) * (dt_node / n),
        Xg=Xg * units.state,
        K=gains * (units.control[None, :, None] / _error_scale(vehicle)[None, None, :]),
        K_hover=K_hover,
    )


class Tracker:
    def __init__(self, vehicle: Vehicle, weights: LqrWeights) -> None:
        self.vehicle = vehicle
        self.weights = weights

    def reference(self, plan: TrackingPlan, t: float) -> tuple[Array, Array, Array]:
        v = self.vehicle
        tau = t - plan.t0
        tf = plan.traj.tf
        if tau >= tf:
            x_ref = plan.Xg[-1].copy()
            x_ref[IR] += x_ref[IV] * (tau - tf)
            u_ref = np.array([0.0, 0.0, x_ref[IM] * v.g, 0.0])
            return x_ref, u_ref, plan.K_hover
        step = plan.tg[1]
        i = min(int(tau / step), len(plan.tg) - 2)
        s = tau / step - i
        x_ref = (1.0 - s) * plan.Xg[i] + s * plan.Xg[i + 1]
        x_ref[IQ] = quat.normalize(x_ref[IQ])
        return x_ref, plan.traj.control(tau), plan.K[i]

    def command(self, plan: TrackingPlan, t: float, x_est: Array) -> Array:
        w = self.weights
        x_ref, u_ref, K = self.reference(plan, t)
        err = np.empty(NE)
        err[0:3] = _clamp(x_est[IR] - x_ref[IR], w.pos_clamp)
        err[3:6] = _clamp(x_est[IV] - x_ref[IV], w.vel_clamp)
        err[6:9] = quat.error_rotvec(x_ref[IQ], x_est[IQ])
        err[9:12] = x_est[IW] - x_ref[IW]
        u = u_ref.copy()
        u[0:3] *= x_est[IM] / x_ref[IM]
        u -= K @ err
        return self.saturate(u)

    def saturate(self, u: Array) -> Array:
        v = self.vehicle
        t_lo, t_hi = v.throttle_engine[0] * v.thrust_max, v.throttle_engine[1] * v.thrust_max
        tz = max(u[2], t_lo * np.cos(v.gimbal_max_actuator))
        lateral = float(np.hypot(u[0], u[1]))
        max_lateral = tz * np.tan(v.gimbal_max_actuator)
        scale = min(1.0, max_lateral / lateral) if lateral > 0.0 else 1.0
        T = np.array([u[0] * scale, u[1] * scale, tz])
        thrust = float(np.linalg.norm(T))
        T *= min(max(thrust, t_lo), t_hi) / thrust
        tau = min(max(u[3], -v.roll_torque_actuator), v.roll_torque_actuator)
        return np.array([T[0], T[1], T[2], tau])


def _clamp(vec: Array, limit: float) -> Array:
    norm = float(np.linalg.norm(vec))
    return vec if norm <= limit else vec * (limit / norm)
