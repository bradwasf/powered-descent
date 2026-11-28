from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numba import njit
from numpy.typing import NDArray

from pdg import quat
from pdg.params import G0, IM, IQ, IR, IV, IW, NX, Vehicle

Array = NDArray[np.floating]

NY = NX + 3

_ALPHA, _G = 0, 1
_J, _JINV = 2, 11
_RG, _RCP = 20, 23
_TSCALE, _MISX, _MISY = 26, 27, 28
_TAU_E, _TAU_G, _GRATE = 29, 30, 31
_CDA_A, _CDA_N, _RHO0, _HSCALE = 32, 33, 34, 35
_NPAR = 36

_GUST_SHAPE = np.array([1.0, 1.0, 0.5])


@dataclass(frozen=True)
class NavErrorModel:
    pos_bias: float = 0.15
    pos_bias_per_m: float = 0.002
    pos_noise: float = 0.05
    vel_bias: float = 0.05
    vel_noise: float = 0.03
    att_bias: float = np.deg2rad(0.10)
    att_noise: float = np.deg2rad(0.02)
    gyro_bias: float = np.deg2rad(0.01)
    gyro_noise: float = np.deg2rad(0.02)
    mass_bias: float = 0.005


@dataclass(frozen=True)
class Environment:
    isp: float = 282.0
    J: Array = field(default_factory=lambda: np.diag([3.0e6, 3.0e6, 1.0e5]))
    cg_offset: Array = field(default_factory=lambda: np.zeros(3))
    thrust_scale: float = 1.0
    thrust_misalign: Array = field(default_factory=lambda: np.zeros(2))
    tau_engine: float = 0.15
    tau_gimbal: float = 0.05
    cda_axial: float = 8.0
    cda_normal: float = 25.0
    cp_above_cg: float = 4.0
    rho0: float = 1.225
    scale_height: float = 8500.0
    wind: Array = field(default_factory=lambda: np.zeros(3))
    gust_sigma: float = 0.0
    gust_tau: float = 3.0
    nav_bias: Array = field(default_factory=lambda: np.zeros(13))
    nav: NavErrorModel = field(default_factory=NavErrorModel)
    nav_noise: bool = True

    @staticmethod
    def ideal() -> Environment:
        return Environment(
            tau_engine=0.0, tau_gimbal=0.0, cda_axial=0.0, cda_normal=0.0, nav_noise=False
        )


@njit(cache=True)
def _deriv(y: Array, cmd: Array, par: Array, wind: Array, dy: Array) -> None:
    m = y[0]
    vx, vy, vz = y[4], y[5], y[6]
    q0, q1, q2, q3 = y[7], y[8], y[9], y[10]
    wx, wy, wz = y[11], y[12], y[13]
    thrust = y[14] * par[_TSCALE]

    dx = np.tan(y[15]) + par[_MISX]
    dy_ = np.tan(y[16]) + par[_MISY]
    inv = thrust / np.sqrt(dx * dx + dy_ * dy_ + 1.0)
    fx, fy, fz = dx * inv, dy_ * inv, inv

    c00 = 1 - 2 * (q2 * q2 + q3 * q3)
    c01 = 2 * (q1 * q2 - q0 * q3)
    c02 = 2 * (q1 * q3 + q0 * q2)
    c10 = 2 * (q1 * q2 + q0 * q3)
    c11 = 1 - 2 * (q1 * q1 + q3 * q3)
    c12 = 2 * (q2 * q3 - q0 * q1)
    c20 = 2 * (q1 * q3 - q0 * q2)
    c21 = 2 * (q2 * q3 + q0 * q1)
    c22 = 1 - 2 * (q1 * q1 + q2 * q2)

    rx, ry, rz = vx - wind[0], vy - wind[1], vz - wind[2]
    bx = c00 * rx + c10 * ry + c20 * rz
    by = c01 * rx + c11 * ry + c21 * rz
    bz = c02 * rx + c12 * ry + c22 * rz
    qbar = (
        0.5
        * par[_RHO0]
        * np.exp(-max(y[3], 0.0) / par[_HSCALE])
        * np.sqrt(rx * rx + ry * ry + rz * rz)
    )
    ax_, ay_, az_ = -qbar * par[_CDA_N] * bx, -qbar * par[_CDA_N] * by, -qbar * par[_CDA_A] * bz

    tx, ty, tz = fx + ax_, fy + ay_, fz + az_
    dy[0] = -par[_ALPHA] * thrust
    dy[1], dy[2], dy[3] = vx, vy, vz
    dy[4] = (c00 * tx + c01 * ty + c02 * tz) / m
    dy[5] = (c10 * tx + c11 * ty + c12 * tz) / m
    dy[6] = (c20 * tx + c21 * ty + c22 * tz) / m - par[_G]

    dy[7] = 0.5 * (-q1 * wx - q2 * wy - q3 * wz)
    dy[8] = 0.5 * (q0 * wx + q2 * wz - q3 * wy)
    dy[9] = 0.5 * (q0 * wy + q3 * wx - q1 * wz)
    dy[10] = 0.5 * (q0 * wz + q1 * wy - q2 * wx)

    gx, gy, gz = par[_RG], par[_RG + 1], par[_RG + 2]
    px, py, pz = par[_RCP], par[_RCP + 1], par[_RCP + 2]
    mx = gy * fz - gz * fy + py * az_ - pz * ay_
    my = gz * fx - gx * fz + pz * ax_ - px * az_
    mz = gx * fy - gy * fx + px * ay_ - py * ax_ + cmd[3]
    hx = par[_J] * wx + par[_J + 1] * wy + par[_J + 2] * wz
    hy = par[_J + 3] * wx + par[_J + 4] * wy + par[_J + 5] * wz
    hz = par[_J + 6] * wx + par[_J + 7] * wy + par[_J + 8] * wz
    mx -= wy * hz - wz * hy
    my -= wz * hx - wx * hz
    mz -= wx * hy - wy * hx
    dy[11] = par[_JINV] * mx + par[_JINV + 1] * my + par[_JINV + 2] * mz
    dy[12] = par[_JINV + 3] * mx + par[_JINV + 4] * my + par[_JINV + 5] * mz
    dy[13] = par[_JINV + 6] * mx + par[_JINV + 7] * my + par[_JINV + 8] * mz

    dy[14] = (cmd[0] - y[14]) / par[_TAU_E] if par[_TAU_E] > 0.0 else 0.0
    if par[_TAU_G] > 0.0:
        rate = par[_GRATE]
        dy[15] = min(max((cmd[1] - y[15]) / par[_TAU_G], -rate), rate)
        dy[16] = min(max((cmd[2] - y[16]) / par[_TAU_G], -rate), rate)
    else:
        dy[15] = 0.0
        dy[16] = 0.0


@njit(cache=True)
def _advance(y: Array, cmd: Array, par: Array, wind: Array, dt: float, n: int) -> tuple[int, float]:
    k1, k2, k3, k4 = np.empty(NY), np.empty(NY), np.empty(NY), np.empty(NY)
    prev = np.empty(NY)
    for i in range(n):
        prev[:] = y
        _deriv(y, cmd, par, wind, k1)
        _deriv(y + 0.5 * dt * k1, cmd, par, wind, k2)
        _deriv(y + 0.5 * dt * k2, cmd, par, wind, k3)
        _deriv(y + dt * k3, cmd, par, wind, k4)
        y += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        qn = np.sqrt(y[7] ** 2 + y[8] ** 2 + y[9] ** 2 + y[10] ** 2)
        y[7:11] /= qn
        if y[3] <= 0.0:
            frac = prev[3] / (prev[3] - y[3]) if prev[3] > y[3] else 1.0
            y[:] = prev + frac * (y - prev)
            return i + 1, frac
    return n, -1.0


class TruthSim:
    def __init__(
        self,
        vehicle: Vehicle,
        env: Environment,
        x0: Array,
        rng: np.random.Generator,
        dt: float = 0.005,
        substeps: int = 4,
    ) -> None:
        self.vehicle = vehicle
        self.env = env
        self.dt = dt
        self.substeps = substeps
        self.rng = rng
        self.t = 0.0
        self.landed = False

        par = np.zeros(_NPAR)
        par[_ALPHA] = 1.0 / (env.isp * G0)
        par[_G] = vehicle.g
        par[_J : _J + 9] = env.J.ravel()
        par[_JINV : _JINV + 9] = np.linalg.inv(env.J).ravel()
        par[_RG : _RG + 3] = np.array([0.0, 0.0, -vehicle.cg_above_gimbal]) - env.cg_offset
        par[_RCP : _RCP + 3] = np.array([0.0, 0.0, env.cp_above_cg]) - env.cg_offset
        par[_TSCALE] = env.thrust_scale
        par[_MISX], par[_MISY] = env.thrust_misalign
        par[_TAU_E], par[_TAU_G], par[_GRATE] = (
            env.tau_engine,
            env.tau_gimbal,
            vehicle.gimbal_rate_max,
        )
        par[_CDA_A], par[_CDA_N] = env.cda_axial, env.cda_normal
        par[_RHO0], par[_HSCALE] = env.rho0, env.scale_height
        self._par = par

        self.y = np.zeros(NY)
        self.y[:NX] = x0
        self._cmd = np.zeros(4)
        self._gust = np.zeros(3)

    def ignite(self, u0: Array) -> None:
        self._cmd = self._limit(u0)
        self.y[14:17] = self._cmd[0:3]

    def _limit(self, u: Array) -> Array:
        v = self.vehicle
        thrust = float(np.sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]))
        t_lo, t_hi = v.throttle_engine[0] * v.thrust_max, v.throttle_engine[1] * v.thrust_max
        gx, gy = np.arctan2(u[0], u[2]), np.arctan2(u[1], u[2])
        angle = float(np.hypot(gx, gy))
        if angle > v.gimbal_max_actuator:
            gx, gy = gx * v.gimbal_max_actuator / angle, gy * v.gimbal_max_actuator / angle
        tau = min(max(u[3], -v.roll_torque_actuator), v.roll_torque_actuator)
        return np.array([min(max(thrust, t_lo), t_hi), gx, gy, tau])

    @property
    def x(self) -> Array:
        return self.y[:NX]

    @property
    def thrust_vector(self) -> Array:
        d = np.array([np.tan(self.y[15]), np.tan(self.y[16]), 1.0])
        return self.y[14] * self.env.thrust_scale * d / np.linalg.norm(d)

    def step(self, u_cmd: Array) -> None:
        env = self.env
        period = self.substeps * self.dt
        if env.gust_sigma > 0.0:
            a = np.exp(-period / env.gust_tau)
            self._gust = a * self._gust + env.gust_sigma * np.sqrt(1 - a * a) * self.rng.normal(
                size=3
            )
        wind = env.wind + self._gust * _GUST_SHAPE
        self._cmd = self._limit(u_cmd)
        if env.tau_engine <= 0.0:
            self.y[14] = self._cmd[0]
        if env.tau_gimbal <= 0.0:
            self.y[15:17] = self._cmd[1:3]
        n, frac = _advance(self.y, self._cmd, self._par, wind, self.dt, self.substeps)
        if frac >= 0.0:
            self.landed = True
            self.t += (n - 1 + frac) * self.dt
        else:
            self.t += period

    def estimate(self) -> Array:
        env, nav = self.env, self.env.nav
        b = env.nav_bias
        n = self.rng.normal(size=12) if env.nav_noise else np.zeros(12)
        x = self.y[:NX]
        est = np.empty(NX)
        est[IM] = x[IM] * (1.0 + nav.mass_bias * b[12])
        pos_sigma = nav.pos_bias + nav.pos_bias_per_m * max(x[3], 0.0)
        est[IR] = x[IR] + pos_sigma * b[0:3] + nav.pos_noise * n[0:3]
        est[IV] = x[IV] + nav.vel_bias * b[3:6] + nav.vel_noise * n[3:6]
        est[IQ] = quat.mul(x[IQ], quat.exp(nav.att_bias * b[6:9] + nav.att_noise * n[6:9]))
        est[IW] = x[IW] + nav.gyro_bias * b[9:12] + nav.gyro_noise * n[9:12]
        return est
