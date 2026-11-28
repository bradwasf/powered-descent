from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.floating]

NX = 14
NU = 4
IM = 0
IR = slice(1, 4)
IV = slice(4, 7)
IQ = slice(7, 11)
IW = slice(11, 14)

G0 = 9.80665


@dataclass(frozen=True)
class Units:
    length: float
    time: float
    mass: float

    @property
    def speed(self) -> float:
        return self.length / self.time

    @property
    def accel(self) -> float:
        return self.length / self.time**2

    @property
    def force(self) -> float:
        return self.mass * self.accel

    @property
    def torque(self) -> float:
        return self.force * self.length

    @property
    def inertia(self) -> float:
        return self.mass * self.length**2

    @property
    def state(self) -> Array:
        s = np.ones(NX)
        s[IM] = self.mass
        s[IR] = self.length
        s[IV] = self.speed
        s[IW] = 1.0 / self.time
        return s

    @property
    def control(self) -> Array:
        return np.array([self.force, self.force, self.force, self.torque])


SI = Units(1.0, 1.0, 1.0)


@dataclass(frozen=True)
class Model:
    alpha: float
    g: Array
    J: Array
    J_inv: Array
    r_T: Array
    m_wet: float
    m_dry: float
    T_min: float
    T_max: float
    T_hard: float
    tau_max: float
    cos_gimbal: float
    tan_glide: float
    sin_half_tilt: float
    w_max: float
    v_touchdown: float
    h_gate: float
    aero: bool
    rho0: float
    h_scale: float
    cda: Array
    r_cp: Array


@dataclass(frozen=True)
class Vehicle:
    m_wet: float = 46_000.0
    m_dry: float = 38_000.0
    J_diag: tuple[float, float, float] = (3.0e6, 3.0e6, 1.0e5)
    cg_above_gimbal: float = 10.0
    length: float = 32.0
    diameter: float = 3.66

    thrust_max: float = 845e3
    isp: float = 282.0
    throttle_engine: tuple[float, float] = (0.40, 1.00)

    gimbal_max_actuator: float = np.deg2rad(8.0)
    gimbal_rate_max: float = np.deg2rad(20.0)
    roll_torque_actuator: float = 10e3

    throttle_guidance: tuple[float, float] = (0.45, 0.90)
    throttle_guidance_hard: float = 0.96
    gimbal_max: float = np.deg2rad(6.0)
    roll_torque_max: float = 6e3
    tilt_max: float = np.deg2rad(20.0)
    rate_max: float = np.deg2rad(15.0)
    glide_slope: float = np.deg2rad(30.0)
    v_touchdown: float = 1.0
    h_gate: float = 2.0

    cda_axial: float = 8.0
    cda_normal: float = 25.0
    cp_above_cg: float = 4.0
    rho0: float = 1.225
    scale_height: float = 8500.0
    aero_in_guidance: bool = True

    g: float = G0

    units: Units = field(default_factory=lambda: Units(length=1000.0, time=10.0, mass=46_000.0))

    def with_(self, **changes: object) -> Vehicle:
        return replace(self, **changes)

    @property
    def alpha(self) -> float:
        return 1.0 / (self.isp * G0)

    def model(self, units: Units = SI) -> Model:
        J = np.diag(self.J_diag) / units.inertia
        return Model(
            alpha=self.alpha * units.speed,
            g=np.array([0.0, 0.0, -self.g]) / units.accel,
            J=J,
            J_inv=np.linalg.inv(J),
            r_T=np.array([0.0, 0.0, -self.cg_above_gimbal]) / units.length,
            m_wet=self.m_wet / units.mass,
            m_dry=self.m_dry / units.mass,
            T_min=self.throttle_guidance[0] * self.thrust_max / units.force,
            T_max=self.throttle_guidance[1] * self.thrust_max / units.force,
            T_hard=self.throttle_guidance_hard * self.thrust_max / units.force,
            tau_max=self.roll_torque_max / units.torque,
            cos_gimbal=float(np.cos(self.gimbal_max)),
            tan_glide=float(np.tan(self.glide_slope)),
            sin_half_tilt=float(np.sqrt(0.5 * (1.0 - np.cos(self.tilt_max)))),
            w_max=self.rate_max * units.time,
            v_touchdown=self.v_touchdown / units.speed,
            h_gate=self.h_gate / units.length,
            aero=self.aero_in_guidance,
            rho0=self.rho0 * units.length**3 / units.mass,
            h_scale=self.scale_height / units.length,
            cda=np.array([self.cda_normal, self.cda_normal, self.cda_axial]) / units.length**2,
            r_cp=np.array([0.0, 0.0, self.cp_above_cg]) / units.length,
        )


def make_state(
    m: float, r: Array, v: Array, q: Array | None = None, w: Array | None = None
) -> Array:
    x = np.zeros(NX)
    x[IM] = m
    x[IR] = r
    x[IV] = v
    x[IQ] = [1.0, 0.0, 0.0, 0.0] if q is None else q
    x[IW] = 0.0 if w is None else w
    return x
