from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from pdg import quat
from pdg.dynamics import dynamics
from pdg.params import IM, IQ, IR, IV, IW, Vehicle
from pdg.scvx import Trajectory

Array = NDArray[np.floating]


@dataclass(frozen=True)
class OpenLoopCheck:
    X: Array
    pos_err: Array
    vel_err: Array
    att_err: Array
    rate_err: Array
    mass_err: Array
    quat_norm_err: float

    @property
    def final(self) -> dict[str, float]:
        return {
            "position_m": float(self.pos_err[-1]),
            "velocity_mps": float(self.vel_err[-1]),
            "attitude_deg": float(np.rad2deg(self.att_err[-1])),
            "rate_dps": float(np.rad2deg(self.rate_err[-1])),
            "mass_kg": float(self.mass_err[-1]),
        }


def propagate_open_loop(
    traj: Trajectory, vehicle: Vehicle, rtol: float = 1e-11, atol: float = 1e-12
) -> OpenLoopCheck:
    units = vehicle.units
    model = vehicle.model(units)
    t = traj.t / units.time
    X = traj.X / units.state
    U = traj.U / units.control

    x = X[0].copy()
    out = [x.copy()]
    for k in range(len(t) - 1):
        t0, t1, u0, u1 = t[k], t[k + 1], U[k], U[k + 1]

        def rhs(tt: float, xx: Array, t0=t0, t1=t1, u0=u0, u1=u1) -> Array:
            lam = (tt - t0) / (t1 - t0)
            return dynamics(xx, (1.0 - lam) * u0 + lam * u1, model)

        sol = solve_ivp(rhs, (t0, t1), x, method="DOP853", rtol=rtol, atol=atol)
        x = sol.y[:, -1]
        out.append(x.copy())
    Xp = np.array(out) * units.state

    return OpenLoopCheck(
        X=Xp,
        pos_err=np.linalg.norm(Xp[:, IR] - traj.X[:, IR], axis=1),
        vel_err=np.linalg.norm(Xp[:, IV] - traj.X[:, IV], axis=1),
        att_err=np.linalg.norm(
            quat.error_rotvec(quat.normalize(traj.X[:, IQ]), quat.normalize(Xp[:, IQ])), axis=1
        ),
        rate_err=np.linalg.norm(Xp[:, IW] - traj.X[:, IW], axis=1),
        mass_err=np.abs(Xp[:, IM] - traj.X[:, IM]),
        quat_norm_err=float(np.abs(np.linalg.norm(traj.X[:, IQ], axis=1) - 1.0).max()),
    )
